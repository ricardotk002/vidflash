"""Build the 15k training mix for E1/E2 (PLAN_VISION_ENCODER.md, "Data for E1/E2").

Stage A (CPU, internet): sample each source, save the sampled images under
OUT/images, write OUT/candidates.json and OUT/stage_a.json. Each source gets a
few more candidates than it needs (--extra), in sampling order, to cover failed
downloads and leakage drops. Reruns skip images already on disk.
Stage B (CPU, offline): hash every candidate (sha1 of the decoded RGB pixels, a
64-bit dHash, the normalised question) and every row of the full test files of
the five eval benchmarks, drop candidates whose image matches an eval image
(same sha1, or dHash within --dhash_max bits; a same-image same-question match is
a subset of these and is counted apart), keep the first N per source, mark
--n_val rows split="val" (split equally over the five sources, mix665k's share
split over its image folders by size), shuffle, and write OUT/mix.json (rows
{"id", "image": absolute path, "question", "source", "split"}; data.py writes the
val rows to <out>.val.jsonl) and OUT/leakage.json (counts per source).

Sources (source field in brackets):
  [mix665k/<folder>] liuhaotian/LLaVA-Instruct-150K llava_v1_5_mix665k.json: rows
      with an image, first human turn, stratified by the image's top folder (coco,
      gqa, ocr_vqa, textvqa, vg). COCO images come one by one from
      images.cocodataset.org; GQA, TextVQA, VG and OCR-VQA as single members of
      the zips in ZIPS, read with HTTP range requests (no full download). Folders
      already on disk (--mix665k_image_dir) are used first.
  [mmt] DREAM's MMT-Bench train jsonl (--mmt): "conversation" or "question",
      image as a path (relative to the jsonl's parent folder, as eval_metrics.py
      reads the test file) or base64.
  [scienceqa] derek-thomas/ScienceQA train, rows with an image; the "question"
      field only, as eval_metrics.py prompts the test rows (--scienceqa_choices
      appends the choices).
  [chartqa] HuggingFaceM4/ChartQA train, "query".
  [ocrbench] lmms-lab/OCRBench-v2: the shards other than test-00000-of-00011,
      which the eval reads (there is no train split).

    python build_mix.py --out /scratch/$USER/mix15k \\
        --datasets-dir /scratch/mom8702/finalproject_effai/DREAM/dream/datasets /scratch/$USER/bench
"""
import argparse
import base64
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from PIL import Image

MIX_SOURCES = ["coco", "gqa", "ocr_vqa", "textvqa", "vg"]
OTHER_SOURCES = ["mmt", "scienceqa", "chartqa", "ocrbench"]
EVAL_BENCHMARKS = ["scienceqa", "chartqa", "ocrbench", "mmt", "llava_wild"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp")
COCO_URL = "http://images.cocodataset.org/"  # + train2017/<file>
# (LLaVA path prefix, zip URL, prefix to strip to get the zip member)
ZIPS = [
    ("gqa/", "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip", "gqa/"),
    ("textvqa/", "https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip", "textvqa/"),
    ("vg/VG_100K/", "https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip", "vg/"),
    ("vg/VG_100K_2/", "https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip", "vg/"),
    # LLaVA's OCR-VQA images (ocr_vqa/images/<id>.jpg) as one zip; the original
    # release only lists Amazon URLs.
    ("ocr_vqa/", "https://huggingface.co/datasets/Xiao-yan/llava_ocr-vqa/resolve/main/images.zip", "ocr_vqa/"),
]
# Local copies first (DREAM's datasets folder may hold them), else the Hub.
TRAIN_FILES = {
    "scienceqa": (["ScienceQA/data/train-*.parquet"], ["hf://datasets/derek-thomas/ScienceQA/data/train-*.parquet"]),
    "chartqa": (["ChartQA/data/train-*.parquet"], ["hf://datasets/HuggingFaceM4/ChartQA/data/train-*.parquet"]),
    "ocrbench": (["OCRBench-v2/data/test-*.parquet"],
                 [f"hf://datasets/lmms-lab/OCRBench-v2/data/test-{i:05d}-of-00011.parquet" for i in range(1, 11)]),
    "mmt": (["processed_data/*train*.jsonl", "**/processed_data/*train*.jsonl"], []),
}
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def retry(fn, attempts):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except KeyError:  # not in the zip: retrying will not help
            raise
        except Exception as e:  # network errors
            if attempt == attempts:
                raise
            print(f"  attempt {attempt} failed ({type(e).__name__}: {e}); retrying", flush=True)
            time.sleep(5 * attempt)


def http_get(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "build_mix", **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests, so zipfile can pull single
    members out of a remote zip without downloading it."""

    def __init__(self, url, attempts):
        self.url, self.pos, self.attempts = url, 0, attempts
        head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "build_mix"})
        self.size = int(retry(lambda: urllib.request.urlopen(head, timeout=120).headers["Content-Length"], attempts))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [offset, self.pos + offset, self.size + offset][whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        rng = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        data = retry(lambda: http_get(self.url, rng), self.attempts)[:n]
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


_local = threading.local()


def zip_member(url, member, attempts):
    zips = _local.__dict__.setdefault("zips", {})  # one ZipFile per thread and URL
    if url not in zips:
        zips[url] = retry(lambda: zipfile.ZipFile(io.BufferedReader(RangeFile(url, attempts), 1 << 16)), attempts)
    return retry(lambda: zips[url].read(member), attempts)


def write_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{threading.get_ident()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def fetch_mix665k(rel, args):
    """Local path of a mix665k image (LLaVA-relative path), downloading it if needed;
    None if it cannot be fetched."""
    for root in args.mix665k_image_dir:
        if os.path.exists(os.path.join(root, rel)):
            return os.path.join(root, rel)
    dest = os.path.join(args.out, "images", "mix665k", rel)
    if os.path.exists(dest):
        return dest
    try:
        if rel.startswith("coco/"):
            data = retry(lambda: http_get(COCO_URL + rel[len("coco/"):]), args.retries)
        else:
            url, strip = next((u, s) for p, u, s in ZIPS if rel.startswith(p))
            data = zip_member(url, rel[len(strip):], args.retries)
        Image.open(io.BytesIO(data)).verify()
    except Exception as e:
        print(f"  failed {rel}: {type(e).__name__}: {e}", flush=True)
        return None
    write_atomic(dest, data)
    return dest


def save_image(value, stem):
    """Write an image given as parquet bytes/dict, base64 string or PIL image to
    stem.<ext>, keeping the original bytes when there are any."""
    if isinstance(value, dict):
        value = value.get("bytes") or open(value["path"], "rb").read()
    if isinstance(value, str):
        value = base64.b64decode(value.replace("\n", "") + "===")
    if isinstance(value, Image.Image):
        path = stem + ".png"
        if not os.path.exists(path):
            buf = io.BytesIO()
            value.convert("RGB").save(buf, format="PNG")
            write_atomic(path, buf.getvalue())
        return path
    fmt = Image.open(io.BytesIO(value)).format.lower()
    path = f"{stem}.{'jpg' if fmt == 'jpeg' else fmt}"
    if not os.path.exists(path):
        write_atomic(path, value)
    return path


def message_text(message):
    content = message["content"]
    if isinstance(content, str):
        return content.replace("<image>", "").strip()
    return " ".join(c["text"] for c in content if c.get("type") == "text" and c.get("text")).strip()


def question_of(row):
    """The prompt text of a benchmark-style row, as eval_metrics.to_messages builds it."""
    if row.get("conversation"):
        return message_text(row["conversation"][0])
    return (row["question"] if row.get("question") is not None else row.get("query")) or ""


def allocate(total, weights):
    """Split total over the keys in proportion to weights (largest remainder)."""
    s = sum(weights.values())
    if not s:
        return {k: 0 for k in weights}
    exact = {k: total * w / s for k, w in weights.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: out[k] - exact[k])[: total - sum(out.values())]:
        out[k] += 1
    return out


def want(n, args):
    return int(n * (1 + args.extra)) + 8


def find_train_files(name, args):
    """--<name> if given, else local copies under --datasets-dir, else the Hub;
    never an eval file."""
    def keep(files):
        if name == "ocrbench":
            return [f for f in files if args.ocrbench_eval_shard not in os.path.basename(f)]
        return [f for f in files if "test" not in os.path.basename(f)] if name == "mmt" else files

    given = getattr(args, name)
    local, hub = TRAIN_FILES[name]
    if given:
        files = keep([f for g in given for f in (sorted(glob.glob(g, recursive=True)) or ([g] if "://" in g else []))])
    else:
        found = (keep(sorted(glob.glob(os.path.join(r, p), recursive=True))) for r in args.datasets_dir for p in local)
        files = next((f for f in found if f), hub)
    print(f"{name:<10} {', '.join(files) or 'NOT FOUND'}", flush=True)
    if not files:
        raise SystemExit(f"no {name} train files: pass --{name} or leave {name} out of --sources")
    return files


def sample_mix665k(args, stats):
    path = args.mix665k
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("liuhaotian/LLaVA-Instruct-150K", "llava_v1_5_mix665k.json", repo_type="dataset")
    rows = json.load(open(path))
    groups = {}
    for i, r in enumerate(rows):
        if r.get("image"):  # text-only rows have no image key
            groups.setdefault(r["image"].split("/")[0], []).append(i)
    print("mix665k image rows per folder: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(groups.items())), flush=True)
    sources = [s for s in MIX_SOURCES if s in args.sources and groups.get(s)]
    weights = {s: (len(groups[s]) if args.mix_alloc == "proportional" else 1) for s in sources}
    out = []
    for s, n in allocate(args.n_mix665k, weights).items():
        order = groups[s][:]
        random.Random(f"{args.seed}-{s}").shuffle(order)
        picked = [i for i in order if rows[i]["conversations"][0]["value"].replace("<image>", "").strip()][: want(n, args)]
        rels = sorted({rows[i]["image"] for i in picked})
        print(f"mix665k/{s}: target {n}, fetching {len(rels)} images", flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            local = dict(zip(rels, pool.map(lambda rel: fetch_mix665k(rel, args), rels)))
        cands = [dict(id=f"mix665k-{i}", image=os.path.abspath(local[rows[i]["image"]]),
                      question=rows[i]["conversations"][0]["value"].replace("<image>", "").strip(),
                      source=f"mix665k/{s}") for i in picked if local[rows[i]["image"]]]
        stats[f"mix665k/{s}"] = dict(target=n, candidates=len(cands), download_failed=len(picked) - len(cands))
        out += cands
    return out


def sample_table(name, n, args, stats):
    """ScienceQA, ChartQA, OCRBench-v2: parquet rows with an image, in a seeded random order."""
    from datasets import Image as ImageFeature, load_dataset

    files = find_train_files(name, args)
    ds = load_dataset("parquet", data_files=files, split="train")
    if isinstance(ds.features.get("image"), ImageFeature):
        ds = ds.cast_column("image", ImageFeature(decode=False))
    order = list(range(len(ds)))
    random.Random(f"{args.seed}-{name}").shuffle(order)
    out, failed = [], 0
    for i in order:
        if len(out) >= want(n, args):
            break
        r = ds[i]
        if r["image"] is None:
            continue
        q = question_of(r)
        if not q or not q.strip():
            continue
        if name == "scienceqa" and args.scienceqa_choices:
            q += "\n" + "\n".join(f"{chr(65 + j)}. {c}" for j, c in enumerate(r["choices"]))
        try:
            path = save_image(r["image"], os.path.join(args.out, "images", name, str(i)))
        except Exception as e:
            print(f"  {name} row {i}: {type(e).__name__}: {e}", flush=True)
            failed += 1
            continue
        out.append(dict(id=f"{name}-{i}", image=os.path.abspath(path), question=q.strip(), source=name))
    stats[name] = dict(target=n, candidates=len(out), download_failed=failed)
    return out


def sample_mmt(n, args, stats):
    files = find_train_files("mmt", args)
    rows = [(f, json.loads(line)) for f in files for line in open(f) if line.strip()]
    order = list(range(len(rows)))
    random.Random(f"{args.seed}-mmt").shuffle(order)
    out, failed = [], 0
    for i in order:
        if len(out) >= want(n, args):
            break
        f, r = rows[i]
        value = r.get("decoded_image") or r.get("image")
        if value is None or not question_of(r).strip():
            continue
        try:
            if isinstance(value, str) and value.lower().endswith(IMAGE_EXTS):
                # eval_metrics.py resolves test-file paths against the jsonl's parent folder
                roots = [os.path.dirname(os.path.dirname(f)), os.path.dirname(f)] + args.mmt_image_dir
                path = next(os.path.join(d, value) for d in roots if os.path.exists(os.path.join(d, value)))
            else:
                path = save_image(value, os.path.join(args.out, "images", "mmt", str(i)))
            Image.open(path).verify()
        except Exception as e:
            print(f"  mmt row {i}: {type(e).__name__}: {e}", flush=True)
            failed += 1
            continue
        out.append(dict(id=f"mmt-{i}", image=os.path.abspath(path), question=question_of(r).strip(), source="mmt"))
    stats["mmt"] = dict(target=n, candidates=len(out), download_failed=failed)
    return out


def stage_a(args):
    stats, cands = {}, []
    if any(s in args.sources for s in MIX_SOURCES) and args.n_mix665k:
        cands += sample_mix665k(args, stats)
    for name in OTHER_SOURCES:
        n = getattr(args, f"n_{name}")
        if name in args.sources and n:
            cands += sample_mmt(n, args, stats) if name == "mmt" else sample_table(name, n, args, stats)
    json.dump(cands, open(os.path.join(args.out, "candidates.json"), "w"))
    json.dump(stats, open(os.path.join(args.out, "stage_a.json"), "w"), indent=1)
    for s, v in stats.items():
        print(f"{s:<18} {v}", flush=True)


def normalise(q):
    q = re.sub(r"[^\w\s]", "", q.replace("<image>", "").lower())
    return re.sub(r"\s+", " ", q).strip()


def image_hashes(img):
    """sha1 of the RGB pixels (with the size), and a 64-bit difference hash."""
    img = img.convert("RGB")
    sha = hashlib.sha1(f"{img.width}x{img.height}".encode() + img.tobytes()).hexdigest()
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return sha, int(np.packbits(g[:, 1:] > g[:, :-1]).view(">u8")[0])


def hash_file(path):
    try:
        return image_hashes(Image.open(path))
    except Exception as e:
        print(f"  cannot read {path}: {e}", flush=True)
        return None


def eval_hashes(args):
    """Hashes of every image row of the full eval test files."""
    from datasets import load_dataset

    from eval_metrics import BENCHMARK_FILES, find_benchmarks, row_image, to_messages

    names = [b for b in EVAL_BENCHMARKS if b in BENCHMARK_FILES]
    found = find_benchmarks(args.datasets_dir, names)
    missing = [b for b in EVAL_BENCHMARKS if b not in found]
    if missing and not args.allow_missing_eval:
        raise SystemExit(f"eval files not found for {missing} under {args.datasets_dir} (--allow_missing_eval to go on)")
    sha, dh, pairs, questions, info = set(), [], set(), set(), {}
    for name, (files, folder) in found.items():
        ds = load_dataset("parquet" if files[0].endswith(".parquet") else "json", data_files=files, split="train")
        n = bad = 0
        for row in ds:
            if row.get("image") is None and row.get("decoded_image") is None:
                continue
            try:
                s, d = image_hashes(row_image(row, folder))
            except Exception as e:
                bad += 1
                print(f"  {name}: unreadable eval image ({type(e).__name__}: {e})", flush=True)
                continue
            q = normalise(message_text(to_messages(row)[0]))
            sha.add(s)
            dh.append(d)
            pairs.add((s, q))
            questions.add(q)
            n += 1
        info[name] = dict(files=files, rows=n, unreadable=bad)
        print(f"eval {name}: {n} image rows hashed", flush=True)
    return sha, np.array(dh, dtype=np.uint64), pairs, questions, info


def min_hamming(h, arr):
    if not len(arr):
        return 64
    return int(POPCOUNT[(arr ^ np.uint64(h)).view(np.uint8)].reshape(-1, 8).sum(1).min())


def stage_b(args):
    cands = json.load(open(os.path.join(args.out, "candidates.json")))
    stats = json.load(open(os.path.join(args.out, "stage_a.json")))
    eval_sha, eval_dh, eval_pairs, eval_q, info = eval_hashes(args)
    paths = sorted({c["image"] for c in cands})
    with ProcessPoolExecutor(args.workers) as pool:
        hashes = dict(zip(paths, pool.map(hash_file, paths, chunksize=16)))

    keys = ["unreadable", "dropped_exact_image", "dropped_near_image", "dropped_same_question", "question_only_match"]
    for s in stats.values():
        s.update({k: 0 for k in keys}, kept=0)
    kept = []
    for c in cands:
        st, h = stats[c["source"]], hashes[c["image"]]
        if h is None:
            st["unreadable"] += 1
            continue
        q = normalise(c["question"])
        exact = h[0] in eval_sha
        near = not exact and min_hamming(h[1], eval_dh) <= args.dhash_max
        if exact or near:
            st["dropped_exact_image" if exact else "dropped_near_image"] += 1
            st["dropped_same_question"] += (h[0], q) in eval_pairs or (near and q in eval_q)
            print(f"  drop {c['id']} ({'exact' if exact else 'near'} eval image)", flush=True)
            continue
        st["question_only_match"] += q in eval_q  # counted, not dropped: generic questions repeat
        if st["kept"] < st["target"]:
            st["kept"] += 1
            kept.append(dict(c, split="train"))

    # Val rows: n_val split equally over the top-level sources, mix665k's share by folder size.
    by_source = {}
    for c in kept:
        by_source.setdefault(c["source"], []).append(c)
    tops = sorted({s.split("/")[0] for s in by_source})
    for top, n in allocate(args.n_val, {t: 1 for t in tops}).items():
        subs = {s: len(v) for s, v in by_source.items() if s.split("/")[0] == top}
        for s, k in allocate(n, subs).items():
            for c in random.Random(f"{args.seed}-val-{s}").sample(by_source[s], min(k, len(by_source[s]))):
                c["split"] = "val"
    for s, st in stats.items():
        st["val"] = sum(c["split"] == "val" for c in by_source.get(s, []))
        st["short"] = st["target"] - st["kept"]
    random.Random(f"{args.seed}-order").shuffle(kept)

    json.dump(kept, open(os.path.join(args.out, "mix.json"), "w"))
    report = dict(eval=info, dhash_max=args.dhash_max, seed=args.seed, sources=stats,
                  total=len(kept), val=sum(c["split"] == "val" for c in kept))
    json.dump(report, open(os.path.join(args.out, "leakage.json"), "w"), indent=1)
    print(f"{'source':<18}{'target':>7}{'cands':>7}{'fail':>6}{'exact':>7}{'near':>6}{'same q':>7}{'kept':>6}{'val':>5}")
    for s, st in stats.items():
        print(f"{s:<18}{st['target']:>7}{st['candidates']:>7}{st['download_failed'] + st['unreadable']:>6}"
              f"{st['dropped_exact_image']:>7}{st['dropped_near_image']:>6}{st['dropped_same_question']:>7}"
              f"{st['kept']:>6}{st['val']:>5}" + ("  SHORT" if st["short"] > 0 else ""))
    print(f"wrote {len(kept)} rows ({report['val']} val) to {os.path.join(args.out, 'mix.json')}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", choices=["a", "b", "all"], default="all")
    p.add_argument("--out", default="data/mix15k", help="Folder for images/, candidates.json, mix.json, leakage.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sources", nargs="+", default=MIX_SOURCES + OTHER_SOURCES, choices=MIX_SOURCES + OTHER_SOURCES,
                   help="Leave a mix665k folder out to give its share to the others")
    p.add_argument("--n_mix665k", type=int, default=12000)
    p.add_argument("--n_mmt", type=int, default=750)
    p.add_argument("--n_scienceqa", type=int, default=750)
    p.add_argument("--n_chartqa", type=int, default=750)
    p.add_argument("--n_ocrbench", type=int, default=750)
    p.add_argument("--n_val", type=int, default=64)
    p.add_argument("--mix_alloc", choices=["proportional", "equal"], default="proportional",
                   help="Split n_mix665k over the image folders by their size, or equally")
    p.add_argument("--extra", type=float, default=0.1, help="Extra candidates per source, as a fraction (+8)")
    p.add_argument("--mix665k", help="llava_v1_5_mix665k.json (default: download from the Hub)")
    p.add_argument("--mix665k_image_dir", nargs="*", default=[], help="Local LLaVA image roots to use before downloading")
    p.add_argument("--datasets-dir", nargs="*", default=[],
                   help="Folders with the eval benchmarks (and local train files), as for eval_metrics.py")
    p.add_argument("--mmt", nargs="*", help="MMT-Bench train jsonl files/globs (default: processed_data/*train*.jsonl)")
    p.add_argument("--mmt_image_dir", nargs="*", default=[], help="More roots for MMT-Bench image paths")
    p.add_argument("--scienceqa", nargs="*", help="ScienceQA train parquet files/globs")
    p.add_argument("--chartqa", nargs="*", help="ChartQA train parquet files/globs")
    p.add_argument("--ocrbench", nargs="*", help="OCRBench-v2 parquet shards (the eval shard is always left out)")
    p.add_argument("--ocrbench_eval_shard", default="test-00000-of-00011")
    p.add_argument("--scienceqa_choices", action="store_true", help="Append the choices to ScienceQA questions")
    p.add_argument("--dhash_max", type=int, default=4, help="dHash Hamming distance counted as the same image")
    p.add_argument("--allow_missing_eval", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--retries", type=int, default=6)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if args.stage in ("a", "all"):
        stage_a(args)
    if args.stage in ("b", "all"):
        stage_b(args)


if __name__ == "__main__":
    main()
