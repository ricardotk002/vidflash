"""Read ViDFlash shared splits v1 (/scratch/ka3658/vidflash/splits/v1, see its README.md
and SHARED_SPLITS_HANDOFF.md): dev.jsonl and test.jsonl for evaluation,
train_ablation.jsonl and train_full.jsonl as manifests.

Rows are used exactly as released: no resampling or filtering. Paths in a row are
relative to the root named by row["image_root"]; benchmark training rows keep the image
as base64 on line row["image_line"] of a JSONL file. A missing file or an image that
does not decode raises with the row's uid (rule 4: stop and report, never substitute).
Roots can be overridden with VIDFLASH_SPLIT_ROOTS='{"RELEASE": "/path", ...}' (tests).
"""
import base64
import hashlib
import io
import json
import os

from PIL import Image

RELEASE = "/scratch/ka3658/vidflash/splits/v1"
MOHAMED = "/scratch/mom8702/finalproject_effai"
ROOTS = {
    "RELEASE": RELEASE,
    "RECOVERED": "/scratch/ka3658/vidflash/splits/recovered",
    "CACHE": f"{MOHAMED}/ge_data_bind/all_ckpt",
    "GE": f"{MOHAMED}/DREAM/dream/ge_data",
    "MIX_IMAGES": f"{MOHAMED}/DREAM/dream/ge_data/llava-v1.5-instruct",
}
ROOTS.update(json.loads(os.environ.get("VIDFLASH_SPLIT_ROOTS", "{}")))
_offsets = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path):
    """sha256 of a split file, checked against SHA256SUMS beside it when that lists it.
    Every run logs it (handoff, step 1)."""
    digest, sums = sha256(path), os.path.join(os.path.dirname(path), "SHA256SUMS")
    if os.path.exists(sums):
        listed = dict(line.split()[::-1] for line in open(sums) if line.strip())
        name = os.path.basename(path)
        if name in listed and listed[name] != digest:
            raise SystemExit(f"{path}: sha256 {digest} != SHA256SUMS {listed[name]}: the release changed")
    return digest


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def image(row):
    path = os.path.join(ROOTS[row["image_root"]], row["image"])
    try:
        if "image_line" not in row:
            return Image.open(path).convert("RGB")
        with open(path, "rb") as f:
            if path not in _offsets:
                at, n = [], 0
                for line in f:
                    at.append(n)
                    n += len(line)
                _offsets[path] = at
            f.seek(_offsets[path][row["image_line"]])
            s = json.loads(f.readline())["image"].replace("\n", "")
        return Image.open(io.BytesIO(base64.b64decode(s + "=" * (-len(s) % 4)))).convert("RGB")
    except Exception as e:
        raise SystemExit(f"uid {row.get('uid')}: cannot load image {path}: {type(e).__name__}: {e}") from e


def prompt(processor, row):
    """The LLaVA chat template applied once to the row's prompt, used as is."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["prompt"]}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    expected = f"USER: <image>\n{row['prompt']} ASSISTANT:"
    if text.strip() != expected:
        raise SystemExit(f"uid {row.get('uid')}: chat template gives {text!r}, the handoff expects {expected!r}")
    return text
