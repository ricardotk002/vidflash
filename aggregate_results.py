"""Collect every vidflash and DREAM evaluation run into one set of tables, to see
which settings work, on which benchmarks and on which prompts.

Both eval_metrics.py scripts write the same layout, so one reader serves both:
  <run>/summary.json                 per-benchmark and average metrics
  <run>/<benchmark>/samples.jsonl    one record per prompt (AR and every SD setting)
diagnose.py's results/diagnose-*.json (offline tau per arm) are collected too.

Standard library only, so it runs on a login node without the overlay:

    python aggregate_results.py results ../DREAM/results
    python aggregate_results.py results ../DREAM/results --skip-smoke --out analysis

Writes CSVs under --out (default analysis/) and prints the main tables:
  runs.csv          one row per run x setting x benchmark: speedup, tau, tok/s, match
  samples.csv       one row per prompt x setting: tau, output length, time, match
  head_to_head.csv  per prompt, each setting's tau next to the best DREAM and
                    vidflash setting, joined where two runs measured the same prompts
  diagnose.csv      one row per diagnose run x drafter x arm
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from statistics import mean, median


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="*", default=["results", "../DREAM/results"],
                   help="Folders searched (recursively) for runs and diagnose files")
    p.add_argument("--out", default="analysis")
    p.add_argument("--skip-smoke", action="store_true", help="Leave out runs whose folder starts with smoke-")
    p.add_argument("--min-samples", type=int, default=1, help="Leave out runs with fewer samples per benchmark")
    return p.parse_args()


# --- Loading -----------------------------------------------------------------


def project_of(config):
    return "dream" if "ea_model_path" in config else "vidflash"


def find_runs(roots, skip_smoke, min_samples):
    runs = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "summary.json"), recursive=True)):
            with open(path) as f:
                summary = json.load(f)
            if "benchmarks" not in summary:  # a per-benchmark summary, read through its run
                continue
            folder = os.path.dirname(path)
            name = os.path.basename(folder)
            if skip_smoke and name.startswith("smoke"):
                continue
            n = min(b["samples"] for b in summary["benchmarks"].values())
            if n < min_samples:
                continue
            config = summary.get("config", {})
            project = project_of(config)
            runs.append({"project": project, "run": f"{project}:{name}", "folder": folder,
                         "summary": summary, "config": config, "samples": n})
            print(f"run  {project:<9}{name:<28}{n:>4} samples x {len(summary['benchmarks'])} benchmarks  {folder}")
    return runs


def find_diagnose(roots):
    found = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "diagnose*.json"), recursive=True)):
            with open(path) as f:
                d = json.load(f)
            if "drafters" in d:
                found.append((path, d))
                print(f"diag {path}")
    return found


def load_samples(run):
    """(benchmark, id) -> record, for every benchmark of a run that kept its samples."""
    out = {}
    for bench in run["summary"]["benchmarks"]:
        path = os.path.join(run["folder"], bench, "samples.jsonl")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[bench, r["id"]] = r
    return out


# --- Tables ------------------------------------------------------------------


def run_rows(runs):
    rows = []
    for run in runs:
        for bench, s in run["summary"]["benchmarks"].items():
            for label, m in s["sd"].items():
                rows.append({
                    "project": run["project"], "run": run["run"], "setting": label, "benchmark": bench,
                    "samples": s["samples"], "ar_tok_s": s["ar_tokens_per_sec"],
                    "sd_tok_s": m["sd_tokens_per_sec"], "speedup": m["speedup_end_to_end"],
                    "speedup_decode": m.get("speedup_decode_only"), "tau": m["tokens_per_step"],
                    "match": m["exact_match_rate"], "draft_prompt_frac": m["draft_prompt_fraction"],
                    "slot_accept": " ".join(f"{x:.2f}" for x in m.get("slot_accept", [])),
                })
    return rows


def sample_rows(runs, samples):
    rows = []
    for run in runs:
        for (bench, i), r in samples[run["run"]].items():
            ar = r["ar"]
            for label, sd in r["sd"].items():
                rows.append({
                    "project": run["project"], "run": run["run"], "setting": label, "benchmark": bench, "id": i,
                    "tau": sd["raw_count"] / sd["steps"], "steps": sd["steps"], "out_len": sd["count"],
                    "ar_len": ar["count"], "ar_time": ar["time"], "sd_time": sd["time"],
                    "speedup": ar["time"] / sd["time"] if sd["time"] else None,
                    "match": sd["match"], "first_diff": sd.get("first_diff"),
                    "ar_text": ar["text"][:200].replace("\n", " "),
                })
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def fmt(x, spec=".2f"):
    return "-" if x is None else format(x, spec)


def print_table(title, header, rows):
    print(f"\n## {title}")
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)] if rows else []
    line = lambda cells: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)
                                   for i, (c, w) in enumerate(zip(cells, widths)))
    print(line(header))
    for r in rows:
        print(line(r))


def leaderboard(rows):
    """Average over benchmarks per run x setting, best speedup first."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["run"], r["setting"]].append(r)
    out = []
    for (run, setting), rs in groups.items():
        out.append((run, setting, len(rs), rs[0]["samples"], mean(r["speedup"] for r in rs),
                    mean(r["tau"] for r in rs), mean(r["sd_tok_s"] for r in rs),
                    mean(r["ar_tok_s"] for r in rs), mean(r["match"] for r in rs),
                    mean(r["draft_prompt_frac"] for r in rs)))
    out.sort(key=lambda x: -x[4])
    print_table("Leaderboard (mean over benchmarks; speedup is against each run's own AR)",
                ["run / setting", "bench", "n", "speedup", "tau", "SD tok/s", "AR tok/s", "match", "draft prompt"],
                [(f"{a}  {b}", c, d, fmt(e) + "x", fmt(f), fmt(g, ".1f"), fmt(h, ".1f"), fmt(i, ".0%"), fmt(j, ".0%"))
                 for a, b, c, d, e, f, g, h, i, j in out])
    return out


def per_benchmark(rows, metric):
    benches = list(dict.fromkeys(r["benchmark"] for r in rows))
    cells = defaultdict(dict)
    for r in rows:
        cells[r["run"] + "  " + r["setting"]][r["benchmark"]] = r[metric]
    best = {b: max((c[b] for c in cells.values() if b in c), default=None) for b in benches}
    table = []
    for key, c in cells.items():
        table.append([key] + [("-" if b not in c else fmt(c[b]) + ("*" if c[b] == best[b] else ""))
                              for b in benches])
    print_table(f"{metric} by benchmark (* best)", ["run / setting"] + benches, table)


def slot_acceptance(rows):
    """vidflash only: per draft slot, share of rounds reaching it that accepted it."""
    groups = defaultdict(list)
    for r in rows:
        if r["slot_accept"]:
            groups[r["run"] + "  " + r["setting"]].append([float(x) for x in r["slot_accept"].split()])
    if not groups:
        return
    table = []
    for key, accs in groups.items():
        K = min(len(a) for a in accs)
        table.append([key] + [fmt(mean(a[k] for a in accs)) for k in range(K)])
    K = max(len(t) for t in table) - 1
    print_table("vidflash per-slot acceptance (mean over benchmarks)", ["run / setting"] + [f"s{k + 1}" for k in range(K)],
                [t + [""] * (K + 1 - len(t)) for t in table])


def length_buckets(srows):
    """Tau by AR answer length: short answers (a letter, a number) leave little to speculate on."""
    edges = [(0, 8), (8, 32), (32, 128), (128, 10 ** 9)]
    name = lambda lo, hi: f"{lo}-{hi - 1}" if hi < 10 ** 9 else f"{lo}+"
    groups = defaultdict(lambda: defaultdict(list))
    for r in srows:
        for lo, hi in edges:
            if lo <= r["ar_len"] < hi:
                groups[r["run"] + "  " + r["setting"]][lo, hi].append(r["tau"])
    table = [[k] + [f"{fmt(mean(g[e]))} ({len(g[e])})" if g[e] else "-" for e in edges] for k, g in groups.items()]
    print_table("tau by AR answer length in tokens (prompts in brackets)", ["run / setting"] + [name(*e) for e in edges], table)

    share = defaultdict(lambda: defaultdict(list))
    for r in srows:
        share[r["run"]][r["benchmark"]].append(r["ar_len"])
    print("\nmedian AR answer length per benchmark: " + "; ".join(
        f"{run}: " + ", ".join(f"{b} {median(v):.0f}" for b, v in bs.items()) for run, bs in share.items()))


def mismatches(srows):
    bad = [r for r in srows if not r["match"]]
    if not bad:
        print("\nAll SD outputs match AR exactly.")
        return
    groups = defaultdict(list)
    for r in bad:
        groups[r["run"] + "  " + r["setting"]].append(r)
    print("\n## SD outputs that differ from AR (greedy SD should reproduce AR; a few fp ties are normal)")
    for key, rs in groups.items():
        where = ", ".join(f"{r['benchmark']}#{r['id']}" + (f"@{r['first_diff']}" if r["first_diff"] is not None else "")
                          for r in rs[:12])
        print(f"{key}: {len(rs)} prompts  {where}{' ...' if len(rs) > 12 else ''}")


def head_to_head(runs, samples):
    """Join runs that measured the same prompts (both scripts shuffle with seed 42, so
    equal --warmup gives the same rows; equal --max-new-tokens the same answer budget)
    and compare per-prompt tau. Returns rows for head_to_head.csv."""
    keyed = defaultdict(list)
    for run in runs:
        keyed[run["config"].get("warmup", 3), run["config"].get("max_new_tokens", 256)].append(run)
    out = []
    for group in keyed.values():
        settings = []  # (project, run, label, {(bench, id): tau}, {(bench, id): ar_text})
        for run in group:
            recs = samples[run["run"]]
            if not recs:
                continue
            labels = next(iter(recs.values()))["sd"]
            for label in labels:
                settings.append((run["project"], run["run"], label,
                                 {k: r["sd"][label]["raw_count"] / r["sd"][label]["steps"] for k, r in recs.items()},
                                 {k: r["ar"]["text"] for k, r in recs.items()}))
        projects = {s[0] for s in settings}
        if not {"dream", "vidflash"} <= projects:
            continue
        common = set.intersection(*(set(s[3]) for s in settings))
        if not common:
            continue
        # Best setting per project by mean tau on the shared prompts.
        best = {p: max((s for s in settings if s[0] == p), key=lambda s: mean(s[3][k] for k in common))
                for p in projects}
        d, v = best["dream"], best["vidflash"]
        same_ar = mean(d[4][k].strip() == v[4][k].strip() for k in common)
        print(f"\n## Head to head on {len(common)} shared prompts: best DREAM {d[1]} {d[2]} vs best vidflash {v[1]} {v[2]}")
        print(f"AR answers identical in both runs on {same_ar:.0%} of prompts "
              "(DREAM runs fp16 and vidflash bf16 by default, so some drift is expected)")
        benches = sorted({k[0] for k in common})
        table = []
        for b in benches:
            ks = [k for k in common if k[0] == b]
            dt, vt = [d[3][k] for k in ks], [v[3][k] for k in ks]
            wins = sum(x > y for x, y in zip(vt, dt))
            table.append([b, len(ks), fmt(mean(dt)), fmt(mean(vt)), fmt(mean(vt) - mean(dt), "+.2f"),
                          f"{wins}/{len(ks)}"])
        print_table("per-benchmark tau", ["benchmark", "n", "DREAM", "vidflash", "diff", "vidflash wins"], table)
        for k in sorted(common):
            row = {"benchmark": k[0], "id": k[1], "ar_same": d[4][k].strip() == v[4][k].strip(),
                   "ar_text": v[4][k][:200].replace("\n", " ")}
            for p, run, label, taus, _ in settings:
                row[f"{run} {label}"] = round(taus[k], 3)
            row["best_dream_tau"], row["best_vidflash_tau"] = d[3][k], v[3][k]
            out.append(row)
        gap = sorted(common, key=lambda k: v[3][k] - d[3][k])
        for title, ks in (("DREAM furthest ahead", gap[:5]), ("vidflash furthest ahead", gap[::-1][:5])):
            print(f"\n{title}:")
            for k in ks:
                print(f"  {k[0]}#{k[1]}  DREAM {d[3][k]:.2f}  vidflash {v[3][k]:.2f}  "
                      f"AR: {v[4][k][:90]!r}")
    return out


def diagnose_rows(found):
    rows = []
    for path, d in found:
        for drafter, arms in d["drafters"].items():
            for arm, r in arms.items():
                q = r["slot1_acc_by_dependence_quartile"]
                last = {g: v[-1] for g, v in r["attention_mass"].items()}
                rows.append({"file": os.path.basename(path), "drafter": drafter, "arm": arm,
                             "tau_offline": r["tau_offline"], "slot1": r["slot_acc"][0],
                             "slot1_Q1_low_dep": q[0], "slot1_Q4_high_dep": q[3],
                             **{f"tau_{b}": t for b, t in r["tau_offline_by_benchmark"].items()},
                             **{f"attn_last_{g}": v for g, v in last.items()}})
    if rows:
        groups = defaultdict(list)
        for r in rows:
            groups[r["file"], r["drafter"]].append(r)
        for (f, drafter), rs in groups.items():
            base = next((r["tau_offline"] for r in rs if r["arm"] == "base"), None)
            rs.sort(key=lambda r: -r["tau_offline"])
            print_table(f"diagnose {f}: {drafter} (offline tau; vs base = gain over the drafter as trained)",
                        ["arm", "tau", "vs base", "slot1", "Q1 low dep", "Q4 high dep", "attn img feat", "attn img emb"],
                        [(r["arm"], fmt(r["tau_offline"]), fmt(r["tau_offline"] - base, "+.2f") if base else "-",
                          fmt(r["slot1"]), fmt(r["slot1_Q1_low_dep"]), fmt(r["slot1_Q4_high_dep"]),
                          fmt(r.get("attn_last_image_feat")), fmt(r.get("attn_last_image_emb"))) for r in rs])
    return rows


def main():
    args = parse_args()
    roots = [r for r in args.roots if os.path.isdir(r)]
    for r in set(args.roots) - set(roots):
        print(f"skipping {r}: not a folder")
    runs = find_runs(roots, args.skip_smoke, args.min_samples)
    diag = find_diagnose(roots)
    if not runs and not diag:
        raise SystemExit("No runs found: point me at the folders holding the runs' out-dirs.")
    os.makedirs(args.out, exist_ok=True)

    rows = run_rows(runs)
    samples = {run["run"]: load_samples(run) for run in runs}
    srows = sample_rows(runs, samples)
    if rows:
        leaderboard(rows)
        per_benchmark(rows, "speedup")
        per_benchmark(rows, "tau")
        slot_acceptance(rows)
    if srows:
        length_buckets(srows)
        mismatches(srows)
    h2h = head_to_head(runs, samples)
    drows = diagnose_rows(diag)

    print()
    write_csv(os.path.join(args.out, "runs.csv"), rows)
    write_csv(os.path.join(args.out, "samples.csv"), srows)
    write_csv(os.path.join(args.out, "head_to_head.csv"), h2h)
    write_csv(os.path.join(args.out, "diagnose.csv"), drows)


if __name__ == "__main__":
    main()
