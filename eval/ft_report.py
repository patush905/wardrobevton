"""
Tables for the fine-tune evaluation (eval/ft_eval.py; protocol in
docs/finetune_eval.md). Local, no GPU: pulls each arm's metrics.json from the
wardrobe-ft-eval Volume and compares every arm with the no-LoRA baseline on
the same pairs and seed.

    python -m eval.ft_report --split val                 # every arm scored so far
    python -m eval.ft_report --split val --noise         # + the seed-noise table
    python -m eval.ft_report --split val --arms colour-real__step_5000 --per-pair
    python -m eval.ft_report --split test --baseline base@prod --arms 'colour-real__step_10000@prod'
    python -m eval.ft_report --split val --images base colour-real__step_5000   # for eval/ab_page.py

Per arm and metric: the mean on both arms, the mean paired difference
(arm - baseline) with a bootstrap 95% CI (10,000 resamples of the pairs,
percentile), a Wilcoxon signed-rank p and a sign-test p, and how many pairs
moved each way by more than the metric's "visible" step. "better" already
accounts for direction (SSIM and dino_sim are better higher, the rest lower).

Files land in eval/results/_finetune/<split>/<tag>/; report.json there holds
the table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LOCAL = Path("eval/results/_finetune")
VOLUME = "wardrobe-ft-eval"
# metric: (kind, higher is better, a step worth calling a change for one pair)
METRICS = {
    "colour_de": ("fp", False, 3.0),
    "group_de": ("fp", False, 3.0),
    "group_ab": ("fp", False, 3.0),
    "dino_sim": ("fp", True, 0.05),
    "ssim": ("viton", True, 0.01),
    "lpips": ("viton", False, 0.01),
}
BOOT = 10_000


def volume():
    import modal

    return modal.Volume.from_name(VOLUME)


def pull(split: str, tags: list[str] | None = None, refresh: bool = False) -> list[str]:
    """Download metrics.json of every finished arm (or of `tags`). Returns the tags found locally."""
    vol = volume()
    try:
        entries = [e.path.split("/")[-1] for e in vol.listdir(split)]
    except Exception as e:
        print(f"could not list the Volume ({e!r}); using local copies")
        entries = []
    for tag in entries:
        if tag.startswith("_") or tag.startswith("smoke") or (tags and tag not in tags):
            continue
        dst = LOCAL / split / tag / "metrics.json"
        if dst.exists() and not refresh:
            continue
        try:
            blob = b"".join(vol.read_file(f"{split}/{tag}/metrics.json"))
        except Exception:
            continue  # still running
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
    return sorted(p.parent.name for p in (LOCAL / split).glob("*/metrics.json"))


def pull_images(split: str, tags: list[str]) -> None:
    """Results of `tags` and the inputs, for the A/B page and for looking."""
    import subprocess
    import sys

    # The CLI downloads a folder in parallel; file by file through the API is slow.
    modal = str(Path(sys.executable).parent / "modal")
    (LOCAL / split).mkdir(parents=True, exist_ok=True)
    for tag in ["_inputs", *tags]:
        subprocess.run([modal, "volume", "get", "--force", VOLUME, f"{split}/{tag}", str(LOCAL / split)],
                       check=True, capture_output=True)
        print(f"pulled {split}/{tag}")


def rows_of(split: str, tag: str) -> dict:
    m = json.loads((LOCAL / split / tag / "metrics.json").read_text())
    return {(r["kind"], str(r["n"])): r for r in m["rows"]}


def paired(a: dict, b: dict, metric: str) -> tuple[np.ndarray, np.ndarray, list]:
    """Values of `metric` on the pairs both arms have. a = baseline, b = arm."""
    kind = METRICS[metric][0]
    keys = [k for k in a if k[0] == kind and k in b
            and a[k].get(metric) is not None and b[k].get(metric) is not None]
    return np.array([a[k][metric] for k in keys]), np.array([b[k][metric] for k in keys]), keys


def bootstrap_ci(d: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def compare(a: dict, b: dict, metric: str) -> dict | None:
    from scipy import stats

    x, y, keys = paired(a, b, metric)
    if len(x) < 5:
        return None
    _, higher, step = METRICS[metric]
    d = y - x
    gain = d if higher else -d  # > 0 = the arm is better
    lo, hi = bootstrap_ci(d)
    nonzero = d[d != 0]
    wilcoxon = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) >= 5 else float("nan")
    ups, downs = int((gain > 0).sum()), int((gain < 0).sum())
    sign = float(stats.binomtest(ups, ups + downs, 0.5).pvalue) if ups + downs else float("nan")
    out = {
        "n": len(x), "base": float(x.mean()), "arm": float(y.mean()), "diff": float(d.mean()),
        "ci": [lo, hi], "wilcoxon_p": wilcoxon, "sign_p": sign,
        "better": int((gain > step).sum()), "worse": int((gain < -step).sum()),
        "base_median": float(np.median(x)), "arm_median": float(np.median(y)),
        "verdict": "same" if lo <= 0 <= hi else ("better" if (d.mean() > 0) == higher else "worse"),
    }
    if metric == "colour_de":
        out["base_off"], out["arm_off"] = float((x > 20).mean()), float((y > 20).mean())
    return out


def fmt(metric: str, c: dict) -> str:
    digits = 3 if metric in ("ssim", "lpips", "dino_sim") else 1
    f = lambda v: f"{v:.{digits}f}"  # noqa: E731
    extra = f"  median {f(c['base_median'])} -> {f(c['arm_median'])}"
    if "base_off" in c:
        extra += f"  >20: {c['base_off']:.0%} -> {c['arm_off']:.0%}"
    return (f"  {metric:9s} n={c['n']:3d}  {f(c['base'])} -> {f(c['arm'])}  diff {c['diff']:+.{digits}f} "
            f"[{c['ci'][0]:+.{digits}f}, {c['ci'][1]:+.{digits}f}]  wilcoxon p={c['wilcoxon_p']:.3f} "
            f"sign p={c['sign_p']:.3f}  better/worse {c['better']}/{c['worse']}  {c['verdict'].upper()}{extra}")


def sort_key(tag: str):
    run, _, rest = tag.partition("__step_")
    step = rest.split("@")[0]
    return (run, int(step) if step.isdigit() else 0, tag)


def noise_table(split: str, tags: list[str], lora_tag: str = "base") -> dict:
    """Seed noise from <arm>@noise1, @s2@noise, @s4@noise: how far a metric moves
    when only the seed changes."""
    seeds = {"1 (repeat)": f"{lora_tag}@noise1", "2": f"{lora_tag}@s2@noise", "4": f"{lora_tag}@s4@noise"}
    have = {s: rows_of(split, t) for s, t in seeds.items() if t in tags}
    if lora_tag in tags:
        have = {"1": rows_of(split, lora_tag), **have}
    out = {}
    if len(have) < 2:
        print("  no seed-noise runs yet")
        return out
    n_full = {m: sum(k[0] == METRICS[m][0] for k in rows_of(split, lora_tag)) if lora_tag in tags else 0 for m in METRICS}
    for metric in METRICS:
        kind = METRICS[metric][0]
        subset = None
        for s, rows in have.items():
            if s == "1":
                continue
            keys = {k for k, r in rows.items() if k[0] == kind and r.get(metric) is not None}
            subset = keys if subset is None else subset & keys
        if not subset:
            continue
        subset = sorted(k for k in subset if all(k in rows and rows[k].get(metric) is not None for rows in have.values()))
        table = {s: np.array([rows[k][metric] for k in subset]) for s, rows in have.items()}
        row = {"pairs": len(subset), "mean_by_seed": {s: float(v.mean()) for s, v in table.items()}}
        if "1" in table and "1 (repeat)" in table:
            row["repeat_max_abs"] = float(np.abs(table["1"] - table["1 (repeat)"]).max())
        distinct = [s for s in table if s != "1 (repeat)"] if "1" in table else list(table)
        diffs = [table[p] - table[q] for i, p in enumerate(distinct) for q in distinct[i + 1 :]]
        if diffs:
            # SD of the paired difference between two seeds of one model, pooled
            # over the seed pairs: the spread a "no real change" comparison has.
            sd = float(np.sqrt(np.mean([d.var(ddof=1) for d in diffs])))
            row["seed_diff_sd"] = sd
            row["subset_mean_diffs"] = [float(d.mean()) for d in diffs]
            if n_full[metric]:
                row["floor_full_split"] = 1.96 * sd / np.sqrt(n_full[metric])
        out[metric] = row
        digits = 3 if metric in ("ssim", "lpips", "dino_sim") else 1
        means = "  ".join(f"s{s}: {v:.{digits}f}" for s, v in row["mean_by_seed"].items())
        line = f"  {metric:9s} {len(subset):2d} pairs  {means}"
        if "repeat_max_abs" in row:
            line += f"  | same seed twice: max |diff| {row['repeat_max_abs']:.{digits + 1}f}"
        if "seed_diff_sd" in row:
            line += (f"  | seed-vs-seed: per-pair SD {sd:.{digits}f}, subset mean moved "
                     + ", ".join(f"{d:+.{digits}f}" for d in row["subset_mean_diffs"]))
        if row.get("floor_full_split"):
            line += f"  | 95% band for a mean difference on the full split: +-{row['floor_full_split']:.{digits}f}"
        print(line)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Paired statistics for the fine-tune evaluation.")
    p.add_argument("--split", default="val")
    p.add_argument("--baseline", default="base")
    p.add_argument("--arms", nargs="*", default=[], help="tags to report (default: every LoRA arm with default settings)")
    p.add_argument("--noise", action="store_true", help="also print the seed-noise table")
    p.add_argument("--per-pair", action="store_true", help="list the pairs that moved most, per metric")
    p.add_argument("--images", nargs="*", default=[], metavar="TAG", help="download these arms' images (and the inputs)")
    p.add_argument("--no-pull", action="store_true", help="use the local copies only")
    p.add_argument("--refresh", action="store_true", help="download metrics.json again")
    args = p.parse_args(argv)

    tags = (sorted(q.parent.name for q in (LOCAL / args.split).glob("*/metrics.json"))
            if args.no_pull else pull(args.split, refresh=args.refresh))
    if args.images:
        pull_images(args.split, args.images)
    if args.baseline not in tags:
        print(f"no baseline yet ({args.split}/{args.baseline}); arms found: {tags}")
        return 1
    base = rows_of(args.split, args.baseline)
    arms = args.arms or sorted((t for t in tags if "@" not in t and t != args.baseline), key=sort_key)
    report = {"split": args.split, "baseline": args.baseline, "arms": {}}

    b = {m: [r[m] for k, r in base.items() if k[0] == METRICS[m][0] and r.get(m) is not None] for m in METRICS}
    failed = sum("failed" in r for r in base.values())
    print(f"{args.split}: baseline {args.baseline}, {len(base)} pairs ({failed} failed)")
    print("  " + "  ".join(f"{m} {np.mean(v):.3f} (n={len(v)})" for m, v in b.items() if v))
    de = np.array(b["colour_de"])
    if len(de):
        print(f"  colour_de median {np.median(de):.1f}, >20: {(de > 20).mean():.0%}; "
              f"group_de median {np.median(b['group_de']):.1f}")
    report["baseline_means"] = {m: float(np.mean(v)) for m, v in b.items() if v}

    for tag in arms:
        if tag not in tags:
            print(f"\n{tag}: not scored yet")
            continue
        arm = rows_of(args.split, tag)
        print(f"\n{tag}  (arm - baseline, same pairs and seed; {sum('failed' in r for r in arm.values())} failed)")
        report["arms"][tag] = {}
        for metric in METRICS:
            c = compare(base, arm, metric)
            if c is None:
                continue
            report["arms"][tag][metric] = c
            print(fmt(metric, c))
            if args.per_pair:
                x, y, keys = paired(base, arm, metric)
                order = np.argsort(y - x)
                show = lambda idx: " ".join(f"#{keys[i][1]}:{y[i] - x[i]:+.2f}" for i in idx)  # noqa: E731
                print(f"      lowest diff: {show(order[:8])}\n      highest diff: {show(order[::-1][:8])}")

    if not args.no_pull:
        # Early-stopping verdicts written by the watcher (eval/ft_eval.py::watch).
        try:
            vol = volume()
            for e in vol.listdir(f"{args.split}/_early_stop"):
                v = json.loads(b"".join(vol.read_file(e.path)))
                report.setdefault("early_stop", {})[v["run"]] = v
                print(f"\nEARLY STOP {v['run']}: {v['reason']}  "
                      f"({'stop requested' if v['stop_requested'] else 'verdict only, run not stopped'}, {v['time']})")
        except Exception:
            pass  # no verdicts yet

    if args.noise:
        print(f"\nseed noise ({args.baseline.split('@')[0]}, colour correction off)")
        report["noise"] = noise_table(args.split, tags)
    (LOCAL / args.split).mkdir(parents=True, exist_ok=True)
    (LOCAL / args.split / "report.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
