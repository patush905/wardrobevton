"""
FASHN VTON v1.5 (modal_app/fashn_app.py, the deployed wardrobe-fashn app)
against Leffa, beyond what street_eval --model fashn measures.

    python -m eval.street_eval --dataset fashionpedia --n 100 --model fashn --name fp_fashn
    python -m eval.fashn_eval viton --leffa <a Leffa leffa_eval run> --n 30
    python -m eval.fashn_eval ab --leffa <a Leffa street_eval run> --fashn eval/results/fp_fashn

viton   VITON-HD paired: each person in their own top, so the photo itself is
        the right answer. SSIM / LPIPS exactly as leffa_eval scores Leffa
        (both images resized to 768x1024, LPIPS-alex), on the pairs of the
        Leffa run named, whose paired.png files are scored again alongside.
        FASHN paints a 3:4 photo at 576x768, so its output is upscaled 1.33x
        for the comparison and Leffa's is not. Scored twice: as served, and
        "raw" (the model's own output, no restore / colour / paste-back) -
        restoring the background from the photo is worth SSIM on its own.
        Writes eval/results/<name>/ (default viton_fashn).

ab      A blind A/B page (eval/ab_page.py) of two street_eval runs over the
        same pairs. The two models frame their output differently - Leffa
        pads the photo to 768x1024 with white, FASHN returns the photo's own
        aspect at up to 576x864 - which would give the arms away, so Leffa's
        padding is cut off and FASHN's image is resized to the same size.
        Writes eval/results/_ab_fashn/page/ab.html.
"""

from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RESULTS = Path("eval/results")


def viton(args) -> int:
    import modal
    import numpy as np

    from eval.leffa_eval import app, score

    leffa_dir, inputs = Path(args.leffa), Path(args.inputs)
    out = RESULTS / args.name
    people = [p["person"] for p in json.loads((leffa_dir / "metrics.json").read_text())["per_pair"]][: args.n]
    fashn = modal.Cls.from_name("wardrobe-fashn", "Fashn")()

    def run_one(person: str) -> None:
        d = out / Path(person).stem
        d.mkdir(parents=True, exist_ok=True)
        if (d / "paired.png").exists():
            return
        try:
            res = fashn.run.remote((inputs / "image" / person).read_bytes(), (inputs / "cloth" / person).read_bytes(),
                                   steps=args.steps, seed=args.seed, keep_raw=True)
        except Exception as e:  # one bad pair shouldn't sink the run
            print(f"{person} failed: {e}", flush=True)
            return
        (d / "paired.png").write_bytes(res["image"])
        (d / "raw.png").write_bytes(res["raw"])
        (d / "applied.json").write_text(json.dumps({**res["applied"], "timings": res["timings"], "gpu": res["gpu"]}))
        print(f"done {person}", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run_one, people))

    leffa_png = {p: next(leffa_dir.glob(f"{Path(p).stem}__*/paired.png"), None) for p in people}
    people = [p for p in people if (out / Path(p).stem / "paired.png").exists() and leffa_png[p]]
    arms = {"fashn": lambda p: out / Path(p).stem / "paired.png",
            "fashn_raw": lambda p: out / Path(p).stem / "raw.png",
            "leffa": lambda p: leffa_png[p]}
    with modal.enable_output(), app.run():
        scores = {arm: score.remote([((inputs / "image" / p).read_bytes(), path(p).read_bytes()) for p in people])
                  for arm, path in arms.items()}
    summary = {"pairs": len(people), "steps": args.steps, "leffa_run": str(leffa_dir)}
    for arm, rows in scores.items():
        ssim, lp = np.array([r["ssim"] for r in rows]), np.array([r["lpips"] for r in rows])
        summary[arm] = {"ssim_mean": float(ssim.mean()), "ssim_std": float(ssim.std()),
                        "lpips_mean": float(lp.mean()), "lpips_std": float(lp.std()),
                        "per_pair": [{"person": p, **r} for p, r in zip(people, rows)]}
        print(f"{arm:10s} SSIM {ssim.mean():.3f} ± {ssim.std():.3f}   LPIPS {lp.mean():.3f} ± {lp.std():.3f}   ({len(rows)} pairs)")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return 0


def unpad(framed, person_size: tuple[int, int]):
    """Leffa's 768x1024 frame (the photo scaled to fit, centred on white) cut back to the photo."""
    (w, h), (w0, h0) = framed.size, person_size
    s = min(w / w0, h / h0)
    nw, nh = int(w0 * s), int(h0 * s)
    left, top = (w - nw) // 2, (h - nh) // 2
    return framed.crop((left, top, left + nw, top + nh))


def ab(args) -> int:
    from PIL import Image, ImageOps

    from eval.ab_page import build

    leffa_dir, fashn_dir, inputs = Path(args.leffa), Path(args.fashn), Path(args.inputs)
    root = RESULTS / "_ab_fashn"
    for sub in ("leffa/fp", "fashn/fp", "inputs/fp"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for p in json.loads((fashn_dir / "metrics.json").read_text())["per_pair"]:
        d = f"{Path(p['person']).stem}__{Path(p['cloth']).stem}"
        a, b = leffa_dir / d / "result.png", fashn_dir / d / "result.png"
        if not a.exists() or not b.exists():
            continue
        person = ImageOps.exif_transpose(Image.open(inputs / "person" / p["person"])).convert("RGB")
        left = unpad(Image.open(a).convert("RGB"), person.size)
        right = Image.open(b).convert("RGB").resize(left.size, Image.LANCZOS)
        left.save(root / "leffa/fp" / f"{p['n']}.jpg", quality=93)
        right.save(root / "fashn/fp" / f"{p['n']}.jpg", quality=93)
        person.resize(left.size, Image.LANCZOS).save(root / "inputs/fp" / f"{p['n']}_person.jpg", quality=90)
        cloth = Image.open(inputs / "cloth" / p["cloth"]).convert("RGB")
        cloth.save(root / "inputs/fp" / f"{p['n']}_cloth.jpg", quality=90)
        n += 1
    made = build(root / "leffa", root / "fashn", root / "inputs", root / "page", ["fp"], ("leffa", "fashn-v1.5"), args.seed)
    print(f"{made} of {n} pairs -> {root / 'page' / 'ab.html'}\nkey (do not open before rating): {root / 'page' / 'ab_key.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FASHN VTON v1.5 against Leffa.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("viton", help="VITON-HD paired SSIM / LPIPS")
    v.add_argument("--leffa", required=True, help="a leffa_eval run folder: its pairs, and its paired.png to score alongside")
    v.add_argument("--inputs", default=str(RESULTS / "_inputs"), help="folder with image/ and cloth/ (leffa_eval's cache)")
    v.add_argument("--n", type=int, default=30)
    v.add_argument("--steps", type=int, default=30)
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--name", default="viton_fashn")
    v.set_defaults(fn=viton)
    a = sub.add_parser("ab", help="blind A/B page, Leffa vs FASHN")
    a.add_argument("--leffa", required=True, help="a street_eval run folder of Leffa")
    a.add_argument("--fashn", default=str(RESULTS / "fp_fashn"), help="a street_eval --model fashn run folder")
    a.add_argument("--inputs", default=str(RESULTS / "_inputs" / "fashionpedia"))
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(fn=ab)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
