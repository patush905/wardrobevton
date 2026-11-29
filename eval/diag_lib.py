"""
Shared helpers for the eval/diag_*.py diagnostics experiments.

Reads the cached Fashionpedia inputs and the baseline run from the MAIN
checkout (eval/results is gitignored, so a worktree does not have them) and
writes everything new under this checkout's eval/results/diag_*.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

MAIN = Path("/Users/paritoshpaudel/wardrobevton/wardrobevton/eval/results")
INPUTS = MAIN / "_inputs" / "fashionpedia"
BASE = MAIN / "fashionpedia_eval"
OUT = Path(__file__).resolve().parent / "results"
W, H = 768, 1024


def pairs() -> dict[int, dict]:
    """Pair number -> {n, person, cloth, colour_de (baseline), dir}."""
    rows = json.loads((BASE / "metrics.json").read_text())["per_pair"]
    for r in rows:
        r["dir"] = f"{Path(r['person']).stem}__{Path(r['cloth']).stem}"
    return {r["n"]: r for r in rows}


def person_bytes(r) -> bytes:
    return (INPUTS / "person" / r["person"]).read_bytes()


def cloth_bytes(r) -> bytes:
    return (INPUTS / "cloth" / r["cloth"]).read_bytes()


def cloth_mask_bytes(r) -> bytes | None:
    p = INPUTS / "cloth-mask" / r["cloth"]
    return p.read_bytes() if p.exists() else None


def fit(img: np.ndarray, w: int = W, h: int = H, fill=255) -> np.ndarray:
    """Leffa's resize_and_center: scale to fit, centre, pad (white)."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((h, w) + img.shape[2:], fill, img.dtype)
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas[y : y + nh, x : x + nw] = r
    return canvas


def imread(path_or_bytes, flag=cv2.IMREAD_COLOR):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(path_or_bytes, np.uint8), flag)
    return cv2.imread(str(path_or_bytes), flag)


def overlay(img: np.ndarray, mask: np.ndarray, colour=(0, 0, 255), alpha=0.45) -> np.ndarray:
    """Tint mask (bool, same size) over img and draw its outline."""
    out = img.copy()
    out[mask] = (out[mask] * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)
    cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnt, -1, colour, 2)
    return out


def label(img: np.ndarray, text: str, scale=0.6) -> np.ndarray:
    out = img.copy()
    for i, line in enumerate(text.split("\n")):
        y = 20 + i * 22
        cv2.putText(out, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(out, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def tile(img: np.ndarray | None, text: str = "", size=(288, 384)) -> np.ndarray:
    if img is None:
        img = np.full((size[1], size[0], 3), 200, np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return label(fit(img, *size), text) if text else fit(img, *size)


def grid(rows: list[list[np.ndarray]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    width = max(len(r) for r in rows)
    blank = np.full_like(rows[0][0], 255)
    cv2.imwrite(str(path), np.vstack([np.hstack(r + [blank] * (width - len(r))) for r in rows]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def lab_median(img_bgr: np.ndarray, m: np.ndarray) -> np.ndarray:
    px = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
    med = np.median(px, 0)
    return np.array([med[0] * 100 / 255, med[1] - 128, med[2] - 128])


def garment_lab(r) -> np.ndarray:
    """Median Lab of the store garment (its cloth-mask)."""
    g = imread(cloth_bytes(r))
    gm = imread(cloth_mask_bytes(r), cv2.IMREAD_GRAYSCALE) > 127
    return lab_median(g, gm)


def result_lab(result: bytes, mask: bytes) -> np.ndarray:
    """Median Lab of the core of the repainted area, as street_eval.colour_de does."""
    r, rm = imread(result), imread(mask, cv2.IMREAD_GRAYSCALE) > 127
    if rm.shape != r.shape[:2]:
        rm = cv2.resize(rm.astype(np.uint8), (r.shape[1], r.shape[0])) > 0
    dist = cv2.distanceTransform(rm.astype(np.uint8), cv2.DIST_L2, 5)
    return lab_median(r, dist >= 0.5 * dist.max())


def colour_de(r, result: bytes, mask: bytes) -> float:
    """street_eval.colour_de for pair r."""
    return float(np.linalg.norm(garment_lab(r) - result_lab(result, mask)))


def run_jobs(name: str, jobs: list[dict], concurrency: int = 8) -> list[dict]:
    """Run try-ons on an ephemeral Modal app, resumable.

    jobs: {"key": unique name, "person": bytes, "cloth": bytes, "kwargs": {...},
    "knobs": {...} (optional, see eval/diag_app.py)}.
    Writes OUT/<name>/<key>/{result.png,mask.png,applied.json}; returns the jobs
    with "result"/"mask" paths added (missing if the call failed).
    """
    import modal

    from eval.diag_app import Diag
    from modal_app.leffa_app import app

    out = OUT / name
    todo = [j for j in jobs if not (out / j["key"] / "result.png").exists()]
    if todo:
        with modal.enable_output(), app.run():
            leffa = Diag()

            def one(j):
                d = out / j["key"]
                d.mkdir(parents=True, exist_ok=True)
                try:
                    res = leffa.run.remote(j["person"], j["cloth"], j.get("knobs"), **j["kwargs"])
                except Exception as e:  # noqa: BLE001
                    print(f"{j['key']} failed: {e}", flush=True)
                    return
                (d / "result.png").write_bytes(res["image"])
                (d / "mask.png").write_bytes(res["mask"])
                (d / "applied.json").write_text(json.dumps(res["applied"]))
                (d / "stats.json").write_text(json.dumps({"stats": res.get("stats", []), "info": res.get("info", {})}))
                print(f"done {j['key']}", flush=True)

            with ThreadPoolExecutor(concurrency) as pool:
                list(pool.map(one, todo))
    for j in jobs:
        d = out / j["key"]
        if (d / "result.png").exists():
            j["result"], j["mask"] = d / "result.png", d / "mask.png"
    return jobs
