"""
Fine-tune evaluation that runs entirely on Modal (protocol: docs/finetune_eval.md).

One GPU function, `evaluate`, runs one ARM (no LoRA, or one LoRA checkpoint)
over one SPLIT (eval/splits/<split>.csv) and writes per-pair metrics and the
generated images to the `wardrobe-ft-eval` Volume. A CPU function, `watch`,
polls training runs on the tryon-weights Volume and starts `evaluate` for
every new step_<N> checkpoint, so checkpoints are scored without anyone
waiting for them.

    # the no-LoRA baseline on the validation split (once)
    modal run --detach -m eval.ft_eval::run --split val --spawn
    # one checkpoint by hand
    modal run --detach -m eval.ft_eval::run --split val --lora colour-aug/step_7500 --spawn
    # seed noise: 20+20 pairs of the split, seeds 1 (a repeat), 2 and 4
    modal run --detach -m eval.ft_eval::noise --split val
    # score every new checkpoint of these runs until they finish; end the
    # --early-stop runs when one is clearly worse than no LoRA (see watch)
    modal run --detach -m eval.ft_eval::start_watch --runs colour-aug,colour-gentle,colour-real \\
        --early-stop colour-gentle,colour-real
    # the tables (local, no GPU)
    python -m eval.ft_report --split val

Same pipeline as the site (Leffa.generate, today's code) with the colour
correction off unless --colour-mode says otherwise:
  fp      Fashionpedia everyday photos, 30 steps, seed 1 - as eval/street_eval.py.
          colour_de (street_eval.colour_de), group_de / group_ab
          (palette_eval.group_de), dino_sim (below).
  viton   VITON-HD test, the person with their own top (paired), 50 steps,
          seed 1 - as eval/leffa_eval.py. SSIM, LPIPS (the same code as
          leffa_eval.score, in the same image).
  vitonu  VITON-HD test, the person with the top test_pairs.txt assigns
          (unpaired). No metric; images for the blind A/B page. Off by default.

dino_sim: cosine similarity of DINOv2 ViT-S/14 CLS embeddings of the garment
photo (cropped to its cloth-mask) and of the repainted area of the result
(cropped to the mask, the rest white). A texture/print/shape signal that does
not look at colour alone. Secondary: see the protocol for how well it tells
the right garment from a wrong one.

Volume layout, wardrobe-ft-eval:/<split>/<tag>/
    metrics.json            config, timings, one row per pair
    rows.jsonl              the same rows as they are made (a restart resumes)
    fp/<n>.jpg, fp/<n>_mask.png, viton/<n>.jpg, vitonu/<n>.jpg
and /<split>/_inputs/<kind>/<n>_person.jpg, <n>_cloth.jpg.
<tag> is "base" or the LoRA name with / -> __ (colour-aug__step_7500), plus
"@s<seed>", "@<colour mode>", "@noise" when those are not the defaults.

The Leffa class is used directly inside the function (not through
Leffa(lora=...).run.remote): same load() and generate(), one container, no
second app to keep warm.
"""

from __future__ import annotations

import modal

from modal_app.leffa_app import LORA_DIR, Leffa, image, weights

app = modal.App("wardrobe-ft-eval")

data = modal.Volume.from_name("wardrobe-data")
street = modal.Volume.from_name("wardrobe-street")
out = modal.Volume.from_name("wardrobe-ft-eval", create_if_missing=True)

VITON = "/data/viton-hd/zalando-hd-resized/test"
FP_IMAGES = "/street/fashionpedia/images"
OUT = "/evalout"
SPLITS = "/splits"

gpu_image = image.add_local_python_source("eval").add_local_dir("eval/splits", SPLITS)
# The image eval/leffa_eval.py scores SSIM / LPIPS in, so the numbers are comparable.
metrics_image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("torch==2.4.0", "torchvision==0.19.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("lpips==0.1.4", "scikit-image==0.24.0", "numpy==1.26.4", "pillow")
    .add_local_python_source("modal_app", "eval")
)
watch_image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("numpy==1.26.4", "scipy")
    .add_local_python_source("modal_app", "eval")
    .add_local_dir("eval/splits", SPLITS)
)

NOISE_PAIRS = 20  # per kind, for the seed-noise runs
NOISE_SEEDS = (1, 2, 4)


def tag_of(lora: str, seed: int = 1, colour_mode: str = "off", noise: bool = False) -> str:
    tag = lora.strip("/").replace("/", "__") if lora else "base"
    if seed != 1:
        tag += f"@s{seed}"
    if colour_mode != "off":
        tag += f"@{colour_mode or 'prod'}"
    if noise:
        tag += "@noise"
        if seed == 1:
            tag += "1"  # the repeat of seed 1: base@noise1
    return tag


def read_split(text: str, kinds: list[str], noise: bool = False) -> list[dict]:
    """eval/splits/<split>.csv -> rows {"kind", "n", "person", "cloth"}. The csv
    has kind fp or viton; vitonu rows are the viton rows again (unpaired)."""
    import csv
    import io

    rows = list(csv.DictReader(io.StringIO(text)))
    picked = []
    for kind in kinds:
        mine = [dict(r, kind=kind) for r in rows if r["kind"] == ("viton" if kind == "vitonu" else kind)]
        if noise:
            mine = mine[:: max(1, len(mine) // NOISE_PAIRS)][:NOISE_PAIRS]
        picked += mine
    return picked


@app.function(image=metrics_image, cpu=8, memory=8192, timeout=1800)
def score_paired(items: list[tuple[bytes, bytes]]) -> list[dict]:
    """(ground truth, generated) image bytes -> SSIM and LPIPS. eval.leffa_eval.score, verbatim."""
    import io

    import lpips
    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import structural_similarity

    net = lpips.LPIPS(net="alex")
    load = lambda b: np.array(Image.open(io.BytesIO(b)).convert("RGB").resize((768, 1024)))  # noqa: E731
    tensor = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float() / 127.5 - 1  # noqa: E731

    res = []
    for gt_bytes, gen_bytes in items:
        gt, gen = load(gt_bytes), load(gen_bytes)
        with torch.no_grad():
            lp = net(tensor(gt), tensor(gen)).item()
        ssim = structural_similarity(gt, gen, channel_axis=2, data_range=255)
        res.append({"ssim": float(ssim), "lpips": float(lp)})
    return res


@app.function(
    gpu="L40S",
    image=gpu_image,
    volumes={"/weights": weights, "/data": data, "/street": street, OUT: out},
    cpu=4,
    memory=24576,
    timeout=3 * 3600,
    retries=modal.Retries(max_retries=2, initial_delay=30.0, backoff_coefficient=1.0),
)
def evaluate(
    lora: str = "",
    split: str = "val",
    kinds: str = "fp,viton",
    seed: int = 1,
    colour_mode: str = "off",
    noise: bool = False,
    limit: int = 0,
    tag: str = "",
) -> dict:
    """One arm over one split. colour_mode "" = the production default.
    limit: only the first N pairs of each kind (smoke tests; use a --tag)."""
    import io
    import json
    import os
    import shutil
    import time

    import cv2
    import numpy as np
    import torch
    from PIL import Image

    import eval.street_eval as se
    from eval import palette_eval as pe
    from modal_app import preprocessing as pp

    # street_eval imports these only on a laptop; colour_de needs them here.
    se.cv2, se.np = cv2, np

    tag = tag or tag_of(lora, seed, colour_mode, noise)
    root = f"{OUT}/{split}/{tag}"
    inputs = f"{OUT}/{split}/_inputs"
    os.makedirs(root, exist_ok=True)
    rows = read_split(open(f"{SPLITS}/{split}.csv").read(), kinds.split(","), noise)
    if limit:
        seen: dict = {}
        rows = [r for r in rows if seen.setdefault(r["kind"], []).append(1) or len(seen[r["kind"]]) <= limit]
    done = {}
    if os.path.exists(f"{root}/rows.jsonl"):
        for line in open(f"{root}/rows.jsonl"):
            r = json.loads(line)
            done[(r["kind"], r["n"])] = r
    print(f"{tag}: {len(rows)} pairs, {len(done)} already done", flush=True)

    started = time.time()
    user_cls = Leffa._get_user_cls()
    leffa = user_cls.__new__(user_cls)
    leffa.lora = lora
    user_cls.__dict__["load"]._get_raw_f()(leffa)
    load_s = time.time() - started
    print(f"loaded in {load_s:.0f}s" + (f" with {LORA_DIR}/{lora}" if lora else ""), flush=True)

    dino = None
    if any(r["kind"] == "fp" for r in rows):
        try:
            from transformers import AutoModel

            dino = AutoModel.from_pretrained("facebook/dinov2-small").cuda().eval()
        except Exception as e:  # a secondary metric: never lose the run to it
            print(f"DINOv2 not loaded, dino_sim skipped: {e!r}", flush=True)

    def embed(rgb: np.ndarray) -> "torch.Tensor":
        x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        with torch.no_grad():
            feats = dino(pixel_values=torch.from_numpy(x).permute(2, 0, 1)[None].cuda()).last_hidden_state
        return torch.nn.functional.normalize(feats[0, 0].float(), dim=0)

    def region(rgb: np.ndarray, m: np.ndarray) -> np.ndarray:
        """rgb cropped to the box of m, white outside m."""
        ys, xs = np.nonzero(m)
        crop = np.where(m[..., None], rgb, 255)[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return np.ascontiguousarray(crop.astype(np.uint8))

    def rgb_of(b: bytes) -> np.ndarray:
        return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))

    def save_inputs(r: dict, person: str, cloth: str) -> None:
        d = f"{inputs}/{r['kind']}"
        os.makedirs(d, exist_ok=True)
        for src, name in ((person, "person"), (cloth, "cloth")):
            if not os.path.exists(f"{d}/{r['n']}_{name}.jpg"):
                shutil.copy(src, f"{d}/{r['n']}_{name}.jpg")

    def save_result(r: dict, res: dict, mask: bool) -> None:
        d = f"{root}/{r['kind']}"
        os.makedirs(d, exist_ok=True)
        Image.open(io.BytesIO(res["image"])).convert("RGB").save(f"{d}/{r['n']}.jpg", quality=92)
        if mask:
            Image.open(io.BytesIO(res["mask"])).convert("1").save(f"{d}/{r['n']}_mask.png")

    def record(r: dict) -> None:
        done[(r["kind"], r["n"])] = r
        with open(f"{root}/rows.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")

    switches = {"seed": seed, "colour_mode": colour_mode}
    gen_s, made = 0.0, 0
    pending, calls = [], []  # paired results waiting for SSIM / LPIPS

    def flush_paired() -> None:
        if pending:
            calls.append(([r for r, _, _ in pending], score_paired.spawn([(gt, gen) for _, gt, gen in pending])))
            pending.clear()

    for i, r in enumerate(rows):
        if (r["kind"], r["n"]) in done:
            continue
        r = dict(r)
        if r["kind"] == "fp":
            person, cloth = f"{FP_IMAGES}/{r['person']}", f"{VITON}/cloth/{r['cloth']}"
            steps = 30
        else:
            own = r["person"] if r["kind"] == "viton" else r["cloth"]
            person, cloth = f"{VITON}/image/{r['person']}", f"{VITON}/cloth/{own}"
            steps = 50
        save_inputs(r, person, cloth)
        person_b, cloth_b = open(person, "rb").read(), open(cloth, "rb").read()
        t = time.time()
        try:
            res = leffa.generate(person_b, cloth_b, steps=steps, **switches)
        except Exception as e:  # one bad pair shouldn't sink the run
            print(f"{r['kind']} #{r['n']} failed: {e}", flush=True)
            record({**r, "failed": str(e)[:200], "no_person": "couldn't find a person" in str(e)})
            continue
        r["seconds"] = round(time.time() - t, 2)
        gen_s, made = gen_s + r["seconds"], made + 1
        r["applied"] = res["applied"]
        save_result(r, res, mask=r["kind"] == "fp")

        if r["kind"] == "fp":
            mask_path = f"{VITON}/cloth-mask/{r['cloth']}"
            gm_b = open(mask_path, "rb").read() if os.path.exists(mask_path) else None
            r["colour_de"] = se.colour_de(cloth_b, gm_b, res["image"], res["mask"])
            result = rgb_of(res["image"])
            m = np.asarray(Image.open(io.BytesIO(res["mask"])).convert("L").resize(result.shape[1::-1])) > 127
            garment = rgb_of(cloth_b)
            fg = np.asarray(Image.open(io.BytesIO(gm_b)).convert("L")) > 127 if gm_b else None
            if fg is not None and (fg.shape != garment.shape[:2] or fg.mean() < 0.02):
                fg = None
            try:
                s = pe.group_de(pp.garment_palette(Image.fromarray(garment), fg), result, m)
            except Exception as e:
                print(f"fp #{r['n']} group_de failed: {e!r}", flush=True)
                s = None
            r.update({k: (s[k] if s else None) for k in ("group_de", "group_ab", "groups")})
            r["dino_sim"] = None
            if dino is not None and m.any():
                try:
                    g = region(garment, fg) if fg is not None else garment
                    r["dino_sim"] = float((embed(g) * embed(region(result, m))).sum())
                except Exception as e:
                    print(f"fp #{r['n']} dino_sim failed: {e!r}", flush=True)
            record(r)
        elif r["kind"] == "viton":
            pending.append((r, person_b, res["image"]))
            if len(pending) >= 25:
                flush_paired()
        else:
            record(r)
        if made % 10 == 0:
            print(f"{tag}: {i + 1}/{len(rows)}  {gen_s / made:.1f}s per try-on", flush=True)
        if made % 25 == 0:
            out.commit()

    flush_paired()
    for scored, call in calls:
        for r, s in zip(scored, call.get()):
            record({**r, **s})

    ordered = [done[(r["kind"], r["n"])] for r in rows if (r["kind"], r["n"]) in done]
    summary = {
        "tag": tag, "lora": lora, "split": split, "kinds": kinds, "seed": seed,
        "colour_mode": colour_mode or "prod", "noise": noise,
        "gpu": torch.cuda.get_device_name(0), "load_seconds": round(load_s, 1),
        "generate_seconds": round(gen_s, 1), "wall_seconds": round(time.time() - started, 1),
        "generated_this_run": made, "finished": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "rows": ordered,
    }
    with open(f"{root}/metrics.json.tmp", "w") as f:
        json.dump(summary, f)
    os.replace(f"{root}/metrics.json.tmp", f"{root}/metrics.json")
    out.commit()
    print(f"{tag}: done, {len(ordered)} rows, {summary['wall_seconds'] / 60:.1f} min", flush=True)
    return {k: v for k, v in summary.items() if k != "rows"}


@app.function(image=watch_image, volumes={"/weights": weights, OUT: out}, timeout=24 * 3600)
def watch(runs: list[str], split: str = "val", kinds: str = "fp,viton", hours: float = 14.0,
          max_evals: int = 20, poll: int = 180, early_stop: list[str] | None = None) -> list[str]:
    """Start `evaluate` for every step_<N> checkpoint of `runs` that has no
    metrics.json yet, until every run has logged "done" and been scored, or
    `hours` have passed, or `max_evals` evaluations have been started (the
    bound on what this can spend).

    Early stopping (EARLY_STOP_RULE): a run whose 2nd or later checkpoint is
    worse than the baseline on both colour_de and ssim, each with the 95% CI
    of the paired difference excluding zero, gets a verdict file,
    <split>/_early_stop/<run>.json. If the run is in `early_stop` its name
    is also put in the wardrobe-ft-stop Dict, which train_lora.py reads
    every 250 steps: the run saves a last checkpoint and ends (that
    checkpoint is not scored). A run not in `early_stop` (one started
    before train_lora.py read the Dict) only gets the verdict file."""
    import json
    import os
    import time

    from eval import ft_report

    deadline = time.time() + hours * 3600
    calls: dict[str, tuple] = {}  # tag -> (function call, attempts)
    started: list[str] = []
    stopped: dict[str, dict] = {}  # run -> verdict
    flags = modal.Dict.from_name("wardrobe-ft-stop", create_if_missing=True)

    def rows_at(tag: str) -> dict | None:
        path = f"{OUT}/{split}/{tag}/metrics.json"
        if not os.path.exists(path):
            return None
        return {(r["kind"], str(r["n"])): r for r in json.load(open(path))["rows"]}

    def judge(run: str, steps: list[int]) -> None:
        """Apply the early-stopping rule to the run's 2nd and later scored checkpoints."""
        base = rows_at("base")
        if base is None or run in stopped:
            return
        for step in steps[1:]:
            arm = rows_at(tag_of(f"{run}/step_{step}"))
            if arm is None:
                continue
            de, ssim = ft_report.compare(base, arm, "colour_de"), ft_report.compare(base, arm, "ssim")
            if de and ssim and de["ci"][0] > 0 and ssim["ci"][1] < 0:
                reason = (f"step {step} worse than no LoRA on val: colour dE {de['diff']:+.1f} "
                          f"[{de['ci'][0]:+.1f}, {de['ci'][1]:+.1f}], SSIM {ssim['diff']:+.3f} "
                          f"[{ssim['ci'][0]:+.3f}, {ssim['ci'][1]:+.3f}]")
                acted = run in (early_stop or [])
                stopped[run] = {"run": run, "step": step, "reason": reason, "stop_requested": acted,
                                "colour_de": de, "ssim": ssim,
                                "time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
                os.makedirs(f"{OUT}/{split}/_early_stop", exist_ok=True)
                with open(f"{OUT}/{split}/_early_stop/{run}.json", "w") as f:
                    json.dump(stopped[run], f, indent=1)
                out.commit()
                if acted:
                    flags[run] = reason
                print(f"EARLY STOP {run}: {reason}" + ("" if acted else "  (verdict only: not stopped)"), flush=True)
                return

    def finished(run: str) -> bool:
        path = f"{LORA_DIR}/{run}/log.jsonl"
        if not os.path.exists(path):
            return False
        lines = [ln for ln in open(path).read().splitlines() if ln.strip()]
        return bool(lines) and json.loads(lines[-1]).get("event") == "done"

    while True:
        weights.reload()
        out.reload()
        waiting = False
        for run in runs:
            d = f"{LORA_DIR}/{run}"
            steps = sorted(
                int(name[5:]) for name in (os.listdir(d) if os.path.isdir(d) else [])
                if name.startswith("step_") and os.path.exists(f"{d}/{name}/lora.safetensors")
            )
            judge(run, steps)
            for step in steps:
                lora = f"{run}/step_{step}"
                tag = tag_of(lora)
                if os.path.exists(f"{OUT}/{split}/{tag}/metrics.json"):
                    continue
                if stopped.get(run, {}).get("stop_requested") and step > stopped[run]["step"] and tag not in calls:
                    continue  # the run is being stopped: its later checkpoints are not scored
                waiting = True
                call, attempts = calls.get(tag, (None, 0))
                if call is not None:
                    try:
                        call.get(timeout=0)
                    except TimeoutError:
                        continue  # still running
                    except Exception as e:
                        print(f"{tag}: evaluation failed ({e!r})", flush=True)
                    else:
                        continue  # returned; metrics.json shows up on the next reload
                if attempts >= 2 or len(started) >= max_evals:
                    continue
                calls[tag] = (evaluate.spawn(lora=lora, split=split, kinds=kinds), attempts + 1)
                started.append(tag)
                print(f"started {tag} ({len(started)}/{max_evals})", flush=True)
            if not finished(run):
                waiting = True
        if not waiting:
            print("every run is finished and scored", flush=True)
            break
        if time.time() > deadline:
            print(f"--hours {hours} reached", flush=True)
            break
        time.sleep(poll)
    # Let evaluations still running finish before the app goes away.
    for tag, (call, _) in calls.items():
        try:
            call.get()
        except Exception as e:
            print(f"{tag}: {e!r}", flush=True)
    return started


@app.local_entrypoint()
def run(lora: str = "", split: str = "val", kinds: str = "fp,viton", seed: int = 1, colour_mode: str = "off",
        limit: int = 0, tag: str = "", spawn: bool = False):
    """One arm. --colour-mode prod = the production default. --spawn with
    `modal run --detach`: start it and return."""
    args = dict(lora=lora, split=split, kinds=kinds, seed=seed,
                colour_mode="" if colour_mode == "prod" else colour_mode, limit=limit, tag=tag)
    if spawn:
        print(f"started {tag or tag_of(lora, seed, args['colour_mode'])}: {evaluate.spawn(**args).object_id}")
    else:
        print(evaluate.remote(**args))


@app.local_entrypoint()
def noise(lora: str = "", split: str = "val", kinds: str = "fp,viton"):
    """Seed noise: the split's noise subset with each of NOISE_SEEDS (seed 1 a
    second time, which also shows how repeatable one seed is)."""
    for seed in NOISE_SEEDS:
        call = evaluate.spawn(lora=lora, split=split, kinds=kinds, seed=seed, noise=True)
        print(f"started {tag_of(lora, seed, 'off', True)}: {call.object_id}")


@app.local_entrypoint()
def start_watch(runs: str, split: str = "val", kinds: str = "fp,viton", hours: float = 14.0, max_evals: int = 20,
                early_stop: str = ""):
    """--early-stop: the runs (comma-separated) to end when the early-stopping
    rule fires; the others only get the verdict file."""
    call = watch.spawn(runs.split(","), split=split, kinds=kinds, hours=hours, max_evals=max_evals,
                       early_stop=[r for r in early_stop.split(",") if r])
    print(f"watching {runs} (early stop: {early_stop or 'verdict only'}): {call.object_id}")


@app.function(image=gpu_image, volumes={"/data": data, OUT: out}, cpu=4, memory=8192, timeout=1800)
def dino_check(split: str = "val", tag: str = "base") -> dict:
    """How well dino_sim tells the right garment from a wrong one: every fp
    result of an arm against every fp garment of the split. Returns the share
    of results whose own garment is the most similar (top-1), the mean rank of
    the own garment, and the AUC of own-vs-other similarities."""
    import csv
    import os

    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel

    dino = AutoModel.from_pretrained("facebook/dinov2-small").eval()

    def embed(rgb):
        x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        with torch.no_grad():
            feats = dino(pixel_values=torch.from_numpy(x).permute(2, 0, 1)[None]).last_hidden_state
        return torch.nn.functional.normalize(feats[0, 0].float(), dim=0).numpy()

    def region(rgb, m):
        ys, xs = np.nonzero(m)
        crop = np.where(m[..., None], rgb, 255)[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return np.ascontiguousarray(crop.astype(np.uint8))

    rgb_of = lambda p: np.asarray(Image.open(p).convert("RGB"))  # noqa: E731
    rows = [r for r in csv.DictReader(open(f"{SPLITS}/{split}.csv")) if r["kind"] == "fp"]
    garments, results = [], []
    for r in rows:
        res = f"{OUT}/{split}/{tag}/fp/{r['n']}.jpg"
        if not os.path.exists(res):
            continue
        g = rgb_of(f"{VITON}/cloth/{r['cloth']}")
        fg = np.asarray(Image.open(f"{VITON}/cloth-mask/{r['cloth']}").convert("L")) > 127
        garments.append(embed(region(g, fg) if fg.shape == g.shape[:2] and fg.mean() >= 0.02 else g))
        result = rgb_of(res)
        m = np.asarray(Image.open(res[:-4] + "_mask.png").convert("L").resize(result.shape[1::-1])) > 127
        results.append(embed(region(result, m)))
    sim = np.array(results) @ np.array(garments).T  # result i vs garment j
    own = np.diag(sim)
    other = sim[~np.eye(len(sim), dtype=bool)]
    ranks = (sim > own[:, None]).sum(1) + 1
    return {"pairs": len(own), "top1": float((ranks == 1).mean()), "mean_rank": float(ranks.mean()),
            "auc": float((own[:, None] > other[None, :]).mean()),
            "own_mean": float(own.mean()), "other_mean": float(other.mean())}


@app.local_entrypoint()
def check_dino(split: str = "val", tag: str = "base"):
    print(dino_check.remote(split, tag))
