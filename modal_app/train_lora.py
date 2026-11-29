"""
LoRA fine-tunes of Leffa's VITON-HD model. Two data augmentations, each an
experiment of its own; run one at a time so a result can be pinned on it.

    # colour fidelity (the current run)
    modal run --detach -m modal_app.train_lora::main --name colour-aug --spawn \
        --steps 15000 --rank 64 --colour-aug 0.6 --save-every 3750 --max-hours 8
    # what the training samples look like
    modal run -m modal_app.train_lora::show_samples --colour-aug 1 --extend-prob 0
    # try a checkpoint
    python -m eval.lora_eval --lora colour-aug/step_3750 --n 30

Trains LoRA adapters on the self-attention of the generative UNet only; that
attention is where person tokens look at garment tokens. Everything else is
frozen. Standard noise-prediction loss, garment dropped 10% of the time to
keep classifier-free guidance working.

--colour-aug P: paired colour augmentation (colour_aug.py)
    Leffa drifts on colour (a dark teal tee came out forest green; 17% of
    100 Fashionpedia pairs are more than 20 delta E off): it leans on its
    prior instead of copying the garment photo. For a share P of samples the
    same random recolouring is applied to the garment photo and to the top
    in the target photo, so the only way to get the colour right is to read
    it off the garment. No mask change, so at inference the mask must NOT be
    grown: Leffa.run(..., extend=0) - eval/lora_eval.py does this.

--colour-style full|realistic: which recolouring (colour_aug.py). "full" is
    any hue, what colour-aug trained on; "realistic" stays near the garment's
    own colour (hue +-40 degrees, mild saturation and brightness).
--warmup N: learning rate rises linearly over the first N steps, then stays.
--ema DECAY: keep an exponential moving average of the adapter weights and
    save THAT as lora.safetensors (so Leffa(lora=...) loads the EMA); the raw
    weights are saved next to it as step_<N>/lora_raw.safetensors. The
    validation numbers in the log are the EMA's, with the raw weights' as
    val_*_raw. The average starts with a short window (decay (1+n)/(10+n)
    until that reaches DECAY).
--gpu TYPE: the GPU for this launch (default L40S), e.g. --gpu H100. The same
    --name on another GPU resumes from resume.pt.
Early stop: a run whose name is put in the Modal Dict wardrobe-ft-stop
    (eval/ft_eval.py's watcher does this) saves a checkpoint and ends at its
    next multiple of 250 steps.
All three default to off, which is the colour-aug run's behaviour. Round 1
(docs/finetune.md) varies them:

    modal run --detach -m modal_app.train_lora::main --name colour-gentle --spawn \
        --steps 15000 --lr 3e-5 --rank 16 --warmup 500 --ema 0.999 \
        --colour-aug 0.6 --save-every 2500 --max-hours 8
    modal run --detach -m modal_app.train_lora::main --name colour-real --spawn \
        --steps 15000 --lr 3e-5 --rank 16 --warmup 500 --ema 0.999 \
        --colour-aug 0.4 --colour-style realistic --save-every 2500 --max-hours 8

--extend-prob P: mask extension (the first experiment, off by default)
    Leffa learned that the mask is the garment's footprint, so it fills the
    whole mask with fabric - a crop top going onto someone in a long blouse
    comes out long. For a share P of samples the mask is grown a random
    distance down the body (masks.extend_down); the target is still the real
    photo, so under the extra mask the model has to paint what is truly
    there. At inference the same extension is applied (Leffa.run with a lora
    set grows the mask by default).
    Status: the one run (mask-aug: 3000 steps, batch 4, rank 64, ~50 min on an
    L40S, --extend-prob 0.75) is NOT an improvement. It paints something in the
    extra mask but invents its texture, and does not yet shorten or tuck
    anything; paired SSIM/LPIPS are worse than stock Leffa. It saw about one
    epoch.

Output, in the tryon-weights Volume under leffa/lora/<name>/:
    step_<N>/lora.safetensors   every --save-every steps; Leffa(lora="<name>/step_<N>")
    lora.safetensors            the latest of those;      Leffa(lora="<name>")
    log.jsonl                   training loss every 25 steps, validation loss at each save
    step_<N>/lora_raw.safetensors   with --ema: the weights before averaging
    resume.pt                   adapter (+ EMA) + optimizer state, rewritten every 250 steps
Everything is committed to the Volume as it is written. Modal can preempt a
GPU container and restart it with the same arguments; the restart picks up
from resume.pt, so use a new --name for a new run. --max-hours stops the run
(with a final checkpoint) when that much training time has been spent, across
restarts - the bill is bounded whatever the throughput.

Validation: 32 fixed people from the test split with fixed noise, the
noise-prediction error inside the mask, with the pair recoloured ("val_colour")
and as shot ("val_plain"). val_colour is the number this run is meant to move.

Speed: 1.9 s/step at batch 4 on an L40S (GPU-bound), so 8 hours is about
15,000 steps, 5 epochs, ~$20.

Data: VITON-HD train split from the wardrobe-data Volume (download_data.py),
using the parse maps, cloth masks, OpenPose keypoints and DensePose images it
ships with.
"""

import modal

from modal_app.leffa_app import LEFFA_DIR, LORA_DIR, H, W, image, weights
from modal_app.lora import add_lora, lora_state

app = modal.App("wardrobe-leffa-lora")

data = modal.Volume.from_name("wardrobe-data")
# Early stopping: {run name: reason}. Whoever judges the checkpoints (the
# watcher in eval/ft_eval.py) puts the run's name here; the run looks every
# 250 steps and, if named, saves a last checkpoint and ends.
stop_flags = modal.Dict.from_name("wardrobe-ft-stop", create_if_missing=True)

VITON = "/data/viton-hd/zalando-hd-resized"

# VITON-HD's image-parse-v3 uses LIP labels; Leffa's mask code expects its own
# (leffa_utils.utils.label_map). Index = LIP label, value = Leffa label.
# LIP 10 ("jumpsuits") is what VITON-HD uses for the neck / bare torso.
LIP_TO_LEFFA = [0, 1, 2, 0, 3, 4, 7, 4, 0, 6, 18, 17, 5, 11, 14, 15, 12, 13, 9, 10]

# OpenPose BODY_25 (the dataset's json) -> COCO-18 (what Leffa's OpenPose gives).
# Only shoulders, elbows, wrists and hips are used; the rest stay [0, 0].
BODY25_TO_COCO18 = {2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 9: 8, 12: 11}


def make_dataset(
    extend_prob: float,
    max_margin: float,
    seed: int,
    colour_prob: float = 0.0,
    split: str = "train",
    fixed: bool = False,
    colour_style: str = "full",
):
    """extend_prob / colour_prob: share of samples that get each augmentation.
    colour_style: colour_aug's "full" or "realistic".
    fixed: the same augmentation for a sample every time it is read (validation,
    previews); otherwise a fresh draw on every read."""
    import json
    import random

    import numpy as np
    import torch
    from leffa_utils.utils import get_agnostic_mask_hd
    from PIL import Image

    from modal_app import colour_aug, masks

    lut = np.array(LIP_TO_LEFFA, np.uint8)
    root = f"{VITON}/{split}"

    class VitonHD(torch.utils.data.Dataset):
        def __init__(self):
            pairs = open(f"{VITON}/{split}_pairs.txt").read().split("\n")
            self.names = [line.split()[0][:-4] for line in pairs if line.strip()]

        def __len__(self):
            return len(self.names)

        def keypoints(self, name):
            people = json.load(open(f"{root}/openpose_json/{name}_keypoints.json"))["people"]
            out = [[0.0, 0.0] for _ in range(18)]
            if people:
                kp = np.array(people[0]["pose_keypoints_2d"]).reshape(-1, 3)
                for src, dst in BODY25_TO_COCO18.items():
                    if kp[src][2] > 0.05:
                        # json is at 768x1024, the mask code works at 384x512
                        out[dst] = [kp[src][0] / 2, kp[src][1] / 2]
            return out

        def __getitem__(self, i):
            name = self.names[i]
            if fixed:
                rng = random.Random(seed * 1_000_003 + i)
            else:
                # From the worker's own torch generator, which moves on with
                # every read: a sample gets a new colour each epoch.
                rng = random.Random(int(torch.randint(0, 2**62, ()).item()))

            lip = Image.open(f"{root}/image-parse-v3/{name}.png")
            parse = Image.fromarray(lut[np.minimum(np.array(lip), len(lut) - 1)]).resize(
                (W // 2, H // 2), Image.NEAREST
            )
            kp = self.keypoints(name)
            m = np.array(get_agnostic_mask_hd(parse, {"pose_keypoints_2d": kp}, "upper_body")) > 127
            p = np.array(parse)
            m = masks.keep_lower_garment(m, p)
            if rng.random() < extend_prob:
                m = masks.extend_down(m, p, kp, margin=rng.uniform(0.0, max_margin))
            m = Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)

            def load(folder):
                img = Image.open(f"{root}/{folder}/{name}.jpg").convert("RGB")
                return np.array(img.resize((W, H), Image.BICUBIC))

            person, cloth, coloured = load("image"), load("cloth"), False
            if rng.random() < colour_prob:
                cloth_mask = Image.open(f"{root}/cloth-mask/{name}.jpg").convert("L").resize((W, H), Image.BILINEAR)
                person, cloth, params = colour_aug.recolour_pair(
                    person, np.array(lip.resize((W, H), Image.NEAREST)), cloth, np.array(cloth_mask), rng,
                    style=colour_style,
                )
                coloured = params is not None

            tensor = lambda a: torch.from_numpy(a).permute(2, 0, 1).float() / 127.5 - 1.0  # noqa: E731
            return {
                "src": tensor(person),
                "ref": tensor(cloth),
                "densepose": tensor(load("image-densepose")),
                "mask": torch.from_numpy(np.array(m)).float()[None] / 255.0,
                "coloured": torch.tensor(float(coloured)),
            }

    return VitonHD()


@app.function(
    # One GPU type, so steps/hour and the bill are what the smoke test measured.
    gpu="L40S",
    image=image,
    volumes={"/weights": weights, "/data": data},
    cpu=8,  # enough: the GPU never waits for data ("data" in the log line)
    memory=24576,
    timeout=12 * 3600,  # Modal's ceiling is 24 h; --max-hours is the real limit
    # A crash (not a preemption, those restart by themselves) resumes from resume.pt.
    retries=modal.Retries(max_retries=2, initial_delay=30.0, backoff_coefficient=1.0),
)
def train(
    name: str,
    steps: int = 2000,
    batch: int = 4,
    lr: float = 1e-4,
    rank: int = 32,
    extend_prob: float = 0.0,
    max_margin: float = 0.30,
    colour_aug: float = 0.0,
    save_every: int = 500,
    max_hours: float = 0.0,
    seed: int = 0,
    warmup: int = 0,
    ema: float = 0.0,
    colour_style: str = "full",
):
    import contextlib
    import json
    import os
    import sys
    import time

    import cv2
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/leffa")
    from leffa.model import LeffaModel
    from safetensors.torch import save_file

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    # One OpenCV thread per process, or the data workers' thread pools get in
    # each other's way. Set here, before OpenCV is first used and before the
    # workers fork - setting it inside an already forked worker hangs.
    cv2.setNumThreads(1)

    model = LeffaModel(
        pretrained_model_name_or_path=f"{LEFFA_DIR}/stable-diffusion-inpainting",
        pretrained_model=f"{LEFFA_DIR}/virtual_tryon.pth",
        dtype="float32",
    ).cuda()
    model.requires_grad_(False)
    model.eval()
    unet, encoder, vae, scheduler = model.unet, model.unet_encoder, model.vae, model.noise_scheduler

    add_lora(unet, rank)
    named = [(n, p) for n, p in unet.named_parameters() if "lora_" in n]
    params = [p for _, p in named]
    for p in params:
        p.requires_grad_(True)
    print(f"training {sum(p.numel() for p in params) / 1e6:.1f}M LoRA parameters, rank {rank}")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

    out_dir = f"{LORA_DIR}/{name}"
    os.makedirs(out_dir, exist_ok=True)
    config = dict(
        steps=steps, batch=batch, lr=lr, rank=rank, extend_prob=extend_prob, max_margin=max_margin,
        colour_aug=colour_aug, save_every=save_every, max_hours=max_hours, seed=seed,
        warmup=warmup, ema=ema, colour_style=colour_style,
    )
    # EMA of the adapter weights (--ema DECAY): what gets saved and validated
    # when it is on. The optimizer keeps working on the raw weights.
    shadow = {n: p.detach().clone() for n, p in named} if ema else None

    @contextlib.contextmanager
    def averaged():
        """The EMA weights in the model for the duration (no-op without --ema)."""
        if shadow is None:
            yield
            return
        raw = {n: p.detach().clone() for n, p in named}
        for n, p in named:
            p.data.copy_(shadow[n])
        try:
            yield
        finally:
            for n, p in named:
                p.data.copy_(raw[n])

    def log(**row):
        with open(f"{out_dir}/log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    # Pick up where a preempted or crashed container left off.
    step, spent = 0, 0.0  # spent: training seconds so far, across restarts
    if os.path.exists(f"{out_dir}/resume.pt"):
        state = torch.load(f"{out_dir}/resume.pt", map_location="cuda")
        if state["rank"] != rank:
            raise SystemExit(f"{out_dir} holds a rank {state['rank']} run; use another --name")
        for n, p in named:
            p.data.copy_(state["lora"][n])
        opt.load_state_dict(state["opt"])
        if shadow is not None:
            for n in shadow:
                shadow[n].copy_(state["ema"][n])
        step, spent = state["step"], state["spent"]
        torch.manual_seed(seed + step)  # not the same noise and shuffling again
        print(f"resumed {name} at step {step}, {spent / 3600:.2f} h spent", flush=True)
        del state
    log(event="start", step=step, gpu=torch.cuda.get_device_name(0), **config)

    def save_resume():
        tmp = f"{out_dir}/resume.pt.tmp"
        torch.save(
            {"lora": {n: p.detach() for n, p in named}, "opt": opt.state_dict(),
             "step": step, "spent": spent + time.time() - t0, "rank": rank,
             **({"ema": shadow} if shadow is not None else {})},
            tmp,
        )
        os.replace(tmp, f"{out_dir}/resume.pt")

    def save():
        os.makedirs(f"{out_dir}/step_{step}", exist_ok=True)
        if shadow is not None:
            # lora.safetensors is the EMA (what Leffa(lora=...) loads); the raw
            # weights go next to it for comparison.
            path = f"{out_dir}/step_{step}/lora_raw.safetensors"
            save_file(lora_state(unet), path + ".tmp")
            os.replace(path + ".tmp", path)
        with averaged():
            state = lora_state(unet)
        for path in (f"{out_dir}/step_{step}/lora.safetensors", f"{out_dir}/lora.safetensors"):
            save_file(state, path + ".tmp")
            os.replace(path + ".tmp", path)
        save_resume()
        weights.commit()
        print(f"saved {out_dir}/step_{step}/lora.safetensors", flush=True)

    def encode(x):
        return vae.encode(x).latent_dist.sample() * vae.config.scaling_factor

    def predict(b, noise, t, drop):
        """Noise prediction for a batch, with the noise it is scored against and
        the mask at latent size.

        Same inputs as LeffaPipeline: the person with the mask blanked, the mask
        and DensePose at latent size, the garment for the encoder. drop: which
        samples go without the garment."""
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            latent = encode(b["src"]).float()
            masked = encode(b["src"] * (b["mask"] < 0.5)).float()
            ref = encode(b["ref"]).float()
            mask = F.interpolate(b["mask"], size=latent.shape[-2:], mode="nearest")
            densepose = F.interpolate(b["densepose"], size=latent.shape[-2:], mode="nearest")
            ref = ref * (~drop)[:, None, None, None]
            if noise is None:
                noise = torch.randn_like(latent)
            noisy = scheduler.add_noise(latent, noise, t)
            _, features = encoder(ref, t, encoder_hidden_states=None, return_dict=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = unet(
                torch.cat([noisy, mask, masked, densepose], dim=1),
                t,
                encoder_hidden_states=None,
                cross_attention_kwargs=None,
                added_cond_kwargs=None,
                reference_features=list(features),
                return_dict=False,
            )[0]
        return pred.float(), noise, mask

    # Validation: the same people, colours, noise and timesteps every time.
    n_val, t_max = 32, scheduler.config.num_train_timesteps
    val_sets = {}
    for key, prob in (("val_colour", 1.0), ("val_plain", 0.0)):
        ds = make_dataset(0.0, 0.0, seed=1234, colour_prob=prob, split="test", fixed=True)
        picks = range(0, len(ds), len(ds) // n_val)[:n_val]
        val_sets[key] = [
            torch.utils.data.default_collate([ds[i] for i in picks[j : j + 4]]) for j in range(0, n_val, 4)
        ]
    g = torch.Generator().manual_seed(1234)
    val_noise = [torch.randn(4, 4, H // 8, W // 8, generator=g) for _ in range(n_val // 4)]
    # Timesteps spread evenly over the schedule.
    val_t = (torch.arange(n_val) * (t_max // n_val) + t_max // (2 * n_val)).long()

    @torch.no_grad()
    def validate() -> dict:
        out = {}
        for key, batches in val_sets.items():
            total, weight = 0.0, 0.0
            for j, (b, noise) in enumerate(zip(batches, val_noise)):
                b = {k: v.cuda() for k, v in b.items()}
                t = val_t[4 * j : 4 * j + 4].cuda()
                pred, noise, mask = predict(b, noise.cuda(), t, torch.zeros(4, dtype=torch.bool, device="cuda"))
                total += (((pred - noise) ** 2).mean(1, keepdim=True) * mask).sum().item()
                weight += mask.sum().item()
            out[key] = total / weight
        return out

    loader = torch.utils.data.DataLoader(
        make_dataset(extend_prob, max_margin, seed, colour_prob=colour_aug, colour_style=colour_style),
        batch_size=batch,
        shuffle=True,
        num_workers=8,
        drop_last=True,
        persistent_workers=True,
        timeout=600,  # a stuck worker fails the run (and the retry resumes) instead of idling the GPU
    )

    def validate_all() -> dict:
        """Validation of the weights a checkpoint holds: the EMA when --ema is
        on (the raw weights then as *_raw), else the weights themselves."""
        if shadow is None:
            return validate()
        with averaged():
            v = validate()
        return {**v, **{f"{k}_raw": x for k, x in validate().items()}}

    if step == 0:
        v = validate_all()
        log(step=0, **v)
        print("step 0  " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
    t0, first, running, coloured, stop = time.time(), step, 0.0, 0.0, ""
    waited, mark = 0.0, time.time()  # time spent waiting for the data workers
    while step < steps and not stop:
        for b in loader:
            waited += time.time() - mark
            b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
            n = b["src"].shape[0]
            t = torch.randint(0, t_max, (n,), device="cuda")
            # Drop the garment sometimes: the "unconditional" half of guidance.
            drop = torch.rand(n, device="cuda") < 0.1
            pred, noise, _ = predict(b, None, t, drop)
            loss = F.mse_loss(pred, noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if warmup:
                # Linear from lr/warmup to lr, then constant. From the step
                # count, so a resumed run is on the same schedule.
                for group in opt.param_groups:
                    group["lr"] = lr * min(1.0, (step + 1) / warmup)
            opt.step()
            opt.zero_grad(set_to_none=True)

            step += 1
            if shadow is not None:
                # Short averaging window at first, so the EMA is not stuck at
                # the (empty) initial adapter for the first thousand steps.
                decay = min(ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for n, p in named:
                        shadow[n].lerp_(p.detach(), 1.0 - decay)
            running += loss.item()
            coloured += b["coloured"].mean().item()
            elapsed = time.time() - t0
            if step % 25 == 0:
                rate = elapsed / (step - first)
                print(
                    f"step {step}/{steps}  loss {running / 25:.4f}  {rate:.2f}s/step  "
                    f"(data {waited / 25:.2f}s)  eta {rate * (steps - step) / 60:.0f} min  "
                    f"coloured {coloured / 25:.0%}  "
                    f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
                    flush=True,
                )
                log(step=step, loss=running / 25, s_per_step=rate, data_wait=waited / 25,
                    hours=(spent + elapsed) / 3600)
                running, coloured, waited = 0.0, 0.0, 0.0
            if max_hours and spent + elapsed > max_hours * 3600:
                stop = f"--max-hours {max_hours} reached"
            if step % 250 == 0 and not stop:
                try:
                    asked = stop_flags.get(name)
                except Exception as e:  # never lose a run to the flag store
                    print(f"stop flag not read: {e!r}", flush=True)
                    asked = None
                if asked:
                    stop = f"early stop: {asked}"
            if step % save_every == 0 or step == steps or stop:
                v = validate_all()
                log(step=step, **v)
                print(f"step {step}  " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
                save()
            elif step % 250 == 0:
                save_resume()
                weights.commit()
            if step >= steps or stop:
                break
            mark = time.time()
    log(event="done", step=step, hours=(spent + time.time() - t0) / 3600, stopped=stop)
    weights.commit()
    print(f"finished at step {step}" + (f" ({stop})" if stop else ""), flush=True)


@app.local_entrypoint()
def main(
    name: str = "colour-aug",
    steps: int = 2000,
    batch: int = 4,
    lr: float = 1e-4,
    rank: int = 32,
    colour_aug: float = 0.0,
    extend_prob: float = 0.0,
    save_every: int = 500,
    max_hours: float = 0.0,
    warmup: int = 0,
    ema: float = 0.0,
    colour_style: str = "full",
    gpu: str = "L40S",
    spawn: bool = False,
):
    """--spawn (with `modal run --detach`): start the run and return at once.
    Without it this process waits for the run, and a run someone is waiting for
    is cancelled when that process is killed - detached or not."""
    args = dict(steps=steps, batch=batch, lr=lr, rank=rank, colour_aug=colour_aug,
                extend_prob=extend_prob, save_every=save_every, max_hours=max_hours,
                warmup=warmup, ema=ema, colour_style=colour_style)
    # --gpu: the GPU type for this launch (L40S unless said). A run moved to
    # another GPU resumes from resume.pt like any restart.
    fn = train if gpu == "L40S" else train.with_options(gpu=gpu)
    try:
        stop_flags.pop(name)  # a stop request left over from an earlier launch
    except KeyError:
        pass
    if spawn:
        call = fn.spawn(name, **args)
        print(f"started {name} on {gpu}: function call {call.object_id}. Watch with `modal app logs <app id>`")
    else:
        fn.remote(name, **args)


@app.function(image=image, volumes={"/data": data}, cpu=4, timeout=900)
def preview(n: int = 12, extend_prob: float = 0.0, max_margin: float = 0.30, colour_aug: float = 1.0,
            colour_style: str = "full") -> bytes:
    """A contact sheet of training samples to check by eye that they are what
    the model should see. Per sample: the garment photo, the target photo, and
    the target with the mask tinted - each as it goes into training - then the
    target as shot, for comparison."""
    import io
    import sys

    import numpy as np
    from PIL import Image

    sys.path.insert(0, "/leffa")
    ds = make_dataset(extend_prob, max_margin, seed=0, colour_prob=colour_aug, fixed=True, colour_style=colour_style)
    plain = make_dataset(0.0, 0.0, seed=0, fixed=True)
    cells = []
    for i in range(0, len(ds), len(ds) // n)[:n]:
        s = ds[i]
        img = lambda t: ((t.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)  # noqa: E731
        person, m = img(s["src"]).astype(float), s["mask"][0].numpy()[..., None]
        tinted = person * (1 - 0.6 * m) + np.array([255, 80, 0]) * 0.6 * m
        row = np.hstack([img(s["ref"]), img(s["src"]), tinted.astype(np.uint8), img(plain[i]["src"])])
        cells.append(np.array(Image.fromarray(row).resize((4 * 288, 384), Image.LANCZOS)))
    grid = np.vstack([np.hstack(cells[i : i + 2]) for i in range(0, len(cells), 2)])
    buf = io.BytesIO()
    Image.fromarray(grid).save(buf, "JPEG", quality=90)
    return buf.getvalue()


@app.local_entrypoint()
def show_samples(out: str = "train_samples.jpg", n: int = 12, colour_aug: float = 1.0, extend_prob: float = 0.0,
                 colour_style: str = "full"):
    open(out, "wb").write(preview.remote(n, extend_prob=extend_prob, colour_aug=colour_aug, colour_style=colour_style))
    print(f"saved {out}")
