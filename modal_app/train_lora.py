"""
LoRA fine-tune of Leffa's VITON-HD model with mask augmentation.

    modal run --detach -m modal_app.train_lora::main --name mask-aug --steps 3000 --rank 64
    modal run modal_app/leffa_app.py --person person.jpg --cloth top.jpg --lora mask-aug

Why: Leffa learned that the mask is the garment's footprint, because in its
training data the mask always ended where the top the person was wearing
ended. So it fills the whole mask with fabric - a crop top going onto someone
in a long blouse comes out long, a bodysuit comes out untucked.

The fix is in the data, not the loss. For most training samples the mask is
grown a random distance down the body (masks.extend_down), past the hem of
the top the person is really wearing. The target is still the real photo, so
under the extra mask the model has to paint what is truly there - midriff,
waistband, the top of a skirt - and the only way to know how far the garment
reaches is to read it off the garment image.

At inference the same extension is applied (see Leffa.run with a lora set),
so the model sees the masks it was tuned on.

Trains LoRA adapters on the self-attention of the generative UNet only; that
attention is where person tokens look at garment tokens. Everything else is
frozen. Standard noise-prediction loss, garment dropped 10% of the time to
keep classifier-free guidance working.

Status: the first run (mask-aug: 3000 steps, batch 4, rank 64, ~50 min on an
L40S) is NOT an improvement. On the eval failures it paints something in the
extra mask - a waistband under a bodysuit, a strip under a crop top - but
invents its texture instead of continuing the pants below, and does not yet
shorten or tuck anything; paired SSIM/LPIPS on those pairs are worse than
stock Leffa. It has seen about one epoch; a run long enough to tell whether
the idea works is more like 20-30k steps. Check masks with:

    modal run -m modal_app.train_lora::show_samples

Data: VITON-HD train split from the wardrobe-data Volume (download_data.py),
using the parse maps, OpenPose keypoints and DensePose images it ships with.
Adapters go to the tryon-weights Volume under leffa/lora/<name>/.
"""

import modal

from modal_app.leffa_app import LEFFA_DIR, LORA_DIR, H, W, image, weights
from modal_app.lora import add_lora, lora_state

app = modal.App("wardrobe-leffa-lora")

data = modal.Volume.from_name("wardrobe-data")

TRAIN = "/data/viton-hd/zalando-hd-resized/train"

# VITON-HD's image-parse-v3 uses LIP labels; Leffa's mask code expects its own
# (leffa_utils.utils.label_map). Index = LIP label, value = Leffa label.
# LIP 10 ("jumpsuits") is what VITON-HD uses for the neck / bare torso.
LIP_TO_LEFFA = [0, 1, 2, 0, 3, 4, 7, 4, 0, 6, 18, 17, 5, 11, 14, 15, 12, 13, 9, 10]

# OpenPose BODY_25 (the dataset's json) -> COCO-18 (what Leffa's OpenPose gives).
# Only shoulders, elbows, wrists and hips are used; the rest stay [0, 0].
BODY25_TO_COCO18 = {2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 9: 8, 12: 11}

def make_dataset(extend_prob: float, max_margin: float, seed: int):
    import json
    import random

    import numpy as np
    import torch
    from leffa_utils.utils import get_agnostic_mask_hd
    from PIL import Image

    from modal_app import masks

    lut = np.array(LIP_TO_LEFFA, np.uint8)

    class VitonHD(torch.utils.data.Dataset):
        def __init__(self):
            pairs = open(f"{TRAIN}/../train_pairs.txt").read().split("\n")
            self.names = [line.split()[0][:-4] for line in pairs if line.strip()]

        def __len__(self):
            return len(self.names)

        def keypoints(self, name):
            people = json.load(open(f"{TRAIN}/openpose_json/{name}_keypoints.json"))["people"]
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
            rng = random.Random(seed * 1_000_003 + i + torch.initial_seed())

            parse = np.array(Image.open(f"{TRAIN}/image-parse-v3/{name}.png"))
            parse = Image.fromarray(lut[np.minimum(parse, len(lut) - 1)]).resize((W // 2, H // 2), Image.NEAREST)
            kp = self.keypoints(name)
            m = np.array(get_agnostic_mask_hd(parse, {"pose_keypoints_2d": kp}, "upper_body")) > 127
            p = np.array(parse)
            m = masks.keep_lower_garment(m, p)
            if rng.random() < extend_prob:
                m = masks.extend_down(m, p, kp, margin=rng.uniform(0.0, max_margin))
            m = Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)

            def rgb(folder):
                img = Image.open(f"{TRAIN}/{folder}/{name}.jpg").convert("RGB").resize((W, H), Image.BICUBIC)
                return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 127.5 - 1.0

            return {
                "src": rgb("image"),
                "ref": rgb("cloth"),
                "densepose": rgb("image-densepose"),
                "mask": torch.from_numpy(np.array(m)).float()[None] / 255.0,
            }

    return VitonHD()


@app.function(
    gpu=["L40S", "A100-80GB", "H100"],  # first one with capacity
    image=image,
    volumes={"/weights": weights, "/data": data},
    cpu=8,
    memory=32768,
    timeout=6 * 3600,
)
def train(
    name: str,
    steps: int = 2000,
    batch: int = 4,
    lr: float = 1e-4,
    rank: int = 32,
    extend_prob: float = 0.75,
    max_margin: float = 0.30,
    save_every: int = 500,
    seed: int = 0,
):
    import os
    import sys
    import time

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/leffa")
    from leffa.model import LeffaModel
    from safetensors.torch import save_file

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = LeffaModel(
        pretrained_model_name_or_path=f"{LEFFA_DIR}/stable-diffusion-inpainting",
        pretrained_model=f"{LEFFA_DIR}/virtual_tryon.pth",
        dtype="float32",
    ).cuda()
    model.requires_grad_(False)
    model.eval()
    unet, encoder, vae, scheduler = model.unet, model.unet_encoder, model.vae, model.noise_scheduler

    add_lora(unet, rank)
    params = [p for n, p in unet.named_parameters() if "lora_" in n]
    for p in params:
        p.requires_grad_(True)
    print(f"training {sum(p.numel() for p in params) / 1e6:.1f}M LoRA parameters, rank {rank}")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

    loader = torch.utils.data.DataLoader(
        make_dataset(extend_prob, max_margin, seed),
        batch_size=batch,
        shuffle=True,
        num_workers=8,
        drop_last=True,
        persistent_workers=True,
    )

    out_dir = f"{LORA_DIR}/{name}"
    os.makedirs(out_dir, exist_ok=True)

    def save(step):
        state = lora_state(unet)
        for fname in (f"step_{step}.safetensors", "lora.safetensors"):
            save_file(state, f"{out_dir}/{fname}")
        weights.commit()
        print(f"saved {out_dir}/step_{step}.safetensors", flush=True)

    def encode(x):
        return vae.encode(x).latent_dist.sample() * vae.config.scaling_factor

    step, running, t0 = 0, 0.0, time.time()
    while step < steps:
        for b in loader:
            b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                # Same inputs as LeffaPipeline: the person with the mask blanked,
                # the mask and DensePose at latent size, the garment for the encoder.
                latent = encode(b["src"]).float()
                masked = encode(b["src"] * (b["mask"] < 0.5)).float()
                ref = encode(b["ref"]).float()
                mask = F.interpolate(b["mask"], size=latent.shape[-2:], mode="nearest")
                densepose = F.interpolate(b["densepose"], size=latent.shape[-2:], mode="nearest")

                # Drop the garment sometimes: the "unconditional" half of guidance.
                drop = torch.rand(latent.shape[0], device=latent.device) < 0.1
                ref = ref * (~drop)[:, None, None, None]

                noise = torch.randn_like(latent)
                t = torch.randint(0, scheduler.config.num_train_timesteps, (latent.shape[0],), device=latent.device)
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
            loss = F.mse_loss(pred.float(), noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

            step += 1
            running += loss.item()
            if step % 25 == 0:
                rate = (time.time() - t0) / step
                print(
                    f"step {step}/{steps}  loss {running / 25:.4f}  {rate:.2f}s/step  "
                    f"eta {rate * (steps - step) / 60:.0f} min  "
                    f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
                    flush=True,
                )
                running = 0.0
            if step % save_every == 0 or step == steps:
                save(step)
            if step >= steps:
                break


@app.local_entrypoint()
def main(name: str = "mask-aug", steps: int = 2000, batch: int = 4, lr: float = 1e-4, rank: int = 32):
    train.remote(name, steps=steps, batch=batch, lr=lr, rank=rank)


@app.function(image=image, volumes={"/data": data}, cpu=4, timeout=900)
def preview(n: int = 12, extend_prob: float = 0.75, max_margin: float = 0.30) -> bytes:
    """A contact sheet of training samples (person with the mask tinted, garment,
    DensePose) to check by eye that the masks are what the model should see."""
    import io
    import sys

    import numpy as np
    from PIL import Image

    sys.path.insert(0, "/leffa")
    ds = make_dataset(extend_prob, max_margin, seed=0)
    rows = []
    for i in range(0, len(ds), len(ds) // n)[:n]:
        s = ds[i]
        img = lambda t: ((t.permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)  # noqa: E731
        person, m = img(s["src"]).astype(float), s["mask"][0].numpy()[..., None]
        person = person * (1 - 0.6 * m) + np.array([255, 80, 0]) * 0.6 * m
        row = np.hstack([person.astype(np.uint8), img(s["ref"]), img(s["densepose"])])
        rows.append(np.array(Image.fromarray(row).resize((576, 256))))
    grid = np.vstack([np.hstack(rows[i : i + 3]) for i in range(0, len(rows), 3)])
    buf = io.BytesIO()
    Image.fromarray(grid).save(buf, "JPEG", quality=85)
    return buf.getvalue()


@app.local_entrypoint()
def show_samples(out: str = "train_samples.jpg"):
    open(out, "wb").write(preview.remote())
    print(f"saved {out}")
