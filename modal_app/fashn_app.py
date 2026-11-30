"""
The second GPU service: FASHN VTON v1.5 on Modal, next to Leffa.

    modal run modal_app/fashn_app.py::download     # once: weights into the Volume
    modal run modal_app/fashn_app.py --person person.jpg --cloth top.jpg
    modal run modal_app/fashn_app.py --person person.jpg --cloth jeans.jpg --garment lower_body
    modal deploy modal_app/fashn_app.py            # the `tryon` web endpoint

FASHN VTON v1.5 (https://github.com/fashn-AI/fashn-vton-1.5, Apache-2.0, open
weights) is a ~1B-parameter MMDiT that paints in pixel space, with no VAE and,
as run here, no mask: it is given the whole person photo, the garment photo,
both poses (DWPose) and the category, and returns the whole photo redrawn at
576x864 or smaller (the person photo's own aspect, fitted into 576x864).

The web endpoint `tryon` speaks exactly the contract of Leffa.tryon in
leffa_app.py, so the website calls either with the same code; fields only
Leffa understands (fit, person_crop, densepose_main, ...) are accepted and
ignored. Differences worth knowing:

  image   the person photo's aspect, no white padding; at most 576x864.
  mask    there is no inpainting mask to report, so "area repainted" is built
          afterwards from FASHN's human parser: where the photo had a garment
          of this category, or the result has one (_repainted).
  model   "fashn-v1.5".

What carries over from the Leffa path, each switchable and reported in
"applied": the user's keep mask and the hands are pasted back from the
original (masks.paste_back) and the colours are corrected toward the garment
photo's (preprocessing.match_palette). Cropping the garment photo to the
garment (preprocessing.crop_garment) is there but off: it did nothing for
FASHN's colours and cost it a sleeve now and then. One step is FASHN's alone: everything
but the garment and the body around it is restored from the photo ("restore"),
because a model that redraws every pixel also redraws the face.

Runtime downloads: none. The try-on weights, the two DWPose ONNX models and
the human parser (which upstream fetches from Hugging Face on first use) all
sit in the "tryon-weights" Volume under fashn/, and the containers run with
HF_HUB_OFFLINE=1.

Licences: the code, the try-on weights and DWPose/YOLOX are Apache-2.0. The
human parser (fashn-ai/fashn-human-parser, SegFormer-B4) inherits the NVIDIA
Source Code License for SegFormer, which allows research and evaluation use
only - check it before any commercial use.
"""

import modal

app = modal.App("wardrobe-fashn")

# Pinned so a rebuild gets the code and weights this was tested against.
FASHN_COMMIT = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"
HF_REVISIONS = {
    "fashn-ai/fashn-vton-1.5": "7720683168567eb5a2a4c67f15116c6e29c83ded",
    "fashn-ai/DWPose": "548b5df25b84d9f4aac0611dfa1c2a7a12f15571",
    "fashn-ai/fashn-human-parser": "1f80c34dbab321c5730dda5c3fea279fd3e97498",
}

FASHN_DIR = "/weights/fashn"
HF_HOME = f"{FASHN_DIR}/hf"  # the human parser's Hugging Face cache

_SITE = "/usr/local/lib/python3.10/site-packages/nvidia"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        # The repo asks only for torch>=2.0; these are the versions the Leffa
        # image already runs, plus the ONNX Runtime built for their CUDA 12 /
        # cuDNN 9.
        "torch==2.4.0",
        "torchvision==0.19.0",
        "transformers==4.46.3",  # the human parser is a SegFormer
        "huggingface_hub>=0.34,<1.0",
        "safetensors",
        "numpy==1.26.4",
        "opencv-python==4.10.0.84",
        "onnxruntime-gpu==1.19.2",  # DWPose
        "pillow",
        "einops",
        "tqdm",
        "matplotlib",
        "scipy",  # preprocessing.pair_groups
        "fashn-human-parser==0.1.1",
        "fastapi[standard]",  # the web endpoint
    )
    .pip_install(f"fashn-vton @ git+https://github.com/fashn-AI/fashn-vton-1.5@{FASHN_COMMIT}")
    .env(
        {
            "HF_HOME": HF_HOME,
            # Everything is in the Volume: a cold start never waits on Hugging Face.
            "HF_HUB_OFFLINE": "1",
            # ONNX Runtime looks for CUDA/cuDNN on the library path; torch's
            # wheels bring them here.
            "LD_LIBRARY_PATH": ":".join(
                f"{_SITE}/{lib}/lib"
                for lib in ("cudnn", "cublas", "cuda_runtime", "cufft", "curand", "cuda_nvrtc", "nvjitlink")
            ),
        }
    )
    # masks.py and preprocessing.py, importable however this file is launched.
    .add_local_python_source("modal_app")
)

weights = modal.Volume.from_name("tryon-weights", create_if_missing=True)

# The website's category names -> FASHN's.
CATEGORIES = {"upper_body": "tops", "lower_body": "bottoms", "dresses": "one-pieces"}

# FASHN's own default seed. Unlike Leffa (GOOD_SEED in leffa_app.py) no seed
# has been found to matter; the website sends its own anyway.
SEED = 42
STEPS = 30  # upstream: 20 fast, 30 balanced, 50 quality
GUIDANCE = 1.5  # upstream default

# As in leffa_app.py. "palette" and "single" both use the parser's clothing
# in the result; "off" leaves the model's colours.
COLOUR_MODES = ("palette", "single", "off")
COLOUR_MODE = "palette"

# Human parser label ids (fashn_human_parser.IDS_TO_LABELS).
TOP, DRESS, SKIRT, PANTS, BELT, SCARF, HANDS = 3, 4, 5, 6, 7, 10, 13
SKIN = (1, 2, 12, 13, 14, 15, 16)  # face, hair, arms, hands, legs, feet, torso
BARE_UPPER, BARE_LOWER = (12, 13, 16), (14,)  # arms, hands, torso; legs
CLOTHING = (TOP, DRESS, SKIRT, PANTS, BELT, SCARF)
# The labels a category replaces (fashn_human_parser.BODY_COVERAGE_TO_LABELS).
COVERS = {
    "tops": (TOP, DRESS, SCARF),
    "bottoms": (SKIRT, PANTS, BELT),
    "one-pieces": CLOTHING,
}

# A garment photo with this share of skin and hair in it is someone wearing
# the garment ("model"), not a product shot ("flat-lay").
WORN_SKIN_SHARE = 0.03

# Tried in this order. The model is ~2 GB in bf16, so memory is no constraint;
# the L40S (Leffa's class) is for speed, the A10G for when Modal has no L40S
# free - which happened while this was being built, and a try-on that waits
# minutes for a GPU is worse than a slower one.
GPU = ["L40S", "A10G"]

with image.imports():
    from fastapi import HTTPException, Request


@app.function(image=image, volumes={"/weights": weights}, timeout=3600)
def download():
    """One-off: every weight FASHN needs, into the Volume under fashn/."""
    import os

    os.environ["HF_HUB_OFFLINE"] = "0"  # before huggingface_hub is imported
    from huggingface_hub import hf_hub_download, snapshot_download

    rev = HF_REVISIONS
    hf_hub_download(
        "fashn-ai/fashn-vton-1.5", "model.safetensors", revision=rev["fashn-ai/fashn-vton-1.5"], local_dir=FASHN_DIR
    )
    for name in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
        hf_hub_download("fashn-ai/DWPose", name, revision=rev["fashn-ai/DWPose"], local_dir=f"{FASHN_DIR}/dwpose")
    # The parser is loaded by repo name (from_pretrained), which offline needs
    # the cache's refs/main: so fetch main, and say if it has moved on.
    path = snapshot_download("fashn-ai/fashn-human-parser", allow_patterns=["*.json", "*.safetensors"])
    if not path.rstrip("/").endswith(rev["fashn-ai/fashn-human-parser"]):
        print(f"NOTE: fashn-human-parser main is now {os.path.basename(path)}, not the pinned revision")
    weights.commit()

    for root, _, files in os.walk(FASHN_DIR):
        for f in files:
            p = os.path.join(root, f)
            if not os.path.islink(p) and os.path.getsize(p) > 1e6:
                print(p, f"{os.path.getsize(p) / 1e9:.2f} GB")


@app.cls(
    gpu=GPU,
    image=image,
    volumes={"/weights": weights},
    # TRYON_TOKEN: the bearer token the website sends, the same one as Leffa's.
    secrets=[modal.Secret.from_name("wardrobe-endpoint")],
    scaledown_window=300,
    timeout=600,
)
class Fashn:
    @modal.enter()
    def load(self):
        import logging
        import time

        import onnxruntime as ort
        import torch
        from fashn_vton import TryOnPipeline
        from PIL import Image

        start = time.monotonic()
        # DWPose's two ONNX sessions are created inside the pipeline with
        # cuDNN's default, an exhaustive search for the fastest convolution on
        # first use: ~12 s of every cold start. Ask for the heuristic choice.
        session = ort.InferenceSession

        def heuristic(*args, **kwargs):
            if kwargs.get("providers") == ["CUDAExecutionProvider"]:
                options = (kwargs.get("provider_options") or [{}])[0]
                kwargs["provider_options"] = [{**options, "cudnn_conv_algo_search": "HEURISTIC"}]
            return session(*args, **kwargs)

        ort.InferenceSession = heuristic
        try:
            self.pipeline = TryOnPipeline(weights_dir=FASHN_DIR)
        finally:
            ort.InferenceSession = session
        self.pipeline.logger.setLevel(logging.WARNING)
        # DWPose silently drops to the CPU if ONNX Runtime can't load CUDA.
        providers = self.pipeline.pose_model.pose_estimation.session_det.get_providers()
        self.gpu = torch.cuda.get_device_name(0)
        loaded = time.monotonic()
        # One throwaway step on a blank photo, so the first visitor doesn't
        # wait for CUDA's first-use setup on top of the cold start.
        blank = Image.new("RGB", (576, 864), (127, 127, 127))
        self.pipeline(person_image=blank, garment_image=blank, category="tops", num_timesteps=1)
        print(
            f"FASHN loaded in {loaded - start:.1f}s + {time.monotonic() - loaded:.1f}s warm-up on "
            f"{torch.cuda.get_device_name(0)}, {self.pipeline.inference_dtype}, DWPose on {providers[0]}",
            flush=True,
        )

    @modal.method()
    def run(self, *args, **kwargs) -> dict:
        """Python entry point (modal run, eval/). Same arguments as generate()."""
        return self.generate(*args, **kwargs)

    @modal.fastapi_endpoint(method="POST")
    async def tryon(self, request: "Request") -> dict:
        """The website's entry point, the same contract as Leffa.tryon.

        POST JSON, Authorization: Bearer <TRYON_TOKEN>.
        In:  {"person": b64, "garment": b64, "category": "upper_body",
              "seed": 1, "steps": 30,
              "keep": b64 png (optional, white = leave untouched),
              "protect_hands": true, "colour_fix": true,
              "colour_mode": "palette" | "single" | "off",
              "garment_crop": false, "garment_photo": "" | "model" | "flat-lay",
              "restore": true,
              "guidance": 1.5}
             Leffa's other fields (fit, person_crop, densepose_main,
             pose_single, hands_clean) are accepted and ignored.
        Out: {"image": b64 png, "mask": b64 png, "seed", "model": "fashn-v1.5",
              "applied", "duration_ms"}
        """
        import asyncio
        import base64
        import binascii
        import hmac
        import os
        import time

        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(token.encode(), os.environ["TRYON_TOKEN"].encode()):
            raise HTTPException(401, "bad or missing bearer token")
        try:
            body = await request.json()
            person = base64.b64decode(body["person"], validate=True)
            garment = base64.b64decode(body["garment"], validate=True)
            keep = base64.b64decode(body["keep"], validate=True) if body.get("keep") else None
        except (ValueError, KeyError, TypeError, binascii.Error):
            raise HTTPException(400, "body must be JSON with base64 'person' and 'garment' (and optional 'keep')")

        start = time.monotonic()
        try:
            res = await asyncio.to_thread(
                self.generate,
                person,
                garment,
                garment=body.get("category", "upper_body"),
                seed=int(body.get("seed", SEED)),
                steps=int(body.get("steps", STEPS)),
                scale=float(body.get("guidance", GUIDANCE)),
                keep=keep,
                protect_hands=bool(body.get("protect_hands", True)),
                colour_fix=bool(body.get("colour_fix", True)),
                colour_mode=str(body.get("colour_mode") or ""),
                garment_crop=bool(body.get("garment_crop", False)),
                restore=bool(body.get("restore", True)),
                garment_photo=str(body.get("garment_photo") or ""),
            )
        except ValueError as e:  # bad category or option, or nobody in the photo
            raise HTTPException(422, str(e))
        b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
        return {
            "image": b64(res["image"]),
            "mask": b64(res["mask"]),
            "seed": res["seed"],
            "model": res["model"],
            "applied": res["applied"],
            "duration_ms": int((time.monotonic() - start) * 1000),
        }

    def generate(
        self,
        person: bytes,
        cloth: bytes,
        garment: str = "upper_body",
        steps: int = STEPS,
        scale: float = GUIDANCE,
        seed: int = SEED,
        keep: bytes | None = None,
        protect_hands: bool = True,
        colour_fix: bool = True,
        colour_mode: str = "",
        garment_crop: bool = False,
        garment_photo: str = "",
        restore: bool = True,
        keep_raw: bool = False,
        **leffa_only,
    ) -> dict:
        """Returns {"image": png bytes, "mask": png bytes, "applied", "seed",
        "model": "fashn-v1.5", "timings": seconds per stage, "gpu": its name}.

        image and mask have the person photo's aspect: the photo fitted into
        576x864, not padded. mask: the area repainted, see _repainted.

        keep: PNG the size of the (upright) person photo, white where the
        photo must come through untouched. FASHN sees the whole photo and
        mostly leaves a phone or a bag alone by itself, but it redraws every
        pixel, so small detail blurs: the original is pasted back over keep.
        applied["keep"] = "3.1% of photo".

        protect_hands: the same for the hands - where the parser sees a hand
        in the photo and still sees one in the result. applied["protect"] =
        "hands".

        garment_crop: crop a product shot down to the garment before it is
        fitted into the model's frame (preprocessing.crop_garment), so the
        garment gets more of the 576x864 pixels. applied["garment"] =
        "cropped". Off by default: on 40 Fashionpedia pairs the colour error
        was the same either way (median dE 6.3 cropped, 5.8 not), and by eye
        the cropped garment sometimes lost its sleeve length.

        garment_photo: "flat-lay" (a product shot) or "model" (someone wearing
        it; FASHN then greys out everything but the garment, using its
        parser). "" = decide from the garment photo: "model" when the parser
        finds skin and hair in it. Reported as applied["garment_photo"].

        colour_mode / colour_fix: as in Leffa.generate. "palette" pairs the
        garment photo's colour groups with the result's and shifts each
        (preprocessing.match_palette) on the pixels the parser calls clothing
        inside the repainted area; "single" is one shift for a one-colour
        garment; "off" leaves the model's colours. applied["colour"].

        restore: FASHN redraws the whole frame, and what it was not asked to
        change comes back slightly different - the face above all (a
        different person at a glance), small things in the background gone.
        So only the garment and the body around it (_redrawn) are taken from
        its output; the face, hair, background and the other half of the
        outfit are the photo's own pixels. applied["restore"] = "71% of
        photo" (the share that is original).

        keep_raw: also return "raw", the model's own output as PNG bytes,
        before colour correction and paste-back (eval/).

        scale: classifier-free guidance. Anything else (Leffa's fit,
        person_crop, densepose_main, ...) is ignored: FASHN has no mask to
        reshape and frames the person itself.
        """
        import io
        import time

        import cv2
        import numpy as np
        from PIL import Image, ImageOps

        from modal_app import masks
        from modal_app.preprocessing import (
            NoPersonFound,
            crop_garment,
            garment_colour,
            garment_palette,
            match_colour,
            match_palette,
        )

        def png(img):
            buf = io.BytesIO()
            img.save(buf, "PNG")
            return buf.getvalue()

        if garment not in CATEGORIES:
            raise ValueError(f"unknown garment type: {garment}")
        category = CATEGORIES[garment]
        colour_mode = (colour_mode or COLOUR_MODE) if colour_fix else "off"
        if colour_mode not in COLOUR_MODES:
            raise ValueError(f"unknown colour_mode: {colour_mode} (one of {', '.join(COLOUR_MODES)})")
        if garment_photo not in ("", "model", "flat-lay"):
            raise ValueError(f"unknown garment_photo: {garment_photo} (model or flat-lay)")
        steps = max(1, min(int(steps), 100))
        applied = {}
        clock = {"start": time.monotonic()}
        pipe = self.pipeline

        person_img = ImageOps.exif_transpose(Image.open(io.BytesIO(person))).convert("RGB")
        cloth_img = Image.open(io.BytesIO(cloth)).convert("RGB")
        if garment_crop:
            cloth_img, cropped = crop_garment(cloth_img)
            if cropped:
                applied["garment"] = "cropped"
        target = None
        if colour_mode != "off":
            try:
                measured = (garment_palette if colour_mode == "palette" else garment_colour)(cloth_img)
                target = (colour_mode, measured) if measured is not None else None
            except Exception as e:  # a cosmetic step: never lose the try-on to it
                print(f"garment colour not measured: {e!r}", flush=True)

        # What the pipeline is about to look at: the photo at most 864 px on
        # its long side. Is anybody in it? DWPose always answers - with nobody
        # found it guesses from the whole frame - so count the body points it
        # is sure of, and ask the parser too.
        small = np.array(pipe.pre_resize(person_img, allow_upsampling=False))
        pose = pipe.pose_model(small[..., ::-1])
        seg_person = pipe.hp_model.predict(small)
        if int((pose["bodies"]["subset"] >= 0).sum()) < 4 or (seg_person > 0).mean() < 0.01:
            raise NoPersonFound()

        if not garment_photo:
            seg_cloth = pipe.hp_model.predict(np.array(pipe.pre_resize(cloth_img, allow_upsampling=False)))
            garment_photo = "model" if np.isin(seg_cloth, SKIN).mean() >= WORN_SKIN_SHARE else "flat-lay"
        applied["garment_photo"] = garment_photo
        clock["look"] = time.monotonic()

        out = pipe(
            person_image=person_img,
            garment_image=cloth_img,
            category=category,
            garment_photo_type=garment_photo,
            num_timesteps=steps,
            guidance_scale=scale,
            seed=seed,
            segmentation_free=True,
        ).images[0].convert("RGB")
        clock["paint"] = time.monotonic()

        w, h = out.size
        gen = np.array(out)
        raw = png(out) if keep_raw else None
        seg_result = pipe.hp_model.predict(gen)
        seg_person = cv2.resize(seg_person.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        m = self._repainted(seg_person, seg_result, category)

        if target is not None:
            shifted = None
            try:
                mode, wanted = target
                # Skin can be the colour of the garment; the parser tells them apart.
                cloth_px = np.isin(seg_result, CLOTHING)
                if mode == "palette":
                    fixed, shifted = match_palette(gen, m, wanted, cloth_px)
                else:
                    fixed, shifted = match_colour(gen, m & cloth_px, wanted)
            except Exception as e:  # a cosmetic step: never lose the try-on to it
                print(f"colour correction failed, skipped: {e!r}", flush=True)
            if shifted:
                gen = fixed
                applied["colour"] = shifted

        original = np.array(person_img.resize((w, h), Image.LANCZOS))
        if restore:
            # Everything that is not the garment or the body around it comes
            # from the photo, with a soft seam.
            alpha = self._redrawn(seg_person, seg_result, category)[..., None]
            gen = (gen * alpha + original * (1 - alpha)).round().astype(np.uint8)
            applied["restore"] = f"{1 - float(alpha.mean()):.0%} of photo"

        # Regions to bring back from the original: what the user painted, and the hands.
        kept = np.zeros((h, w), bool)
        if keep is not None:
            keep_img = ImageOps.exif_transpose(Image.open(io.BytesIO(keep))).convert("L")
            k = np.array(keep_img.resize((w, h), Image.BILINEAR)) > 127
            if k.any():
                kept |= k
                applied["keep"] = f"{k.mean():.1%} of photo"
        if protect_hands:
            hands = (seg_person == HANDS) & (seg_result == HANDS)
            if hands.sum() >= 30:
                kept |= hands
                applied["protect"] = "hands"
        if kept.any():
            gen = masks.paste_back(gen, original, kept, inward=True)
            m = masks.protect(m, kept)
        clock["finish"] = time.monotonic()

        stages = list(clock)
        return {
            **({"raw": raw} if keep_raw else {}),
            "image": png(Image.fromarray(gen)),
            "mask": png(Image.fromarray(m.astype(np.uint8) * 255)),
            "applied": applied,
            "seed": seed,
            "model": "fashn-v1.5",
            "timings": {b: round(clock[b] - clock[a], 3) for a, b in zip(stages, stages[1:])},
            "gpu": self.gpu,
        }

    @staticmethod
    def _redrawn(seg_person, seg_result, category: str):
        """How much of FASHN's output to show per pixel (H x W float32, 0-1)
        when the rest is restored from the photo.

        1 on the garment - old or new, as in _repainted - and on the skin a
        change of garment uncovers or reshapes (arms and chest for a top, legs
        for bottoms), in the photo or in the result; grown a little and faded
        out over a few more pixels, so the seam falls on background next to
        the body and not on its edge.
        """
        import cv2
        import numpy as np

        labels = COVERS[category] + {"tops": BARE_UPPER, "bottoms": BARE_LOWER}.get(category, BARE_UPPER + BARE_LOWER)
        m = (np.isin(seg_person, labels) | np.isin(seg_result, labels)).astype(np.uint8)
        k = max(3, int(0.012 * m.shape[0]) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel), kernel, iterations=2)
        return cv2.GaussianBlur(m.astype(np.float32), (2 * k + 1, 2 * k + 1), 0)

    @staticmethod
    def _repainted(seg_person, seg_result, category: str):
        """The "area repainted" the website shows: H x W bool.

        FASHN is run without a mask and redraws the whole frame, so there is
        no mask it used. What changed in substance is the garment: everywhere
        the photo had clothing of this category (the old top, even where the
        new one leaves skin) plus everywhere the result has it (the new top,
        even where it is longer or wider), by FASHN's own human parser, closed
        and grown a few pixels to take in the garment's edge.
        """
        import cv2
        import numpy as np

        labels = COVERS[category]
        m = (np.isin(seg_person, labels) | np.isin(seg_result, labels)).astype(np.uint8)
        k = max(3, int(0.012 * m.shape[0]) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        return cv2.dilate(m, kernel) > 0


@app.local_entrypoint()
def main(
    person: str,
    cloth: str,
    garment: str = "upper_body",
    steps: int = STEPS,
    guidance: float = GUIDANCE,
    seed: int = SEED,
    keep: str = "",
    protect_hands: bool = True,
    colour_fix: bool = True,
    colour_mode: str = "",
    garment_crop: bool = False,
    garment_photo: str = "",
    restore: bool = True,
    gpu: str = "",
    out: str = "result_fashn.png",
):
    r = lambda f: open(f, "rb").read()  # noqa: E731
    cls = Fashn.with_options(gpu=gpu) if gpu else Fashn
    res = cls().run.remote(
        r(person),
        r(cloth),
        garment=garment,
        steps=steps,
        scale=guidance,
        seed=seed,
        keep=r(keep) if keep else None,
        protect_hands=protect_hands,
        colour_fix=colour_fix,
        colour_mode=colour_mode,
        garment_crop=garment_crop,
        garment_photo=garment_photo,
        restore=restore,
    )
    open(out, "wb").write(res["image"])
    open(out.replace(".png", "_mask.png"), "wb").write(res["mask"])
    print(f"saved {out} (+ _mask.png), applied: {res['applied'] or 'none'}, seconds: {res['timings']}")
