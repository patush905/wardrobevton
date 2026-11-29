"""
The GPU service: Leffa virtual try-on on Modal.

    modal run modal_app/download_weights.py        # once: weights into the Volume
    modal run modal_app/leffa_app.py --person person.jpg --cloth top.jpg
    modal run modal_app/leffa_app.py --person person.jpg --cloth jeans.jpg --garment lower_body

Structure:
  - modal.Image with torch, diffusers and the Leffa repo (which vendors its
    own detectron2 + densepose, so no detectron2 build)
  - the "tryon-weights" Volume holding the checkpoints (see download_weights.py)
  - @app.cls so the models load once per container, in @modal.enter()

Leffa builds its own "agnostic" mask (the region to regenerate) from human
parsing + OpenPose, generous and with face/hands kept, which is what it was
trained on. Pass --mask and --pose to use ours instead: the garment mask and
MediaPipe landmarks from server/mapping/garment_mask.py. The pose takes
OpenPose's job (arm strokes so sleeves can change, hands kept) and neither
SCHP nor OpenPose runs:

    python -m server.mapping.garment_mask person.jpg --out out/
    modal run modal_app/leffa_app.py --person person.jpg --cloth top.jpg \
        --mask out/person_upper_mask.png --pose out/person_pose.json

With Leffa's own mask, upper-body try-ons also get the corrections in
masks.py (a skirt wrongly swallowed by the mask, a top + skirt parsed as one
dress). --lora <name> applies a LoRA from train_lora.py to the VITON-HD model
and grows the mask below the hips to match how it was trained. Experimental:
the first adapter (mask-aug) scores worse than no LoRA, see train_lora.py.

    modal run modal_app/leffa_app.py --person person.jpg --cloth top.jpg --lora mask-aug

Two checkpoints:
  viton_hd   - VITON-HD, tops only, frontal women; the stronger model for tops
  dress_code - DressCode, upper_body / lower_body / dresses; use this for pants

Fit: the person picks how the garment should sit (length, width, tucked,
cropped) and masks.apply_fit reshapes the mask to match - Leffa has no text
input, the mask is the only way to tell it. --fit length=longer,width=loose

The website calls the `tryon` web endpoint (deployed with `modal deploy
modal_app/leffa_app.py`): JSON in with base64 images, JSON out with the result,
guarded by a bearer token from the "wardrobe-endpoint" Secret. See
docs/architecture.md for the full request flow.

Cold starts are the thing to design around: expect 30s+ on the first request
after idle. scaledown_window keeps a container alive between requests;
min_containers=1 removes cold starts entirely at the cost of paying while idle.

Leffa's code is MIT licensed, but the checkpoints are trained on VITON-HD and
DressCode, which are research-only. Check those terms before commercial use.
"""

import modal

app = modal.App("wardrobe-leffa")

# Pinned so a rebuild gets the code this was tested against.
LEFFA_COMMIT = "05a259104b6927607776c7edb3e86b75406f20aa"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        # Leffa's requirements.txt is unpinned; these are versions that work together
        # (same torch/diffusers/accelerate stack as catvton_modal.py).
        "torch==2.4.0",
        "torchvision==0.19.0",
        "diffusers==0.35.1",
        "transformers==4.46.3",
        "accelerate==1.10.1",
        "huggingface_hub>=0.34,<1.0",
        "safetensors",
        "peft",
        "numpy==1.26.4",
        "opencv-python-headless",
        "pillow",
        "onnxruntime",  # human parsing runs as ONNX, on CPU
        "einops",
        "fvcore",
        "iopath",
        "pycocotools",
        "omegaconf",
        "cloudpickle",
        "scipy",
        "scikit-image",
        "matplotlib",
        "timm",
        "pyyaml",
        "regex",
        "tqdm",
        "psutil",
        "av",  # imported by the vendored densepose code
        "fastapi[standard]",  # the web endpoint
    )
    .run_commands(
        "git clone https://github.com/franciszzj/Leffa /leffa",
        f"cd /leffa && git checkout {LEFFA_COMMIT}",
    )
    # masks.py and lora.py, importable however this file is launched.
    .add_local_python_source("modal_app")
)

weights = modal.Volume.from_name("tryon-weights", create_if_missing=True)

# Must match LEFFA_DIR in download_weights.py.
LEFFA_DIR = "/weights/leffa"
# LoRA adapters written by train_lora.py: LORA_DIR/<name>/lora.safetensors
LORA_DIR = f"{LEFFA_DIR}/lora"

W, H = 768, 1024  # Leffa's working resolution

# MediaPipe pose landmark indices, (shoulder, elbow, wrist) per arm, and the
# points outlining each hand: wrist, pinky, index, thumb.
ARMS = ((11, 13, 15), (12, 14, 16))
HANDS = ((15, 17, 19, 21), (16, 18, 20, 22))


def pose_mask(mask, landmarks: list[dict], size: tuple[int, int], garment: str, model: str):
    """Our garment mask plus arm strokes from MediaPipe pose, hands cut out.

    mask: the garment mask already fitted to W x H. landmarks: MediaPipe's 33
    points, normalized to the original photo, whose (width, height) is `size`.
    Does what get_agnostic_mask_hd does with OpenPose keypoints: an arm stroke
    shoulder -> elbow -> wrist so long sleeves can become short and vice versa,
    with hands kept so they come back unchanged.
    """
    import cv2
    import numpy as np
    from PIL import Image

    # Same transform as resize_and_center: scale to fit, then center.
    w0, h0 = size
    s = min(W / w0, H / h0)
    left, top = (W - int(w0 * s)) // 2, (H - int(h0 * s)) // 2

    def pt(i):
        lm = landmarks[i]
        return int(left + lm["x"] * w0 * s), int(top + lm["y"] * h0 * s)

    def visible(*idx):
        return all(landmarks[i].get("visibility", 1.0) >= 0.5 for i in idx)

    m = (np.array(mask.convert("L")) > 127).astype(np.uint8) * 255
    # A little generous, like Leffa's dilated parse mask: a hem or collar that
    # segmentation clipped still gets repainted.
    m = cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=4)

    if garment in ("upper_body", "dresses"):
        # Leffa's widths: 60 (VITON-HD) / 45 (DressCode) at 512 px tall.
        width = int((60 if model == "viton_hd" else 45) / 512 * H)
        for arm in ARMS:
            if visible(*arm):
                cv2.polylines(m, [np.array([pt(i) for i in arm])], False, 255, width)
                cv2.circle(m, pt(arm[0]), width // 2, 255, -1)
        for hand in HANDS:
            if visible(*hand):
                hull = cv2.convexHull(np.array([pt(i) for i in hand]))
                keep = cv2.dilate(
                    cv2.fillConvexPoly(np.zeros_like(m), hull, 255), np.ones((5, 5), np.uint8), iterations=3
                )
                m[keep > 0] = 0

    return Image.fromarray(m)


# The starting noise matters more than it should: with some seeds Leffa paints
# a grey or patterned patch across plain black tops, whoever is wearing them.
# Of the seeds tried on ten black tops from the eval set, 1 and 4 gave no
# patches; 42 (Leffa's default) gave five, 3, 6, 7 and 8 were bad too.
GOOD_SEED = 1

# Mask growth (in torso lengths below the hips) used with a LoRA from
# train_lora.py. Inside the range it was trained on.
LORA_EXTEND = 0.15

# How the result's colours are corrected toward the garment photo's
# (preprocessing.py): "palette" pairs the garment's colour groups with the
# result's and moves each (prints, stripes, colour blocks included); "single"
# is the older correction, one shift for a one-colour garment and nothing for
# the rest; "off" leaves the model's colours.
COLOUR_MODES = ("palette", "single", "off")
COLOUR_MODE = "palette"

with image.imports():
    from fastapi import HTTPException, Request


@app.cls(
    gpu="L40S",
    image=image,
    volumes={"/weights": weights},
    # TRYON_TOKEN: the bearer token the website sends to the web endpoint.
    secrets=[modal.Secret.from_name("wardrobe-endpoint")],
    scaledown_window=300,
    timeout=600,
)
class Leffa:
    # Name of a LoRA from train_lora.py to apply to the VITON-HD model, e.g.
    # Leffa(lora="mask-aug"). Each value gets its own containers.
    lora: str = modal.parameter(default="")

    @modal.enter()
    def load(self):
        import sys

        # The repo root holds Leffa's packages plus its vendored detectron2/densepose.
        sys.path.insert(0, "/leffa")
        from leffa.inference import LeffaInference
        from leffa.model import LeffaModel
        from leffa_utils.densepose_predictor import DensePosePredictor
        from preprocess.humanparsing.run_parsing import Parsing
        from preprocess.openpose.run_openpose import OpenPose

        ck = LEFFA_DIR
        self.densepose = DensePosePredictor(
            config_path=f"{ck}/densepose/densepose_rcnn_R_50_FPN_s1x.yaml",
            weights_path=f"{ck}/densepose/model_final_162be9.pkl",
        )
        self.parsing = Parsing(
            atr_path=f"{ck}/humanparsing/parsing_atr.onnx",
            lip_path=f"{ck}/humanparsing/parsing_lip.onnx",
        )
        self.openpose = OpenPose(body_model_path=f"{ck}/openpose/body_pose_model.pth")

        # Both try-on models stay loaded (~7 GB each in fp16), so switching
        # between tops and pants doesn't mean a reload.
        self.inference = {
            name: LeffaInference(
                model=LeffaModel(
                    pretrained_model_name_or_path=f"{ck}/stable-diffusion-inpainting",
                    pretrained_model=f"{ck}/{ckpt}",
                    dtype="float16",
                )
            )
            for name, ckpt in (("viton_hd", "virtual_tryon.pth"), ("dress_code", "virtual_tryon_dc.pth"))
        }

        if self.lora:
            from modal_app.lora import load_lora

            net = self.inference["viton_hd"].model
            load_lora(net.unet, f"{LORA_DIR}/{self.lora}/lora.safetensors")
            net.half().to(self.inference["viton_hd"].device)

    @modal.method()
    def preprocess(self, person: bytes, densepose_main: bool = True, pose_single: bool = True) -> dict:
        """What Leffa's mask is built from, for inspecting or prototyping masks locally.

        Returns {"parse": png bytes, "keypoints": [[x, y] * 18], "densepose": png
        bytes}. parse and keypoints are at 384x512
        (half of the working resolution). parse is a label map with the indices
        in leffa_utils.utils.label_map; keypoints are OpenPose's, [0, 0] if missed.
        densepose_main / pose_single: as in generate().
        """
        import io

        import numpy as np
        from leffa_utils.utils import resize_and_center
        from PIL import Image

        src = resize_and_center(Image.open(io.BytesIO(person)), W, H)
        small = src.resize((W // 2, H // 2))
        parse, _ = self.parsing(small)
        keypoints = self._pose(small, pose_single)[0]["pose_keypoints_2d"]
        seg = self._densepose(np.array(src), densepose_main, seg=True)[0]

        def png(array):
            buf = io.BytesIO()
            Image.fromarray(array).save(buf, "PNG")
            return buf.getvalue()

        return {
            "parse": png(np.array(parse, dtype=np.uint8)),
            "keypoints": [[float(x), float(y)] for x, y in keypoints],
            # The DensePose image the VITON-HD model is conditioned on (768x1024).
            "densepose": png(np.ascontiguousarray(seg[:, :, ::-1])),
        }

    @modal.method()
    def run(self, *args, **kwargs) -> dict:
        """Python entry point (modal run, eval/). Same arguments as generate()."""
        return self.generate(*args, **kwargs)

    @modal.fastapi_endpoint(method="POST")
    async def tryon(self, request: "Request") -> dict:
        """The website's entry point. POST JSON, Authorization: Bearer <TRYON_TOKEN>.

        In:  {"person": b64, "garment": b64, "category": "upper_body",
              "fit": {"length": "longer", ...}, "seed": 1, "steps": 30,
              "keep": b64 png (optional, white = leave untouched),
              "protect_hands": true, "person_crop": true, "colour_fix": true,
              "colour_mode": "palette" | "single" | "off",
              "densepose_main": true, "pose_single": true, "hands_clean": true}
        Out: {"image": b64 png, "mask": b64 png, "seed", "model", "applied",
              "duration_ms"}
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
                fit=body.get("fit"),
                seed=int(body.get("seed", GOOD_SEED)),
                steps=int(body.get("steps", 30)),
                keep=keep,
                protect_hands=bool(body.get("protect_hands", True)),
                person_crop=bool(body.get("person_crop", True)),
                colour_fix=bool(body.get("colour_fix", True)),
                colour_mode=str(body.get("colour_mode") or ""),
                densepose_main=bool(body.get("densepose_main", True)),
                pose_single=bool(body.get("pose_single", True)),
                hands_clean=bool(body.get("hands_clean", True)),
            )
        except ValueError as e:  # bad category or fit option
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
        model: str = "",
        mask: bytes | None = None,
        pose: dict | None = None,
        steps: int = 50,
        scale: float = 2.5,
        seed: int = GOOD_SEED,
        extend: float | None = None,
        fit: dict | None = None,
        keep: bytes | None = None,
        protect_hands: bool = True,
        person_crop: bool = True,
        colour_fix: bool = True,
        densepose_main: bool = True,
        pose_single: bool = True,
        hands_clean: bool = True,
        colour_mode: str = "",
    ) -> dict:
        """Returns {"image": png bytes, "mask": png bytes of the mask used,
        "applied": the fit options that changed the mask, "seed", "model"}.

        pose: MediaPipe output for the person photo, {"landmarks": [...33 points]},
        as written by garment_mask.py. Needs `mask` too.

        extend: grow Leffa's upper-body mask this many torso lengths below the
        hips (masks.extend_down). Default: LORA_EXTEND with a mask-aug LoRA, else 0.

        fit: {"length", "width", "tuck", "crop"} - see masks.FIT_OPTIONS. Only
        upper-body try-ons with Leffa's own mask use it; a fit length replaces
        `extend`. Options that could not apply are left out of "applied".

        keep: PNG the size of the person photo, white where the photo must come
        through untouched (a phone, a bag). Cut out of the mask and pasted back
        from the original afterwards. protect_hands does the same for the hands
        DensePose finds. Both are reported in "applied".

        person_crop: when the person is small in the frame, run the try-on on a
        3:4 crop around them so the torso gets the full resolution, and paste
        the result back (masks.crop_box / paste_crop). The image and mask
        returned keep the whole-photo framing either way. Only with Leffa's own
        mask. Reported as applied["person_crop"] = "1.8x" (the zoom).

        colour_mode: how the result's colours are corrected toward the garment
        photo's; "" = COLOUR_MODE.
          "palette"  the garment's colour groups are paired with the result's
                     and each is shifted toward its partner, pixel by pixel
                     (preprocessing.match_palette), on the pixels the human
                     parser calls clothing in the result. Prints, stripes and
                     colour blocks included. applied["colour"] =
                     "palette 3 groups, dE 9" (pairs moved, mean shift).
          "single"   one shift for a one-colour garment
                     (preprocessing.match_colour); anything else is left
                     alone. applied["colour"] = "dE 9".
          "off"      the model's colours.
        colour_fix: False is colour_mode="off", whatever colour_mode says (the
        switch older callers send).

        Three fixes for what the model is given (docs/diagnostics.md), each on
        by default and switchable so one can be turned off on its own:

        densepose_main: with several people in the photo, condition the model
        on the one covering the most pixels and take the hands from that same
        person (_densepose). Off = upstream Leffa, whose conditioning image
        ends up showing only the least confident detection. Reported as
        applied["body"] = "1 of 3 people" when there was a choice.

        pose_single: take all 18 OpenPose keypoints from one body, the one
        spanning the largest box (_pose). Off = upstream's wrapper, which
        mixes several people's joints, so arm strokes cross the photo.
        Reported as applied["pose"] = "1 of 2 bodies" when there was a choice.

        hands_clean: keep clothing out of the protected hands
        (masks.densepose_hands with the parse; needs Leffa's own mask) and
        paste kept regions back with the soft edge inside them
        (masks.keep_alpha), so no rim of the old garment survives beside a
        hand. Something held against a long sleeve is then no longer kept
        automatically: paint it with `keep`. Reported as
        applied["hands_clean"] = "31% trimmed" when clothing was cut away.
        """
        import io

        import numpy as np
        from leffa_utils.utils import resize_and_center
        from PIL import Image, ImageOps

        from modal_app import masks
        from modal_app.preprocessing import crop_garment, fit_crop, garment_colour, garment_palette

        def png(img):
            buf = io.BytesIO()
            img.save(buf, "PNG")
            return buf.getvalue()

        if garment not in ("upper_body", "lower_body", "dresses"):
            raise ValueError(f"unknown garment type: {garment}")
        # VITON-HD only knows tops, so anything else goes to the DressCode model.
        model = model or ("viton_hd" if garment == "upper_body" else "dress_code")
        if model == "viton_hd" and garment != "upper_body":
            raise ValueError("viton_hd only supports upper_body; use dress_code")
        if pose is not None and mask is None:
            raise ValueError("pose needs a mask: pass our garment mask with it")
        fit = masks.check_fit(fit)
        colour_mode = (colour_mode or COLOUR_MODE) if colour_fix else "off"
        if colour_mode not in COLOUR_MODES:
            raise ValueError(f"unknown colour_mode: {colour_mode} (one of {', '.join(COLOUR_MODES)})")
        applied = {}

        # Fit into 768x1024 without cropping: scale down, pad with white.
        person_img = Image.open(io.BytesIO(person))
        src = resize_and_center(person_img, W, H)
        cloth_img, cropped = crop_garment(Image.open(io.BytesIO(cloth)).convert("RGB"))
        if cropped:
            applied["garment"] = "cropped"
        ref = resize_and_center(cloth_img, W, H)
        target = None
        if colour_mode != "off":
            try:
                measured = (garment_palette if colour_mode == "palette" else garment_colour)(cloth_img)
                target = (colour_mode, measured) if measured is not None else None
            except Exception as e:  # a cosmetic step: never lose the try-on to it
                print(f"garment colour not measured: {e!r}", flush=True)
        keep_img = ImageOps.exif_transpose(Image.open(io.BytesIO(keep))).convert("L") if keep is not None else None

        auto = mask is None
        if garment == "upper_body" and extend is None:
            # Only the mask-aug adapters were tuned on grown masks; colour-aug and
            # anything else expects the normal one.
            extend = LORA_EXTEND if self.lora.startswith("mask-aug") and model == "viton_hd" else 0.0
        parse = None
        if auto:
            m, fit_applied, parse, keypoints = self._agnostic(src, model, garment, extend, fit, pose_single)
        else:
            # Same fit as the person photo so it lines up. resize_and_center pads
            # with white (= "repaint"), so invert around it to pad with black.
            m = ImageOps.invert(Image.open(io.BytesIO(mask)).convert("L"))
            m = ImageOps.invert(resize_and_center(m, W, H).convert("L"))
            if pose is not None:
                m = pose_mask(m, pose["landmarks"], person_img.size, garment, model)
            fit_applied = {}

        k = None
        if keep_img is not None:
            # Same fit and padding trick as the mask above.
            k = np.array(ImageOps.invert(resize_and_center(ImageOps.invert(keep_img), W, H).convert("L"))) > 127
            if k.any():
                applied["keep"] = f"{k.mean():.1%} of photo"

        run = lambda *a: self._paint(  # noqa: E731
            *a, ref, model, protect_hands, steps, scale, seed, target, densepose_main, hands_clean
        )

        # Person small in the frame: run on a 3:4 crop around them, paste back.
        # Any trouble on the crop (no pose found in it, no mask) falls back to
        # the whole frame, as before.
        if auto and person_crop:
            try:
                # crop_box works at the parse resolution, half of the frame.
                found = masks.crop_box(np.array(parse), keypoints["pose_keypoints_2d"], garment)
                if found is not None:
                    (x0, y0, x1, y1), zoom = found
                    box = (2 * x0, 2 * y0, 2 * x1, 2 * y1)
                    src_c = fit_crop(person_img.convert("RGB"), box, (W, H), 255)
                    m_c, fit_c, parse_c, _ = self._agnostic(src_c, model, garment, extend, fit, pose_single)
                    k_c = None
                    if k is not None and k.any():
                        k_c = np.array(fit_crop(keep_img.resize(person_img.size), box, (W, H), 0)) > 127
                    if (np.array(m_c) > 127).mean() < 0.02:
                        raise ValueError("no mask on the crop")
                    out_c, m_c, kept_c, done = run(src_c, m_c, k_c, parse_c)
                    image, full = masks.paste_crop(
                        np.array(src.convert("RGB")),
                        np.array(out_c.convert("RGB").resize((W, H))),
                        np.array(m_c.convert("L")) > 127,
                        kept_c,
                        box,
                        inward=hands_clean,
                    )
                    applied.update(fit_c)
                    applied.update(done)
                    applied["person_crop"] = f"{zoom:.1f}x"
                    return {
                        "image": png(Image.fromarray(image)),
                        "mask": png(Image.fromarray(full.astype(np.uint8) * 255)),
                        "applied": applied,
                        "seed": seed,
                        "model": model,
                    }
            except Exception as e:  # never let the crop sink a try-on
                print(f"person crop failed, using the whole frame: {e!r}", flush=True)

        applied.update(fit_applied)
        out, m, _, done = run(src, m, k, parse)
        applied.update(done)
        return {"image": png(out), "mask": png(m), "applied": applied, "seed": seed, "model": model}

    def _densepose(self, array, main: bool = True, seg: bool = False, parts: bool = False):
        """DensePose for one frame (H x W x 3 array): (seg, parts, people found).

        seg: the fine-segmentation drawing the VITON-HD model is conditioned
        on, as upstream's predict_seg returns it. parts: the part index, H x W
        uint8 (0 = no body, masks.DP_HANDS = hands) - the I channel of
        upstream's predict_iuv, which is all of it this service uses. Each is
        None unless asked for.

        main: both come from one detection, the one covering the most body
        pixels, found in a single detector pass. Upstream draws every
        detection onto a canvas it wipes before each one, so its seg shows
        only the last - the least confident: a bystander, a face on a poster
        - while its iuv is the first. With nobody found, both are blank.
        (People found is 0 when not main.)
        """
        import numpy as np

        if not main:
            return (
                self.densepose.predict_seg(array) if seg else None,
                self.densepose.predict_iuv(array)[:, :, 0] if parts else None,
                0,
            )
        results, boxes = self.densepose.predict(array)
        n = len(results) if results is not None else 0
        seg_img = np.zeros(array.shape, dtype=array.dtype) if seg else None
        part_index = np.zeros(array.shape[:2], dtype=array.dtype) if parts else None
        if n == 0:
            return seg_img, part_index, 0
        i = int(np.argmax([int((r.labels > 0).sum()) for r in results]))
        if seg:
            self.densepose.visualizer.visualize(seg_img, ([results[i]], boxes[i : i + 1]))
        if parts:
            x, y, w, h = (int(v) for v in boxes[i].cpu().numpy().tolist())
            part_index[y : y + h, x : x + w] = results[i].labels.cpu().numpy()
        return seg_img, part_index, n

    def _pose(self, small, single: bool = True):
        """OpenPose on a 384x512 image: ({"pose_keypoints_2d": 18 [x, y]}, bodies found).

        Keypoints in pixels of that image, [0, 0] where missed, the format
        Leffa's mask code and masks.py read. Raises NoPersonFound.

        single: all 18 points come from one body, the one whose points span
        the largest box. Upstream's wrapper takes the first body's row but
        then indexes the flat list of every person's peaks with a loop that is
        only right for one person; with two or more, shoulder, elbow and wrist
        come from different people. (Bodies found is 0 when not single.)
        """
        import numpy as np
        import torch

        from modal_app.preprocessing import NoPersonFound

        if not single:
            try:
                return self.openpose(small), 0
            except IndexError:  # Leffa's wrapper indexes the first body without checking
                raise NoPersonFound() from None
        from preprocess.openpose.annotator.util import HWC3, resize_image

        with torch.no_grad():
            img = resize_image(HWC3(np.asarray(small)), W // 2)
            pose, _ = self.openpose.preprocessor(img, hand_and_face=False)
        candidate, subset = pose["bodies"]["candidate"], pose["bodies"]["subset"]
        if len(subset) == 0:
            raise NoPersonFound()
        w, h = W // 2, H // 2  # candidate is normalised to the image

        def points(row):
            return [
                [float(candidate[int(i)][0]) * w, float(candidate[int(i)][1]) * h] if i >= 0 else [0.0, 0.0]
                for i in row[:18]
            ]

        def extent(pts):
            p = np.array([q for q in pts if q[0] > 1 or q[1] > 1])
            return float(np.prod(p.max(0) - p.min(0))) if len(p) > 1 else 0.0

        bodies = [points(row) for row in subset]
        best = bodies[int(np.argmax([extent(b) for b in bodies]))]
        return {"pose_keypoints_2d": best}, len(bodies)

    def _agnostic(self, src, model: str, garment: str, extend: float | None, fit: dict, pose_single: bool = True):
        """Leffa's own agnostic mask for src (W x H), with our corrections.

        Returns (mask image W x H, what changed the mask - fit options, a
        choice between bodies -, parse, keypoints); the last two at half
        resolution, like upstream. Raises NoPersonFound.
        """
        import numpy as np
        from leffa_utils.utils import get_agnostic_mask_dc, get_agnostic_mask_hd
        from PIL import Image

        from modal_app import masks

        small = src.resize((W // 2, H // 2))
        parse, _ = self.parsing(small)
        keypoints, bodies = self._pose(small, pose_single)
        agnostic = get_agnostic_mask_hd if model == "viton_hd" else get_agnostic_mask_dc
        m = agnostic(parse, keypoints, garment)
        fit_applied = {}
        if garment == "upper_body":
            fixed = masks.upper_body(np.array(m) > 127, np.array(parse), keypoints["pose_keypoints_2d"], extend or 0.0)
            fixed, fit_applied = masks.apply_fit(fixed, np.array(parse), keypoints["pose_keypoints_2d"], fit)
            m = Image.fromarray(fixed.astype(np.uint8) * 255)
        if bodies > 1:
            fit_applied = {**fit_applied, "pose": f"1 of {bodies} bodies"}
        return m.resize((W, H)), fit_applied, parse, keypoints

    def _paint(
        self,
        src,
        m,
        keep,
        parse,
        ref,
        model: str,
        protect_hands: bool,
        steps: int,
        scale: float,
        seed: int,
        target,
        densepose_main: bool = True,
        hands_clean: bool = True,
    ):
        """The try-on itself, on one W x H frame (the whole photo or a crop).

        src: person image; m: repaint mask image; keep: H x W bool the user
        wants untouched, or None; parse: the parser's label map for src, or
        None (a mask passed in: the parser did not run); ref: the garment,
        fitted; target: (colour mode, the garment's colours as measured for it
        - preprocessing.garment_palette or garment_colour) to correct toward,
        or None. densepose_main, hands_clean: see generate().
        Returns (result image, mask image as used, kept regions, applied).
        """
        import numpy as np
        import torch
        from leffa.transform import LeffaTransform
        from PIL import Image

        from modal_app import masks
        from modal_app.preprocessing import match_colour, match_palette

        applied = {}
        src_array = np.array(src)

        # Regions to leave alone: hands (DensePose) and whatever the user painted.
        # One DensePose pass gives the hands and the conditioning image.
        seg, parts, people = self._densepose(
            src_array, densepose_main, seg=model == "viton_hd", parts=protect_hands or model != "viton_hd"
        )
        if people > 1:
            applied["body"] = f"1 of {people} people"
        kept = np.zeros((H, W), bool)
        if protect_hands:
            painted = np.array(m.convert("L")) > 127
            grown = masks.densepose_hands(parts)
            hands = masks.densepose_hands(parts, parse=np.array(parse)) if hands_clean and parse is not None else grown
            if (hands & painted).any():
                kept |= hands
                applied["protect"] = "hands"
            cut = int((grown & ~hands & painted).sum())
            if cut:
                applied["hands_clean"] = f"{cut / max(1, int((grown & painted).sum())):.0%} trimmed"
        if keep is not None and keep.any():
            kept |= keep
        if kept.any():
            m = Image.fromarray(masks.protect(np.array(m.convert("L")) > 127, kept).astype(np.uint8) * 255)

        # DensePose conditioning; the two checkpoints were trained on different encodings.
        if model == "viton_hd":
            dp = seg[:, :, ::-1]
        else:
            dp = np.stack([parts] * 3, axis=-1)

        data = LeffaTransform()(
            {"src_image": [src], "ref_image": [ref], "mask": [m], "densepose": [Image.fromarray(dp)]}
        )
        # Leffa seeds only the sampler's per-step noise; the starting noise comes
        # from torch's global generator, so seed that too or runs don't repeat.
        torch.manual_seed(seed)
        out = self.inference[model](
            data, num_inference_steps=steps, guidance_scale=scale, seed=seed
        )["generated_image"][0]
        if target is not None:
            shifted = None
            try:
                mode, wanted = target
                result = out.convert("RGB").resize((W, H))
                painted = np.array(m.convert("L")) > 127
                if mode == "palette":
                    # Skin can be the colour of the garment; the parser tells them apart.
                    worn, _ = self.parsing(result.resize((W // 2, H // 2)))
                    cloth = masks.clothing(np.array(worn), (W, H))
                    gen, shifted = match_palette(np.array(result), painted, wanted, cloth)
                else:
                    gen, shifted = match_colour(np.array(result), painted, wanted)
            except Exception as e:  # a cosmetic step: never lose the try-on to it
                print(f"colour correction failed, skipped: {e!r}", flush=True)
            if shifted:
                out = Image.fromarray(gen)
                applied["colour"] = shifted
        if kept.any():
            gen = np.array(out.convert("RGB").resize((W, H)))
            out = Image.fromarray(masks.paste_back(gen, np.array(src.convert("RGB")), kept, inward=hands_clean))
        return out, m, kept, applied


@app.local_entrypoint()
def main(
    person: str,
    cloth: str,
    garment: str = "upper_body",
    model: str = "",
    mask: str = "",
    pose: str = "",
    steps: int = 50,
    lora: str = "",
    fit: str = "",
    seed: int = GOOD_SEED,
    keep: str = "",
    protect_hands: bool = True,
    person_crop: bool = True,
    colour_fix: bool = True,
    colour_mode: str = "",
    densepose_main: bool = True,
    pose_single: bool = True,
    hands_clean: bool = True,
    out: str = "result_leffa.png",
):
    import json

    r = lambda f: open(f, "rb").read()  # noqa: E731
    res = Leffa(lora=lora).run.remote(
        r(person),
        r(cloth),
        garment=garment,
        model=model,
        mask=r(mask) if mask else None,
        pose=json.load(open(pose)) if pose else None,
        steps=steps,
        fit=dict(kv.split("=") for kv in fit.split(",")) if fit else None,
        seed=seed,
        keep=r(keep) if keep else None,
        protect_hands=protect_hands,
        person_crop=person_crop,
        colour_fix=colour_fix,
        colour_mode=colour_mode,
        densepose_main=densepose_main,
        pose_single=pose_single,
        hands_clean=hands_clean,
    )
    open(out, "wb").write(res["image"])
    open(out.replace(".png", "_mask.png"), "wb").write(res["mask"])
    print(f"saved {out} (+ _mask.png), fit applied: {res['applied'] or 'none'}")
