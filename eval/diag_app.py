"""
A diagnostics twin of modal_app.leffa_app.Leffa, for experiments only.

It runs the *same* load() and generate() code (taken from the Leffa class, not
copied), but swaps the denoising loop for one with extra knobs, so one thing
at a time can be changed without editing the service:

  rescale     "upstream" (default) keeps Leffa's behaviour: the CFG-rescale
              factor is set to the guidance scale itself (pipeline.py passes
              guidance_rescale=guidance_scale). A float uses that factor
              instead (0 = plain CFG, 0.7 = the paper's value).
  densepose   "normal" | "blank" (no body at all, to see what DensePose carries)
  dp          which DensePose detection becomes the conditioning image:
              "upstream" (default) = Leffa's predict_seg, which wipes the canvas
              before drawing each detection, so only the LAST (lowest-score)
              one survives; "main" = the detection covering the most pixels;
              "all" = every detection. Also used for the hands (predict_iuv).
  dp_bgr      True = give detectron2 the BGR image it expects (service passes RGB)
  pose        "upstream" (default) = Leffa's OpenPose wrapper, which mixes up
              people when more than one body is found; "fixed" = the keypoints
              of one body (the one spanning the largest box).
  scheduler   "ddpm" (upstream) | "ddim" | "unipc" | "dpmpp"
  eta         DDIM eta (upstream passes 1.0; DDPM ignores it)
  context     "normal" | "grey": grey = the model also sees nothing OUTSIDE the
              mask (tests how much the unmasked surroundings steer the result)
  hands       "upstream" (default) = masks.densepose_hands: DensePose hands grown
              by 1.2% of the height, cut out of the mask and pasted back with a
              feather that reaches 7 px further out. "skin" = only hand pixels
              the parser does not call clothing (5 px clear of it), not grown,
              and pasted back with the feather turned inward - so no old sleeve
              or shirt next to a hand is left for the model to continue.
              "noclothes" = the grown hands as upstream (so a held cup or phone
              keeps its margin) minus anything the parser calls clothing, same
              inward feather.

Never deployed: it is attached to the same App object and only ever started
with app.run() from the eval/diag_*.py scripts.
"""

from __future__ import annotations

import modal

from modal_app.leffa_app import H, W, Leffa, app, image, weights

diag_image = image.add_local_python_source("eval")


class Knobbed:
    """Stands in for LeffaInference.__call__; upstream's loop plus the knobs."""

    def __init__(self, inner, owner):
        self.inner, self.owner = inner, owner
        self.model, self.device = inner.model, inner.device

    def scheduler(self, name: str):
        base = self.inner.pipe.noise_scheduler
        if name == "ddpm":
            return base
        import diffusers

        cls = {"ddim": diffusers.DDIMScheduler, "unipc": diffusers.UniPCMultistepScheduler,
               "dpmpp": diffusers.DPMSolverMultistepScheduler}[name]
        return cls.from_config(base.config)

    def __call__(self, data, num_inference_steps=50, guidance_scale=2.5, seed=42, **_):
        import inspect

        import torch
        import torch.nn.functional as F
        from leffa.pipeline import latent_to_image, rescale_noise_cfg

        k = self.owner.knobs
        pipe = self.inner.pipe
        vae, unet, enc = pipe.vae, pipe.unet, pipe.unet_encoder
        sched = self.scheduler(k.get("scheduler", "ddpm"))
        generator = torch.Generator(pipe.device).manual_seed(seed)
        to = lambda t: t.to(device=vae.device, dtype=vae.dtype)  # noqa: E731
        src, ref, mask, dp = (to(data[n]) for n in ("src_image", "ref_image", "mask", "densepose"))
        if k.get("densepose", "normal") == "blank":
            dp = torch.full_like(dp, -1.0)
        masked = src * (mask < 0.5)
        if k.get("context", "normal") == "grey":
            masked = torch.zeros_like(masked)

        with torch.no_grad():
            sf = vae.config.scaling_factor
            masked_lat = vae.encode(masked).latent_dist.sample() * sf
            ref_lat = vae.encode(ref).latent_dist.sample() * sf
            mask_lat = F.interpolate(mask, size=masked_lat.shape[-2:], mode="nearest")
            dp_lat = F.interpolate(dp, size=masked_lat.shape[-2:], mode="nearest")
            noise = torch.randn_like(masked_lat)
            sched.set_timesteps(num_inference_steps, device=pipe.device)
            latent = noise * sched.init_noise_sigma

            masked_lat = torch.cat([masked_lat] * 2)
            ref_lat = torch.cat([torch.zeros_like(ref_lat), ref_lat])
            mask_lat = torch.cat([mask_lat] * 2)
            dp_lat = torch.cat([dp_lat] * 2)

            params = set(inspect.signature(sched.step).parameters)
            extra = {}
            if "eta" in params:
                extra["eta"] = float(k.get("eta", 1.0))
            if "generator" in params:
                extra["generator"] = generator
            rescale = k.get("rescale", "upstream")
            phi = guidance_scale if rescale == "upstream" else float(rescale)
            stats = []
            for t in sched.timesteps:
                x = sched.scale_model_input(torch.cat([latent] * 2), t)
                x = torch.cat([x, mask_lat, masked_lat, dp_lat], dim=1)
                _, feats = enc(ref_lat, t, encoder_hidden_states=None, return_dict=False)
                pred = unet(x, t, encoder_hidden_states=None, cross_attention_kwargs=None,
                            added_cond_kwargs=None, reference_features=list(feats), return_dict=False)[0]
                uncond, cond = pred.chunk(2)
                cfg = uncond + guidance_scale * (cond - uncond)
                out = rescale_noise_cfg(cfg, cond, guidance_rescale=phi) if guidance_scale > 0 and phi else cfg
                stats.append((float(cond.float().std()), float(cfg.float().std()), float(out.float().std())))
                latent = sched.step(out, t, latent, **extra, return_dict=False)[0]
            self.owner.last_stats = stats
            return {"generated_image": latent_to_image(latent, vae)}


class DP:
    """Stands in for DensePosePredictor; see the `dp` knob."""

    def __init__(self, inner, owner):
        self.inner, self.owner = inner, owner

    def _predict(self, image):
        import numpy as np

        if self.owner.knobs.get("dp_bgr"):
            image = np.ascontiguousarray(image[:, :, ::-1])
        results, boxes = self.inner.predict(image)
        n = 0 if results is None else len(results)
        areas = [int((r.labels > 0).sum()) for r in results] if n else []
        pick = int(np.argmax(areas)) if n else -1
        self.owner.info.update(dp_n=n, dp_areas=areas, dp_pick=pick,
                               dp_boxes=[[int(v) for v in b] for b in boxes.cpu().numpy()] if n else [])
        return results, boxes, pick

    def predict_seg(self, image):
        import numpy as np

        mode = self.owner.knobs.get("dp", "upstream")
        results, boxes, pick = self._predict(image)
        seg = np.zeros(image.shape, dtype=image.dtype)
        if pick < 0:
            return seg
        if mode == "upstream":
            order = range(len(results))  # each draw wipes the canvas: the last one wins
        elif mode == "main":
            order = [pick]
        else:  # all: draw every detection, biggest last, without wiping
            order = sorted(range(len(results)), key=lambda i: self.owner.info["dp_areas"][i])
        for i in order:
            one = np.zeros_like(seg)
            self.inner.visualizer.visualize(one, ([results[i]], boxes[i : i + 1]))
            if mode == "all":
                seg[one.any(2)] = one[one.any(2)]
            else:
                seg = one
        return seg

    def predict_iuv(self, image):
        import numpy as np
        import torch

        results, boxes, pick = self._predict(image)
        i = 0 if self.owner.knobs.get("dp", "upstream") == "upstream" else pick
        out = np.zeros(image.shape, dtype=image.dtype)
        if pick < 0:
            return out
        uv = results[i].uv
        uv = (uv - uv.min()) / (uv.max() - uv.min()) * 255
        iuv = torch.cat([results[i].labels[None, ...], uv], dim=0).permute(1, 2, 0).cpu().numpy()
        x1, y1, w, h = (int(v) for v in boxes[i].cpu().numpy().tolist())
        out[y1 : y1 + h, x1 : x1 + w, :] = iuv
        return out[:, :, [0, 2, 1]]


class OP:
    """Stands in for Leffa's OpenPose wrapper; see the `pose` knob."""

    def __init__(self, inner, owner):
        self.inner, self.owner = inner, owner

    def __call__(self, input_image, resolution=384):
        import numpy as np
        import torch
        from preprocess.openpose.annotator.util import HWC3, resize_image

        if self.owner.knobs.get("pose", "upstream") == "upstream":
            return self.inner(input_image, resolution)
        with torch.no_grad():
            img = resize_image(HWC3(np.asarray(input_image)), resolution)
            pose, _ = self.inner.preprocessor(img, hand_and_face=False)
        cand, subset = pose["bodies"]["candidate"], pose["bodies"]["subset"]
        if not subset:
            raise IndexError("no body")

        def points(row):
            return [[cand[int(i)][0] * 384, cand[int(i)][1] * 512] if i >= 0 else [0.0, 0.0] for i in row[:18]]

        def extent(row):
            p = np.array([q for q in points(row) if q[0] > 1 or q[1] > 1])
            return float(np.prod(p.max(0) - p.min(0))) if len(p) > 1 else 0.0

        sizes = [extent(r) for r in subset]
        self.owner.info.update(op_bodies=len(subset), op_pick=int(np.argmax(sizes)))
        return {"pose_keypoints_2d": points(subset[int(np.argmax(sizes))])}


@app.cls(gpu="L40S", image=diag_image, volumes={"/weights": weights}, scaledown_window=120, timeout=900,
         max_containers=8)
class Diag:
    @modal.enter()
    def load(self):
        U = Leffa._get_user_cls()
        self.U = U
        self.u = U.__new__(U)
        self.u.lora = ""
        U.__dict__["load"]._get_raw_f()(self.u)
        self.knobs, self.last_stats, self.info = {}, [], {}
        self.u.densepose = DP(self.u.densepose, self)
        self.u.openpose = OP(self.u.openpose, self)
        self._patch_hands()
        self.u.inference = {n: Knobbed(inf, self) for n, inf in self.u.inference.items()}

    def _patch_hands(self):
        """The `hands` knob: swap masks.densepose_hands / paste_back, remembering the parse."""
        import cv2
        import numpy as np

        from modal_app import masks as M

        parsing = self.u.parsing
        self.last_parse = None

        def remember(img):
            out = parsing(img)
            self.last_parse = np.array(out[0])
            return out

        self.u.parsing = remember
        hands0, paste0 = M.densepose_hands, M.paste_back

        def densepose_hands(part_index, grow=0.012):
            mode = self.knobs.get("hands", "upstream")
            if mode == "upstream" or self.last_parse is None:
                return hands0(part_index, grow)
            h, w = part_index.shape
            clothes = cv2.resize(np.isin(self.last_parse, (4, 7)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            clothes = cv2.dilate(clothes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
            if mode == "noclothes":  # grown as upstream (keeps a held cup or phone), minus clothing
                return hands0(part_index, grow) & ~clothes
            return np.isin(part_index, M.DP_HANDS) & ~clothes

        def paste_back(generated, original, keep, feather=7):
            if self.knobs.get("hands", "upstream") == "upstream":
                return paste0(generated, original, keep, feather)
            if not keep.any():
                return generated
            k = feather | 1
            blur = cv2.GaussianBlur(keep.astype(np.float32), (2 * k + 1, 2 * k + 1), 0)
            alpha = (np.clip((blur - 0.5) * 2, 0, 1) * keep)[..., None]  # 0 at the edge of keep, 1 inside
            return (original * alpha + generated * (1 - alpha)).round().astype(np.uint8)

        M.densepose_hands, M.paste_back = densepose_hands, paste_back

    @modal.method()
    def run(self, person: bytes, cloth: bytes, knobs: dict | None = None, **kwargs) -> dict:
        """Leffa.generate(person, cloth, **kwargs) with the loop knobs in `knobs`."""
        self.knobs, self.info = knobs or {}, {}
        res = self.U.generate(self.u, person, cloth, **kwargs)
        res["info"] = self.info
        res["stats"] = self.last_stats  # per step: std of cond / cfg / final noise prediction
        return res

    @modal.method()
    def inspect(self, person: bytes, knobs: dict | None = None) -> dict:
        """Everything the mask is built from, at 768x1024 unless noted.

        parse (384x512 label map), keypoints (384x512), densepose (the seg
        image the model is conditioned on), parts (DensePose part index, 0 =
        none, 3/4 = hands), agnostic (Leffa's mask before masks.py, 384x512).
        """
        import io

        import numpy as np
        from leffa_utils.utils import get_agnostic_mask_hd, resize_and_center
        from PIL import Image

        u = self.u
        self.knobs, self.info = knobs or {}, {}
        src = resize_and_center(Image.open(io.BytesIO(person)), W, H)
        small = src.resize((W // 2, H // 2))
        parse, _ = u.parsing(small)
        try:
            kp = u.openpose(small)
        except IndexError:
            kp = {"pose_keypoints_2d": [[0.0, 0.0]] * 18}

        def png(a):
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, "PNG")
            return buf.getvalue()

        arr = np.array(src)
        return {
            "parse": png(np.array(parse, dtype=np.uint8)),
            "keypoints": [[float(x), float(y)] for x, y in kp["pose_keypoints_2d"]],
            "densepose": png(np.ascontiguousarray(u.densepose.predict_seg(arr)[:, :, ::-1])),
            "parts": png(np.ascontiguousarray(u.densepose.predict_iuv(arr)[:, :, 0])),
            "agnostic": png(np.array(get_agnostic_mask_hd(parse, kp, "upper_body"))),
            "info": self.info,
        }

    @modal.method()
    def vae_roundtrip(self, img: bytes, crop: bool = True) -> dict:
        """Encode + decode an image with the model's VAE (fp16, as in the service).

        Returns {"input": the 768x1024 image that was encoded, "mode": decoded
        from the posterior mean, "sample": decoded from a posterior sample}.
        """
        import io

        import numpy as np
        import torch
        from leffa.pipeline import latent_to_image
        from leffa.transform import LeffaTransform
        from leffa_utils.utils import resize_and_center
        from PIL import Image

        from modal_app.preprocessing import crop_garment

        im = Image.open(io.BytesIO(img)).convert("RGB")
        if crop:
            im, _ = crop_garment(im)
        ref = resize_and_center(im, W, H)
        vae = self.u.inference["viton_hd"].inner.pipe.vae
        x = LeffaTransform.prepare_image(ref).to(vae.device, vae.dtype)

        def png(p):
            buf = io.BytesIO()
            p.save(buf, "PNG")
            return buf.getvalue()

        with torch.no_grad():
            dist = vae.encode(x).latent_dist
            sf = vae.config.scaling_factor
            mode = latent_to_image(dist.mode() * sf, vae)[0]
            sample = latent_to_image(dist.sample() * sf, vae)[0]
        return {"input": png(ref), "mode": png(mode), "sample": png(sample)}
