# Why Leffa fails on real photos: diagnostics

Controlled experiments on the 100-pair Fashionpedia eval (everyday photos +
VITON-HD store tops), 30 steps, guidance 2.5, seed 1 unless stated. Metric:
`colour_de` from `eval/street_eval.py` (CIE76 dE, garment vs core of the
repainted area; > 20 = visibly a different colour). Baseline = the run in
`eval/results/fashionpedia_eval/` (median 8.2, mean 13.0, 17% > 20).

All experiments ran through `eval/diag_app.py`, a twin of the service that
calls the service's own `load()` and `generate()` and only swaps in knobs. With
no knobs it reproduces the baseline dE of every pair tested to 0.1.

## Summary

Most of the visible failures are not the diffusion model. They are three
preprocessing faults that hand the model the wrong inputs:

| # | Fault | Where | Fires on | Effect of fixing (measured) |
|---|-------|-------|----------|-----------------------------|
| 1 | DensePose conditioning shows the **wrong person** (or an empty frame) whenever more than one person is detected | Leffa `DensePosePredictor.predict_seg` | 40 / 100 pairs | see 2 |
| 2 | OpenPose keypoints are a **mix of several people** whenever more than one body is found, so arm strokes fly across the photo | Leffa `preprocess/openpose/run_openpose.py` | 26 / 100 pairs | 1 + 2 together: median 8.2 -> 6.8, mean 13.0 -> 10.5, > 20: 17 -> 10 |
| 3 | The hand cut-out is grown ~12 px and leaves **scraps of the old garment** beside the hands; the model continues the old garment from them | `masks.densepose_hands` / `paste_back` | any hand touching the torso or a long sleeve | 1 + 2 + 3: median 6.8, mean 10.2, > 20: 11; fixes #61, #76, #5 and the leftover cuffs on #96, #10 |

Guidance scale, step count, the CFG-rescale factor, the seed and the VAE are
not where the colour goes wrong (section 3).

## 1. Bleed-through (#96, #10)

**The old garment is inside the mask.** #96: 98% of the pixels the parser
calls upper-clothes are masked, #10: 97%. What is left outside is the cuff
next to each hand (the hand cut-out, fault 3). The masked-image latent cannot
carry the old garment: Leffa zeroes those pixels before encoding
(`masked_image = src_image * (mask < 0.5)`).

**What actually happened: the model had no body to dress.** Leffa's
`predict_seg` draws detections with `DensePoseResultsFineSegmentationVisualizer(inplace=False)`,
and with `inplace=False` `MatrixVisualizer.visualize` runs
`image_target_bgr *= 0` before drawing *each* detection. So only the last
detection survives - detectron2 sorts by score, so that is the *least*
confident one: a bystander, a face on a poster, an audience member's arm.

- #96: the conditioning image is one small blob at the right edge of the
  frame (a spectator). Nothing where the model is standing.
- #10: the conditioning image is the seated man in the background; the main
  subject is absent. The model painted a bare torso on the seated man and a
  grey veil where it had a mask but no body.
- #52, #37 (single runway model, "small/far person" bucket): same - a
  spectator's sliver is the only thing in the DensePose image.

Sheets: `eval/results/diag_inspect/sheet_{96,10,52,37}.jpg` (parse + keypoints |
DensePose | mask | baseline result).

Cross-check: with the other faults fixed, feeding a deliberately *blank*
DensePose image gives #96 dE 69.8 and #52 dE 36.3 - the baseline failures
(69.4, 36.3) again. On single-person frontal photos a blank DensePose still
gets the colour right but the shape goes baggy (#77, #90), so DensePose
mainly carries body shape; the model falls apart when it is missing *and*
the mask is wrong. `eval/results/diag_carry/sheet_01.jpg`.

The grey "pattern" seen through the white blouse in #96 is not the old
knit: it is what the model invents with a mask, no body, and dark cuffs left
at the wrists.

The mask spilling onto the poster (#10), the second model (#96) and the long
diagonal lobes (#49, #46) is fault 2. Leffa's OpenPose wrapper takes
`subset[0]` (the first body) but then indexes `candidate` - the flat list of
*every* person's peaks - with an insert/pop loop that is only right when one
person is in the photo. With two or more, shoulder/elbow/wrist come from
different people, and `get_agnostic_mask_hd` draws 60-px arm strokes between
them. `masks.body_lines` (hips, torso length - every fit option) reads the
same mixed keypoints.

**Fix tested** (knobs `dp=main`, `pose=fixed`): condition on the detection
covering the most pixels; take all 18 keypoints from one body (the one
spanning the largest box).

| pair | baseline | DensePose fixed | + OpenPose fixed |
|------|----------|-----------------|------------------|
| #96 | 69.4 | 37.0 | 3.9 |
| #10 | 47.5 | 24.8 | 12.6 |
| #52 | 36.3 | 1.9 | 1.9 |
| #26 | 35.1 | 13.5 | 4.3 |
| #46 | 75.4 | 75.8 | 5.5 |
| #49 | 22.4 | 20.4 | 15.5 |

Sheets: `eval/results/diag_dp/sheet_01.jpg`, `sheet_02.jpg`.

On all 100 pairs (`python -m eval.diag_dp_stats`):

| slice | n | median dE | mean dE | > 20 |
|-------|---|-----------|---------|------|
| all | 100 | 8.2 -> 6.8 | 13.0 -> 10.5 | 17 -> 10 |
| wrong DensePose person was used | 40 | 11.1 -> 7.0 | 16.3 -> 9.9 | 11 -> 4 |
| more than one OpenPose body | 26 | 9.8 -> 5.7 | 16.4 -> 7.2 | 5 -> 0 |
| neither (one detection, one body) | 59 | 6.7 -> 6.7 | 10.9 -> 10.9 | 6 -> 6 |

The 59 untouched pairs give the same dE to 0.1, so the fix is inert on
single-person photos. dE understates the gain: it measures colour only, and
the fixed results also lose the capes, veils and painted bystanders (#75, #8,
#45, #73, #92, #93 in the sheets). One dE regression, #36 (23 -> 42): the
result is visibly better (the cami is on); the number rises because the
scene is dark.

**Interaction with the person-crop work.** A crop removes far bystanders but
not near ones, and the crop itself needs to know who the main person is.
These fixes are still needed after cropping, and the DensePose box of the
largest detection is a ready-made crop box. #46, #52, #26 from the
"small/far" list were mostly this bug, not size: all three drop below dE 6
with no crop.

**What is still left of #96 after faults 1 + 2:** the old black cuffs at the
wrists (and the plaid cuffs on #10). Those are fault 3 and go away with its
fix (`eval/results/diag_final/sheet_cmp_01.jpg`). The blouse still comes out
sleeveless - a garment-shape problem this study did not chase.

## 2. Side / turned poses (#61, #66, #65, #36)

DensePose and OpenPose are fine on these: one person, a correct body map,
13-17 of 18 keypoints (`eval/results/diag_inspect/sheet_{61,66}.jpg`). The mask
covers the whole old top.

- #66, #65, #36 are **not failures**. The garment is applied correctly in
  every setting tried except guidance 5.0 (noise, see section 3); dE is high because the scene is dark (arcade, cafe) or
  the mask core lands on shadow. Metric artefact.
- #61 is a real failure and its cause is fault 3. Both hands rest on the
  hips; the grown hand cut-outs keep a rim of the old light-grey tee around
  each hand (yellow in `sheet_61.jpg`). The model continues that fabric: grey
  top instead of black.

#61, black top (`eval/results/diag_side/sheet_01.jpg`):

| setting | dE | what you see |
|---------|----|--------------|
| baseline / faults 1+2 fixed | 51.0 | grey long-sleeve |
| `protect_hands=False` | 13.6 | black, correct colour, hands lost |
| hand-made mask without the scraps (`diag_masks.tight`) | 13.7 | black, one arm redrawn badly |
| fault 3 fix (`hands=skin` / `hands=noclothes`) | 12.7 / 14.0 | black |
| seed 2 / seed 3 | 18.4 / 53.2 | half black / grey |
| guidance 1.5 / 3.5 / 5.0 | 53 / 31 / 17 | grey / dark grey / black |
| 50 steps | 47 | grey |

So guidance and steps do not rescue it; the seed makes it a coin flip;
removing the scraps fixes the colour every time. Geometry stays weak in this
pose (arms akimbo seen from the side get simplified, the hem runs over the
shorts) - that is the model's training distribution (frontal studio shots)
and nothing here fixes it. #11 (back view) is the same class: the garment is
not applied before or after these fixes (no other settings were tried on it).

## 3. Colour drift

Studied on 15 pairs the faults above do not touch, by garment colour
(`python -m eval.diag_colour --analyse colour`,
`eval/results/diag_colour/sheet_0{1,2,3}.jpg`).

| setting | median dE | mean dE | notes |
|---------|-----------|---------|-------|
| guidance 2.5, 30 steps (current) | 4.7 | 7.5 | |
| guidance 1.5 | 10.0 | 10.1 | worse everywhere; hue error on dark colours 8 -> 29 deg |
| guidance 3.5 | 4.3 | 7.1 | inside seed noise |
| guidance 5.0 | 7.8 | 8.7 | **breaks**: of the 12 results looked at, 3 are pure noise (#77, #9, #4) and more are grainy (#3, #12, #39) |
| 50 steps | 5.2 | 7.6 | no gain |
| CFG-rescale 0 / 0.7 instead of upstream | 4.7 / 4.7 | 7.4 / 7.4 | no effect at 2.5 |
| seed 2 / seed 3 | 6.4 / 6.9 | 7.6 / 7.9 | seed noise floor: +-0.4 on the mean |

- **Guidance scale: leave at 2.5.** Lower is clearly worse. Higher buys
  nothing measurable. 5.0 turns images to noise because Leffa passes the
  guidance scale as the CFG-rescale factor
  (`rescale_noise_cfg(..., guidance_rescale=guidance_scale)`; the factor is
  meant to be in 0-1). At 2.5 that shrinks the noise prediction by 1-3% and
  is harmless; at 5.0 by 14% on average and up to 30% in late steps
  (measured on #39). With the factor set to 0.7, guidance 5.0 is
  stable but no better than 3.5 (mean 7.7 vs 7.7, 11 pairs,
  `sheet_g_01.jpg`).
- **Steps: 30 is enough.**
- **VAE: not it.** Encoding and decoding each store garment alone moves its
  median colour by dE 0.4 (median over 96 garments, max 2.4; dark, light and
  saturated alike). `python -m eval.diag_vae --pairs all`.
- **It does depend on the garment.** Signed shift of the result relative to
  the garment, current settings:

  | garment | n | mean dE | lightness | chroma | hue error |
  |---------|---|---------|-----------|--------|-----------|
  | black | 3 | 5.9 | +4.1 | +1.8 | - |
  | dark coloured (navy, teal, wine; L 14-29) | 5 | 9.5 | -2.9 | **-6.9** | 8.5 deg |
  | mid, saturated | 4 | 7.5 | -1.4 | -4.0 | 3.2 deg |
  | white / light | 3 | 5.9 | -3.7 | +0.9 | - |

  Dark coloured garments lose a third to a half of their chroma and come out
  nearer black. It is the same across three seeds (-6.6 to -7.0) and across
  steps and rescale, so it is a bias of the model, not sampling noise. No
  inference setting tried removes it.
- **A second, larger source of drift is the surroundings, and that one is
  fixable.** #5 (royal-blue tee over a black tank): baseline dE 20.3, the tee
  comes out navy. With the hand cut-out fixed: 10.0, royal blue
  (`eval/results/diag_final/sheet_cmp_01.jpg`). Scraps of the old garment
  beside the mask pull the new garment's colour toward the old one. The
  user's teal-to-forest-green case (dE ~24) is far above the 9.5 that dark
  colours drift on clean pairs, so it is more likely this (or fault 1) than
  the model's own bias - not verified, the photo was not available to me.

## 4. Seeds

On the 15 clean pairs the per-pair dE range across 3 seeds is 1.9 (median),
6.7 (max). "Generate 2, keep the better colour match" lowers mean dE from
7.7 to 7.0 at twice the GPU cost; 3 seeds give 6.65. Not worth it.

Seeds matter only where an input is broken (#61: 51 / 18 / 53) - fix the
input instead.

## Recommended changes, ranked

1. **Condition on the main person's DensePose** - `modal_app/leffa_app.py`,
   `generate()` (and `preprocess()`; `train_lora.py` if it calls
   `predict_seg`). Replace `self.densepose.predict_seg(src_array)` and
   `predict_iuv(src_array)` with one `self.densepose.predict(src_array)` call
   that returns `(results, boxes_xywh)`; pick
   `i = argmax((r.labels > 0).sum() for r in results)`; draw only that one:
   `seg = np.zeros_like(src_array); self.densepose.visualizer.visualize(seg, ([results[i]], boxes[i:i+1]))`;
   build the hand map from `results[i].labels` pasted at `boxes[i]`. Working
   code: `class DP` in `eval/diag_app.py`. Also saves one detectron2 pass.
   Risk: low - byte-identical output on single-person photos (59/100
   verified). Picks the wrong person only if a bystander is larger than the
   subject.
2. **Take OpenPose keypoints from one body** - same file, where
   `self.openpose(small)` is called (twice). Call
   `self.openpose.preprocessor(resize_image(HWC3(np.asarray(small)), 384), hand_and_face=False)`,
   choose the `subset` row whose keypoints span the largest box, and build
   `[[candidate[int(i)][0] * 384, candidate[int(i)][1] * 512] if i >= 0 else [0, 0] for i in row[:18]]`.
   Raise `NoPersonFound` when `subset` is empty. Working code: `class OP` in
   `eval/diag_app.py`. Better still, choose the body whose neck/shoulders fall
   inside the DensePose box from change 1 so both agree on the person.
   Risk: low. Measured together with 1: table in section 1.
3. **Take clothing out of the hand cut-out, and feather the paste-back
   inward** - `modal_app/masks.py`. `densepose_hands`: compute the grown
   hands as today, then `& ~dilate(parse in (UPPER, DRESS), 11 px ellipse)`
   (needs the parse map passed in, resized to 768x1024 with nearest).
   `paste_back`: build alpha from a blur of `keep` itself so nothing outside
   `keep` is pasted (today it blends 7 px of original - old sleeve - back in
   around each hand). Working code: `_patch_hands` in `eval/diag_app.py`.
   Two variants were run on all 100 pairs on top of 1 + 2 (median 6.8, mean
   10.5, 10 pairs > 20):

   | variant | median | mean | > 20 |
   |---------|--------|------|------|
   | `skin`: hand pixels only, not grown, minus clothing | 6.9 | 10.3 | 13 |
   | `noclothes`: grown as today, minus clothing | 6.8 | 10.2 | 11 |

   Both fix #61 (51 -> 13/14), #76 (22 -> 12), #5 (20 -> 11/10) and remove
   the leftover cuffs on #96 and #10. Ship `noclothes`: same gains, keeps
   today's margin around the hand. The three pairs that newly cross 20 (#40,
   #69, #68) moved from 20.0 to 21 - noise.
   Risk: medium. One real regression seen: #55, a coffee cup held against
   striped long sleeves disappears (both variants), because the sleeve
   around it is now repainted; the baseline kept the cup but also kept
   stripes of the old sleeve on the forearm. The existing `keep` brush is the
   answer for held objects. Hands themselves looked intact in the sheets
   checked (#5, #76, #8, #61) but this change had the least visual review of
   the three: about 20 results by eye, all 100 by number.
4. **Do not expose or raise guidance above ~3.5**; keep 2.5 and 30 steps. If
   higher guidance is ever wanted, first pass a rescale factor of 0.7 instead
   of the guidance scale (needs a patched pipeline call; upstream hard-codes
   it).
5. **Do not build "best of N seeds".** x2 cost for dE 7.7 -> 7.0.

Not fixed by anything here: the model's chroma loss on dark coloured
garments (a colour-transfer step on the repainted garment region could mask
it; not tried), back and strongly turned poses, sheer garments (#22), a
co-ordinated top + trousers parsed as one dress (#23: the mask stops at the
chest), sleeve length on #96.

## Reproducing

```
PYTHONPATH=. python -m eval.diag_baseline_montage          # worst / mid / good sheets of the baseline
PYTHONPATH=. python -m eval.diag_inspect --pairs 96,10,61  # parse, keypoints, DensePose, mask
PYTHONPATH=. python -m eval.diag_run --name dp --pairs all --cfg 'mainpose={"knobs":{"dp":"main","pose":"fixed"}}'
PYTHONPATH=. python -m eval.diag_dp_stats
PYTHONPATH=. python -m eval.diag_vae --pairs all
PYTHONPATH=. python -m eval.diag_colour --analyse colour
PYTHONPATH=. python -m eval.diag_seeds --name colour
PYTHONPATH=. python -m eval.diag_run --name final --tag _nocl --pairs all --no-sheets --cfg 'nocl={"knobs":{"dp":"main","pose":"fixed","hands":"noclothes"}}'
```

`eval/diag_run.py` takes any pairs x any named configs; knobs are documented
at the top of `eval/diag_app.py`. Do not start two runs at the same moment:
Modal's upload of `eval/` fails if result files change while it is building.
Results are cached by folder name only (`diag_<name>/<cfg>/<pair>/`), so
never reuse a config label for different settings.

About 545 GPU try-ons were used. Runs repeat to about dE 1 (#77 gave 12.8
and 12.1 on two identical runs), not bit-exact.
