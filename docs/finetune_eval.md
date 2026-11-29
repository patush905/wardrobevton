# Fine-tune evaluation protocol

How a LoRA checkpoint is judged against the model the site runs today (Leffa
with no LoRA). The site keeps the current model unless a fine-tune clearly
wins: better colour on everyday photos, nothing else worse, and a blind A/B
test that it wins.

Code: `eval/ft_eval.py` (runs on Modal), `eval/ft_report.py` (tables),
`eval/ab_page.py` (blind A/B page and its scoring), `eval/make_splits.py` and
`eval/splits/` (the pair lists). Commands run from the repo root with
`PYTHONPATH=.` and the project venv. Run log and spend: `docs/finetune.md`.

## Splits

Fixed and committed: `eval/splits/val.csv`, `eval/splits/test.csv`
(columns `kind,n,person,cloth`; `n` is the pair's number in its source list).

| split | Fashionpedia (everyday photos) | VITON-HD test (studio) | used for |
|---|---|---|---|
| val | pairs 101-169 (69) | 100 pairs | choosing a checkpoint; looked at as often as needed |
| test | pairs 1-100 (100) | 200 other pairs | the verdict, once, for the checkpoint val picked |

- The VITON-HD pairs are a seeded random draw (seed 20261129) from lines
  101-2032 of `test_pairs.txt`. Lines 1-100 are in neither split: every
  earlier eval in this repo used them.
- No person is in both splits, and no garment photo is: VITON-HD pairs whose
  garment (own or assigned) is one of the 169 Fashionpedia garments were
  left out of the draw.
- Training uses the VITON-HD *train* split only, so no test person or
  garment has been trained on. The user's own photos are in no split.
- Known contact with the test set: Fashionpedia pairs 1-100 were used while
  the colour correction and person crop were developed, and checkpoint 1 of
  `colour-aug` was looked at on pairs 1-30 (which is where the hypotheses for
  round 1 came from). Nothing has been *selected* on them, and the fine-tune
  comparison runs with the colour correction off, so this does not favour a
  fine-tune. In the final production-default comparison it can only favour
  the baseline (the correction was tuned on these pairs with that model).

Why these sizes. On the 30 pairs checkpoint 1 was scored on, the paired
difference (checkpoint - baseline) had a standard deviation of 8.2 delta E,
0.038 SSIM, 0.040 LPIPS. With that spread, the smallest mean difference
detectable at 80% power (two-sided 5%) is about:

| | pairs | colour dE | SSIM | LPIPS |
|---|---|---|---|---|
| val | 69 / 100 | 2.8 | 0.011 | 0.011 |
| test | 100 / 200 | 2.3 | 0.008 | 0.008 |

Checkpoint 1 moved these by +2.3 dE, -0.022 SSIM and +0.027 LPIPS, so
differences of the size already seen are detectable. A val evaluation is 169
try-ons, about 23 minutes on one L40S (about $0.90), which is what lets every
checkpoint of three runs be scored (16 evaluations, about $15).

## What is run

`eval/ft_eval.py::evaluate`: the site's own pipeline (`Leffa.generate`, the
code at the commit the evaluation was launched from), one arm per call.

- **Colour correction off** (`colour_mode="off"`) on both arms, so the
  correction can neither hide nor fake an effect. Every other switch at its
  production default (person crop, hand protection, ...).
- Fashionpedia: 30 steps, seed 1 (as `eval/street_eval.py`).
  VITON-HD: the person with their own top, 50 steps, seed 1 (the paired half
  of `eval/leffa_eval.py`).
- A LoRA is loaded exactly as `Leffa(lora="<run>/step_<N>")` loads it, mask
  not extended. For runs trained with `--ema` the file loaded is the EMA.
- For the shipping decision only: the chosen checkpoint and the baseline
  again on test with `--colour-mode prod` (the production default,
  correction on), and the unpaired VITON-HD try-ons (`--kinds
  fp,viton,vitonu`) for the A/B page.

## Metrics

| metric | set | better | what it is |
|---|---|---|---|
| `colour_de` | Fashionpedia | lower | `street_eval.colour_de`: CIE76 delta E between the garment's median colour and the median colour of the core of the repainted area. The primary number. ~10 is a visibly different shade, 20+ a different colour |
| `group_de`, `group_ab` | Fashionpedia | lower | `palette_eval.group_de`: per colour group, area-weighted; `group_ab` ignores lightness. Says something about prints and stripes, where one median says nothing |
| `ssim`, `lpips` | VITON-HD paired | higher / lower | against the real photo; the regression check. Same code and image as `leffa_eval.score` |
| `dino_sim` | Fashionpedia | higher | cosine similarity of DINOv2 ViT-S/14 CLS embeddings: garment photo (cropped to its cloth-mask) vs the repainted area of the result. Secondary: a texture / print / shape signal. See "How far to trust dino_sim" |

Also reported for `colour_de`: the median and the share of pairs over 20.

FID / KID are not computed: with 69-300 images per arm they are too noisy to
mean anything, and enough images to fix that (thousands per arm, per
checkpoint) is outside the budget. The blind A/B test covers "does it look
worse" instead.

## Statistics

`python -m eval.ft_report --split val [--noise] [--per-pair]`

Every arm is compared with the baseline **on the same pairs with the same
seed**; a pair that failed on either arm is dropped from both. Per metric:

- the mean paired difference (arm - baseline) with a 95% confidence interval:
  percentile bootstrap, 10,000 resamples of the pairs;
- a Wilcoxon signed-rank test and a sign test (two-sided);
- how many pairs got better / worse by more than a visible step (3 delta E,
  0.01 SSIM / LPIPS, 0.05 dino_sim);
- a verdict word: BETTER / WORSE when the interval excludes 0, else SAME.

Reading it:

- Val p-values are descriptive. About 16 checkpoints x 6 metrics are looked
  at, and the best one is picked, so its val numbers are optimistic. The
  claim is made on test, once, for one checkpoint.
- A fine-tune "improves colour without hurting anything else" on test when
  `colour_de` is BETTER, and none of `ssim`, `lpips`, `group_de`,
  `dino_sim` is WORSE. And the mean difference must be larger than the seed
  noise band below, or the seed alone could have produced it.
- To ship, it must also win the blind A/B test (below).

### Noise floor

`modal run --detach -m eval.ft_eval::noise --split val`, then `ft_report --noise`.

20 Fashionpedia + 20 VITON-HD pairs of val (every 3rd / 5th row), no LoRA,
seeds 1, 2 and 4 - and seed 1 a second time, to see whether one seed repeats.
The table gives, per metric, the standard deviation of the paired difference
between two seeds of the *same* model, and from it the 95% band a mean
difference over the whole split would stay inside if nothing but the seed had
changed. Measured values: see "Results" below.

Arms are compared at one seed (1, the site's), so this band is what a
"difference" has to clear. If the decision is close, the checkpoint and the
baseline are run again on test at seeds 2 and 4.

## Blind A/B test

    python -m eval.ft_report --split test --images base <tag>
    python -m eval.ab_page --split test --a base --b <tag>
    open eval/results/_finetune/test/ab_base_vs_<tag>/ab.html
    python -m eval.ab_page --score ~/Downloads/ab_choices.csv --key eval/results/_finetune/test/ab_base_vs_<tag>/ab_key.json

One card per pair: person | garment | two results. Sides are random per pair,
cards are in random order, and images are copied to opaque names, so nothing
on the page (or in its source) says which arm is which. The rater picks Left
/ Same / Right (keys 1 / 2 / 3); choices are kept in the browser and exported
with "Download CSV". Scoring reports the fine-tune's win rate over the pairs
where a side was picked, with a Wilson 95% interval and an exact sign test,
overall and per set, then reveals the arm behind every choice.

The fine-tune wins when the interval's lower end is above 50% and the sign
test gives p < 0.05. With 300 pairs and about a third rated "Same", that
takes a win rate of roughly 57% or more. The page for the decision uses the
production default (correction on) on both arms: that is what a visitor
would see.

## Automatic checkpoint evaluation

    modal run --detach -m eval.ft_eval::start_watch --runs colour-aug,colour-gentle,colour-real --early-stop colour-gentle,colour-real --hours 9 --max-evals 17

`watch` (a CPU function in a detached app) looks at
`tryon-weights:leffa/lora/<run>/` every 3 minutes and starts `evaluate` on
the val split for every `step_<N>` that has no result yet - each on its own
L40S, so three runs' checkpoints do not queue. It stops when every run has
logged "done" and been scored, after `--hours`, or after `--max-evals`
evaluations (the spending cap). A failed evaluation is tried once more.

Early stopping: when a run's 2nd or later checkpoint is worse than no LoRA
on both `colour_de` and `ssim`, each 95% interval excluding zero, the watcher
writes `wardrobe-ft-eval:/val/_early_stop/<run>.json` and - for the runs in
`--early-stop` - asks the run to end through the Modal Dict
`wardrobe-ft-stop` (the trainer looks every 250 steps). Runs not listed only
get the verdict. Details and the stops so far: `docs/finetune.md`.

Results: `wardrobe-ft-eval:/val/<tag>/metrics.json` (+ the images), where
`<tag>` is `base` or `<run>__step_<N>`. `python -m eval.ft_report --split
val` downloads whatever is finished and prints the tables;
`modal volume ls wardrobe-ft-eval val` shows what exists.

By hand: `modal run --detach -m eval.ft_eval::run --split val --lora <run>/step_<N> --spawn`.

## Results

Checkpoint tables: `docs/finetune.md`. What does not change with the runs:

### Baseline on val (no LoRA, colour correction off, seed 1; 29 Nov, commit 12afcdc pipeline)

| | colour dE | group dE | group ab | dino_sim | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| mean | 13.2 | 5.0 | 4.5 | 0.422 | 0.853 | 0.100 |
| median | 7.3 | 3.9 | | | | |

16% of the 69 Fashionpedia pairs are over 20 delta E. No pair failed.

### Noise floor measured (val, no LoRA, 20 + 20 pairs, seeds 1 / 2 / 4)

| metric | per-pair SD between two seeds | 95% band for a mean difference on all of val | same seed run twice, largest per-pair gap |
|---|---|---|---|
| colour dE | 1.7 | +-0.4 | 0.4 |
| group dE | 2.6 | +-0.6 | 7.4 |
| group ab | 1.9 | +-0.4 | 8.9 |
| dino_sim | 0.029 | +-0.007 | 0.010 |
| SSIM | 0.021 | +-0.004 | 0.001 |
| LPIPS | 0.016 | +-0.003 | 0.001 |

- The seed moves the val mean by far less than a checkpoint does (checkpoint
  1: +2.8 dE, -0.020 SSIM, +0.023 LPIPS), so one seed is enough to rank
  checkpoints; a mean difference inside the band is not a difference.
- One seed does not repeat exactly on the GPU. For colour dE, SSIM and LPIPS
  the gap is negligible. For the group metrics a single pair can jump by 7-9
  between two identical runs (the colour grouping of the result flips), so
  `group_de` / `group_ab` are trusted as means over the split only, never
  per pair.

### How far to trust dino_sim

`modal run -m eval.ft_eval::check_dino --split val --tag base`: each of the
69 baseline results against all 69 garments. The result's own garment is the
most similar one for 42% of results (chance: 1.4%), mean rank 8.9 of 69, AUC
of own-vs-other 0.75 (own 0.42, other 0.28 on average). So it does see the
garment, coarsely - the repainted area also holds arms and background. It is
reported as a secondary signal and would only count as evidence of harm if
it moved by clearly more than its band (+-0.007).
