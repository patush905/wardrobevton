# Fine-tuning Leffa (LoRA)

Code: `modal_app/train_lora.py` (training), `modal_app/colour_aug.py` (the
colour augmentation), `modal_app/lora.py` (adapters), `eval/lora_eval.py`
(evaluating a checkpoint). The docstrings there are the reference; this page
is the run log and the commands.

All commands run from the repo root with `PYTHONPATH=.` and the project venv.

## Runs

| name | what | steps | result |
|---|---|---|---|
| `mask-aug` | mask grown below the hem for 75% of samples | 3,000 (~1 epoch) | worse than no LoRA |
| `colour-aug` | paired colour augmentation on 60% of samples, no mask change | 15,000 (~5 epochs), 8 h on an L40S | checkpoint 1 worse than no LoRA on every metric; round 1's control |
| `colour-gentle` | as `colour-aug`, optimised gently: lr 3e-5 after a 500-step warmup, rank 16, EMA 0.999 | 6,750 of 15,000 (stopped early) | as bad as `colour-aug` at 2500 and 5000 steps (round 1, B) |
| `colour-real` | as `colour-gentle`, realistic recolouring on 40% of samples | 15,000 or 8 h | running (round 1, C) |

`colour-aug`: rank 64, lr 1e-4 constant, batch 4, AdamW, seed 0. Checkpoints
at steps 3750, 7500, 11250 and the last step (15000, or a little less if the
8-hour limit comes first).

    modal run --detach -m modal_app.train_lora::main --name colour-aug --spawn \
        --steps 15000 --rank 64 --colour-aug 0.6 --save-every 3750 --max-hours 8

`--spawn` matters: without it the local process waits for the run, and killing
that process cancels the run even under `--detach` (this ended the first
launch of `colour-aug` after 100 steps).

## Round 1 (29 Nov): why checkpoint 1 got worse

How checkpoints are judged: `docs/finetune_eval.md`. On the validation split
checkpoint 1 of `colour-aug` (step 3750) is worse than no LoRA on everything
measured, colour included (table below), while its training validation loss
fell (val_colour 0.143 -> 0.114). The loss does not track what the sampler
produces. Three explanations, and the run that tests each:

| run | tests | differs from the control in |
|---|---|---|
| `colour-aug` (A, control) | "it was just too early" | nothing: its later checkpoints (7500, 11250, 15000) answer this |
| `colour-gentle` (B) | "the optimisation is too rough" | lr 3e-5 with a 500-step warmup (was 1e-4), rank 16 (was 64), EMA 0.999 of the weights; same augmentation |
| `colour-real` (C) | "full-circle recolouring teaches that colours vary" | B's optimisation, plus `--colour-style realistic` on 40% of samples (was "full" on 60%) |

B against A isolates the optimisation, C against B the augmentation. Batch 4,
seed 0, 15,000 steps each.

B and C started on an L40S at 15:37 EST and were moved to H100s at step 1500
(user's decision, to finish sooner): each app was stopped right after its
step-1500 `resume.pt` was written (16:26) and the same name relaunched with
the same settings plus `--gpu H100`, which resumes from `resume.pt` - weights,
EMA, optimizer and step count, so the schedule continues where it was. Both
logs show `start` at step 1500 on "NVIDIA H100 80GB HBM3" and the loss
carrying on at the same level (0.030-0.035). Speed: 0.98 s/step on the H100
against 1.90 on the L40S.

    modal run --detach -m modal_app.train_lora::main --name colour-gentle --spawn \
        --steps 15000 --lr 3e-5 --rank 16 --warmup 500 --ema 0.999 \
        --colour-aug 0.6 --save-every 2500 --max-hours 7 --gpu H100
    modal run --detach -m modal_app.train_lora::main --name colour-real --spawn \
        --steps 15000 --lr 3e-5 --rank 16 --warmup 500 --ema 0.999 \
        --colour-aug 0.4 --colour-style realistic --save-every 2500 --max-hours 7 --gpu H100

`--max-hours` counts training time across restarts; the runs need about 4.5 h
in all (0.8 on the L40S + 3.7 on the H100), so 7 leaves room and still caps
the bill.

| run | app | GPU | checkpoints (EST, 29 Nov) | ends (EST) |
|---|---|---|---|---|
| `colour-aug` | `ap-3V7IFY4wTfqfFkZpN9Y5KP` | L40S | 3750 (done), 7500 ~16:45, 11250 ~18:45, last ~20:45 | ~20:45 |
| `colour-gentle` | `ap-lgv6GtwE69STZ4HkkD3pzk` (first 1500 steps: `ap-l5jrYhryc8DPLlciM5Gnzw`) | H100 | 2500 16:44, 5000 17:25, then stopped early | ended 17:55 at step 6750 |
| `colour-real` | `ap-byNO8eTVTisjmr6uQcghb1` (first 1500 steps: `ap-L9uV0xIh2rzSHudQ7rARXC`) | H100 | 2500 16:44, 5000 17:25, 7500 ~18:06, 10000 ~18:47, 12500 ~19:28, 15000 ~20:10 | ~20:10 |

Each checkpoint's validation result follows about 25 minutes after it.
Stop a run by hand: `modal app stop <app id> --yes` (checkpoints so far stay).

### Early stopping

Rule: a run is stopped when, at its 2nd checkpoint or a later one, it is
worse than no LoRA on the validation split on **both** colour delta E and
paired SSIM, each with the 95% confidence interval of the paired difference
excluding zero.

It is implemented in the watcher (`eval/ft_eval.py::watch`), which applies
the rule each time a checkpoint has been scored, writes the verdict to
`wardrobe-ft-eval:/val/_early_stop/<run>.json` (`eval.ft_report` prints it)
and, for the runs named in `--early-stop`, puts the run's name in the Modal
Dict `wardrobe-ft-stop`. `train_lora.py` reads that Dict every 250 steps; a
named run saves a last checkpoint, logs `done` with the reason and ends, so
the stop takes effect within ~4 minutes on an H100. That last checkpoint is
not scored.

`colour-gentle` and `colour-real` are stopped this way. The control,
`colour-aug`, was started before the trainer read the Dict and is not to be
touched: for it the watcher only writes the verdict, and stopping it is a
manual `modal app stop ap-3V7IFY4wTfqfFkZpN9Y5KP --yes`.

Early stops so far:

| run | fired at | verdict | what happened |
|---|---|---|---|
| `colour-gentle` | step 5000 (scored 17:51 EST) | colour dE +3.2 [+1.2, +5.3], SSIM -0.021 [-0.028, -0.014] | stopped by the watcher; the run ended itself at step 6750 with a last checkpoint (`step_6750`, not scored), 2.2 h of training in all |
| `colour-aug` | step 7500 (scored 17:12 EST) | colour dE +2.9 [+0.8, +4.8], SSIM -0.031 [-0.040, -0.022] | verdict only: the control is not to be touched, so it is still running. Stopping it is the orchestrator's / user's call |

`colour-real` has not met the rule (its colour interval includes zero) and
runs on.

In B and C, `step_<N>/lora.safetensors` **is the EMA** of the weights (what
`Leffa(lora=...)` loads and what is evaluated); the weights before averaging
are `step_<N>/lora_raw.safetensors`. At 1.9 s/step a checkpoint lands every
~80 minutes. Both were smoke-tested for 100 steps first (`smoke-gentle`,
`smoke-real`: loss as the control's, checkpoint loads and paints the same
picture as no LoRA, as it should after 100 warmup steps).

The realistic style, as trained (`colour_aug.py`): hue within +-40 degrees,
saturation x0.8-1.25, brightness x0.85-1.1; a pale top is tinted to a pastel
half the time (tint saturation 0.08-0.35), a black one lifted to a very dark
colour half the time (strength 0.05-0.18); a top that has a colour is never
dyed. Montage looked at before launch
(`modal run -m modal_app.train_lora::show_samples --colour-aug 1
--colour-style realistic --n 24`): 24 samples, garment and worn top agree in
every one, skin / hair / trousers untouched, and every colour is one a shop
would sell (navy, aubergine, pastel pink, lilac, lime, rust).

Every checkpoint of the three runs is scored on the validation split by the
watcher (`ap-3cBCYnZx9qZKdq2P9P1KZf`, see `docs/finetune_eval.md`):

    python -m eval.ft_report --split val --noise

### Validation results so far (colour correction off, seed 1)

Baseline (no LoRA): colour dE mean 13.2, median 7.3, 16% over 20; group dE
5.0; dino_sim 0.422; SSIM 0.853; LPIPS 0.100.

Mean paired difference from the baseline, with the 95% bootstrap interval.
**Bold** = the interval excludes zero (all of those are for the worse; no
checkpoint is better than the baseline on anything so far). Seed noise alone
moves these means by at most +-0.4 dE, +-0.004 SSIM, +-0.003 LPIPS.

| checkpoint | colour dE (69) | over 20 dE | group dE | dino_sim | SSIM (100) | LPIPS (100) |
|---|---|---|---|---|---|---|
| no LoRA | 13.2 | 16% | 5.0 | 0.422 | 0.853 | 0.100 |
| `colour-aug` 3750 | **+2.8** [+0.9, +4.7] | 29% | **+1.8** [+0.5, +3.3] | -0.006 [-0.018, +0.006] | **-0.020** [-0.028, -0.014] | **+0.023** [+0.017, +0.031] |
| `colour-aug` 7500 | **+2.9** [+0.8, +4.8] | 29% | **+1.5** [+0.4, +2.9] | -0.004 [-0.019, +0.011] | **-0.031** [-0.040, -0.022] | **+0.032** [+0.023, +0.042] |
| `colour-gentle` 2500 | **+3.2** [+1.2, +5.1] | 28% | **+2.0** [+0.6, +3.7] | -0.002 [-0.012, +0.008] | **-0.021** [-0.030, -0.014] | **+0.022** [+0.015, +0.029] |
| `colour-gentle` 5000 | **+3.2** [+1.2, +5.3] | 30% | **+2.0** [+0.6, +3.9] | -0.004 [-0.015, +0.008] | **-0.021** [-0.028, -0.014] | **+0.023** [+0.016, +0.031] |
| `colour-real` 2500 | +0.4 [-0.7, +1.4] | 17% | **+0.9** [+0.0, +2.0] | -0.001 [-0.010, +0.009] | **-0.013** [-0.019, -0.008] | **+0.014** [+0.008, +0.021] |
| `colour-real` 5000 | +1.2 [-0.2, +2.5] | 23% | **+0.9** [+0.1, +2.0] | -0.002 [-0.013, +0.009] | **-0.014** [-0.020, -0.009] | **+0.016** [+0.010, +0.022] |

Later checkpoints: `python -m eval.ft_report --split val` (as of 18:00 EST the
table above is everything scored).

What this says so far:

- **Not "too early".** The control at 7500 steps (2.6 epochs) has the same
  colour error as at 3750 and is further from the real photos (SSIM -0.031).
- **Not the optimiser.** `colour-gentle` - a third of the learning rate, a
  quarter of the rank, EMA weights, and only 2500 steps - is as bad as the
  control's first checkpoint on every metric. The damage arrives early and
  does not depend on how hard the model is pushed.
- **The full-circle recolouring is most of it.** With realistic recolouring
  the colour error is near the baseline's (+0.4 at 2500 steps, inside the
  noise; +1.2 at 5000, with 18 pairs visibly worse and 3 better) - but it
  is not *better* than the baseline, it is drifting the wrong way, and SSIM
  / LPIPS are worse.
- By eye (`eval/results/_finetune/val/sheet_round1_first.jpg`, pairs 148,
  154, 121, 169, 134): all three adapters turn the yellow panel of #169
  green; the full-circle ones paint white tees beige (#154, #121, sleeves of
  #169) and a navy print bright blue (#148); `colour-real` keeps white white
  and navy navy. The shifts are the same direction in every adapter, which
  points at something systematic rather than at noise.

Not yet explained, and what would settle it (round 2 candidates):

1. *Does the training loop itself pull the model away from stock Leffa?*
   Every adapter so far, whatever its augmentation, loses SSIM, and so did
   `mask-aug`. There has never been a run with **no augmentation**. A plain
   run (B's settings, `--colour-aug 0`, 2500 steps: ~40 min on an H100, ~$4
   with its evaluation) says whether our loss / data path differs from what
   Leffa was trained with. If plain training also loses SSIM, no augmentation
   can win until that is fixed.
2. *Is the unconditional half of guidance being retrained on recoloured
   people?* For 10% of samples the garment is dropped; when that sample is
   also recoloured, the model is taught that without a garment the top can be
   any colour. At inference the result is pushed 2.5x away from that
   prediction, so a changed "no garment" prediction shifts every colour the
   same way - which is what the sheets show. Test: never recolour a sample
   whose garment is dropped (or drop nothing: the adapter does not need to
   relearn the unconditional branch).


### Spend

Modal list prices (modal.com/pricing, 29 Nov): L40S $0.000542/s = $1.95/h,
H100 $0.001097/s = $3.95/h, plus $0.047 per core-hour and $0.008 per
GiB-hour. A training container (8 cores, 24 GB) is $2.52/h on an L40S and
$4.52/h on an H100; an evaluation container (L40S, 4 cores, 24 GB) $2.34/h.
Estimates from run times, not from the bill.

| item | estimate |
|---|---|
| `colour-aug`, 8 h on an L40S | $20 |
| `colour-gentle`: 0.8 h L40S + 1.4 h H100, stopped early at step 6750 | $9 |
| `colour-real`: 0.8 h L40S + 3.7 h H100 | $19 |
| evaluation so far (18:00): baseline, seed noise, smoke tests, 6 checkpoints | $9 |
| evaluation still to come: `colour-aug` x2, `colour-real` x4, at $0.90 | $5 |
| **round 1 total, if nothing else is stopped** | **$62** of $120 |

Spent by 18:00 EST: about $41 (`colour-aug` $13, `colour-gentle` $9,
`colour-real` $10, evaluation $9).

The H100 costs 1.8x as much per hour and runs 1.94x as fast, so the move
changed the finish time (20:10 instead of 23:40), not the bill. Stopping
`colour-gentle` early saved about $10 of training and $3.60 of evaluation.
Stopping the control at 18:00 would save about $7 of training and $1.80 of
evaluation.

A validation evaluation is 169 try-ons at ~7.5 s: ~23 minutes, ~$0.90. The
test verdict (300 pairs + 200 unpaired, two arms, colour correction off and
on) will be about $10.

## Watching a run

    modal app list                                   # the detached app: wardrobe-leffa-lora
    modal app logs <app id>                          # step / loss lines so far
    modal volume ls tryon-weights leffa/lora/colour-aug
    modal volume get tryon-weights leffa/lora/colour-aug/log.jsonl - | tail
    modal app stop <app id> --yes                    # stop it; checkpoints so far stay

`log.jsonl` has the training loss every 25 steps and, at each checkpoint,
`val_colour` / `val_plain`: the noise-prediction error inside the mask on 32
fixed test people, with the pair recoloured and as shot.

A run restarted under the same `--name` resumes from `resume.pt`. For a fresh
run use a new name (or delete `leffa/lora/<name>/` first).

## Evaluating a checkpoint

The protocol used from round 1 on is `docs/finetune_eval.md`
(`eval/ft_eval.py`, fixed validation and test splits, paired statistics).
`eval/lora_eval.py` below is the earlier, quicker look on the first N pairs.

    python -m eval.lora_eval --lora "" --n 30                       # no-LoRA baseline, once
    python -m eval.lora_eval --lora colour-aug/step_3750 --n 30
    python -m eval.lora_eval --lora colour-aug --n 100              # the latest checkpoint

Each prints the run against the no-LoRA baseline on the same pairs:
Fashionpedia colour delta E (median, mean, share over 20) - the thing the run
should improve - and VITON-HD paired SSIM / LPIPS - which should not get
worse. Sheets to look at are in `eval/results/<name>_fashionpedia/` and
`eval/results/<name>_viton/`.

`lora_eval` passes `extend=0`. `Leffa.run` grows the mask below the hips by
default whenever a LoRA is set (`LORA_EXTEND`, meant for `mask-aug`);
`colour-aug` was trained on unextended masks, so anything else that calls it -
`street_eval.py`, the `modal run modal_app/leffa_app.py --lora` entry point,
the web endpoint - would currently run it with the wrong mask.

## The colour augmentation, and what to look for in it

    modal run -m modal_app.train_lora::show_samples --colour-aug 1 --out samples.jpg

Per sample: garment photo, target photo, target with the mask tinted, target
as shot. Garment and target must show the same new colour; skin, hair,
trousers and background must be untouched; no rim of the old colour around
the top.

Known imperfections, all from the dataset's parse maps: skin or backdrop
that is labelled "top" well inside the region (a patch of chest in a V-neck,
the gap between an arm and the body) is recoloured with it, and so is the top
of a waistband now and then. The matte only repairs the outer ~7 px.
