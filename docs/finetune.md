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
| `colour-aug` | paired colour augmentation on 60% of samples, no mask change | 15,000 (~5 epochs), 8 h on an L40S | to be evaluated |

`colour-aug`: rank 64, lr 1e-4 constant, batch 4, AdamW, seed 0. Checkpoints
at steps 3750, 7500, 11250 and the last step (15000, or a little less if the
8-hour limit comes first).

    modal run --detach -m modal_app.train_lora::main --name colour-aug --spawn \
        --steps 15000 --rank 64 --colour-aug 0.6 --save-every 3750 --max-hours 8

`--spawn` matters: without it the local process waits for the run, and killing
that process cancels the run even under `--detach` (this ended the first
launch of `colour-aug` after 100 steps).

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
