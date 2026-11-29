"""
Writes the fixed evaluation splits for the fine-tune program (docs/finetune_eval.md).
Run once; the outputs, eval/splits/val.csv and test.csv, are committed.

    modal volume get wardrobe-street fashionpedia/pairs_top.csv eval/splits/_pairs_top.csv
    modal volume get wardrobe-data viton-hd/zalando-hd-resized/test_pairs.txt eval/splits/_test_pairs.txt
    python -m eval.make_splits

  val   Fashionpedia pairs 101-169 (69) + 100 VITON-HD test pairs
  test  Fashionpedia pairs 1-100 (100)  + 200 other VITON-HD test pairs
The VITON-HD pairs are drawn at random (SEED) from lines 101-2032 of
test_pairs.txt; lines 1-100 are the pairs every earlier eval in this repo
looked at, and stay out of both, as do pairs whose garment (own or assigned)
is one of the Fashionpedia pairs' garments. n is the pair's number in its source list
(1-based), the number eval/street_eval.py and eval/leffa_eval.py print.
For kind viton, cloth is the top test_pairs.txt assigns (the unpaired try-on);
the paired try-on uses the person's own top, which has the person's file name.
"""

import csv
import random
from pathlib import Path

SPLITS = Path("eval/splits")
SEED = 20261129


def main() -> None:
    fp = [ln.split(",") for ln in (SPLITS / "_pairs_top.csv").read_text().splitlines()[1:] if ln.strip()]
    fp = [("fp", i, p.strip(), c.strip()) for i, (_, c, p) in enumerate(fp, 1)]
    viton = [ln.split() for ln in (SPLITS / "_test_pairs.txt").read_text().splitlines() if ln.strip()]
    viton = [("viton", i, p, c) for i, (p, c) in enumerate(viton, 1)]
    # No garment in both a Fashionpedia pair and a VITON-HD pair: each garment
    # photo is evaluated in one split only.
    used = {r[3] for r in fp}
    pool = [r for r in viton[100:] if r[2] not in used and r[3] not in used]
    random.Random(SEED).shuffle(pool)
    splits = {
        "val": fp[100:] + sorted(pool[:100], key=lambda r: r[1]),
        "test": fp[:100] + sorted(pool[100:300], key=lambda r: r[1]),
    }
    for name, rows in splits.items():
        with (SPLITS / f"{name}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kind", "n", "person", "cloth"])
            w.writerows(rows)
        print(name, {k: sum(r[0] == k for r in rows) for k in ("fp", "viton")})
    people = {name: {(r[0], r[2]) for r in rows} for name, rows in splits.items()}
    print("people in both splits:", len(people["val"] & people["test"]))


if __name__ == "__main__":
    main()
