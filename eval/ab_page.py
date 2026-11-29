"""
Blind A/B page for two arms of the fine-tune evaluation, and its scoring.

    python -m eval.ft_report --split test --images base colour-real__step_10000
    python -m eval.ab_page --split test --a base --b colour-real__step_10000
    open eval/results/_finetune/test/ab_base_vs_colour-real__step_10000/ab.html
    # rate, press "Download CSV", then:
    python -m eval.ab_page --score ~/Downloads/ab_choices.csv \\
        --key eval/results/_finetune/test/ab_base_vs_colour-real__step_10000/ab_key.json

One card per pair: person | garment | two results. Which arm is on the left is
random per pair, the cards are in random order, and the images are copied to
names that say nothing (img/017_1.jpg), so neither the page nor its source
shows which arm is which; that mapping is in ab_key.json, which the rater has
no reason to open. Choices (Left / Same / Right, keys 1 / 2 / 3) save in the
browser as you go.

The folder is self-contained (ab.html + img/): it can be zipped and sent.
Any two folders with <kind>/<n>.jpg results work: --a-dir / --b-dir / --inputs.

--score prints B's win rate over the pairs where a side was picked, with a
Wilson 95% interval and a two-sided sign test, the same per kind, and the
arm behind every choice (also written next to the key as ab_scored.csv).
"B wins" = the interval's lower end is above 50% and the sign test gives p < 0.05.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from pathlib import Path

LOCAL = Path("eval/results/_finetune")
KIND_NAMES = {"fp": "everyday photo", "viton": "studio, own top", "vitonu": "studio, new top"}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which result is better?</title>
<style>
  :root { --bg:#f6f6f4; --card:#fff; --ink:#1b1b1b; --muted:#6b6b6b; --line:#e3e3e0;
          --pick:#2d5bd7; --pick-bg:#e8eefc; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#141414; --card:#1e1e1e; --ink:#ececec; --muted:#9a9a9a; --line:#333;
            --pick:#7d9cff; --pick-bg:#1c2540; }
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui, -apple-system, sans-serif; }
  header { position:sticky; top:0; z-index:5; background:var(--card); border-bottom:1px solid var(--line);
           padding:10px 16px; display:flex; flex-wrap:wrap; gap:12px 20px; align-items:center; }
  h1 { font-size:16px; margin:0; }
  .stat { color:var(--muted); } .stat b { font-size:18px; color:var(--ink); font-variant-numeric:tabular-nums; }
  .bar { flex:1 1 160px; height:6px; background:var(--line); border-radius:3px; overflow:hidden; }
  .bar i { display:block; height:100%; background:var(--pick); width:0; }
  .tools { display:flex; gap:8px; flex-wrap:wrap; }
  button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink);
           border-radius:6px; padding:5px 10px; cursor:pointer; }
  .intro { max-width:1100px; margin:14px auto 0; padding:0 16px; color:var(--muted); }
  main { max-width:1100px; margin:0 auto; padding:16px; display:grid; gap:14px; }
  .card { background:var(--card); border:2px solid var(--line); border-radius:10px; padding:10px; }
  .card.done { border-color:var(--pick); } .card.current { box-shadow:0 0 0 3px var(--pick-bg); }
  .top { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; }
  .num { font-weight:700; font-size:15px; } .kind { color:var(--muted); font-size:12px; }
  .imgs { display:grid; grid-template-columns:repeat(4, 1fr); gap:6px; }
  .imgs figure { margin:0; } .imgs figcaption { font-size:12px; color:var(--muted); text-align:center; padding-top:2px; }
  .imgs img { width:100%; aspect-ratio:3/4; object-fit:contain; border-radius:4px; background:var(--line); cursor:zoom-in; }
  .pick { display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:6px; margin-top:8px; }
  .pick span { grid-column:1 / 3; align-self:center; color:var(--muted); font-size:12px; }
  .pick .row { grid-column:3 / 5; display:grid; grid-template-columns:1fr 1fr 1fr; gap:6px; }
  .pick button { padding:8px; font-weight:600; }
  .pick button.on { background:var(--pick-bg); border-color:var(--pick); color:var(--pick); }
  #zoom { position:fixed; inset:0; background:rgba(0,0,0,.9); display:none; align-items:center;
          justify-content:center; z-index:10; cursor:zoom-out; padding:12px; gap:12px; }
  #zoom img { max-width:49%; max-height:100%; }
  @media (max-width:640px) { .imgs { grid-template-columns:repeat(2, 1fr); } .pick { display:block; }
                             .pick span { display:block; margin-bottom:6px; } }
</style>
</head>
<body>
<header>
  <h1>Which result is better?</h1>
  <span class="stat"><b id="n">0</b> / __TOTAL__ rated</span>
  <div class="bar"><i id="bar"></i></div>
  <div class="tools">
    <button id="next">Next unrated</button>
    <button id="csv">Download CSV</button>
    <button id="reset">Clear all</button>
  </div>
</header>
<p class="intro">Each card: the person, the garment, and two try-on results from two versions of the model
(sides are shuffled). Pick the result that is the better try-on of <i>that garment</i> - colour, print,
shape, and no damage to the person - or Same if you cannot choose. Keys: 1 = Left, 2 = Same, 3 = Right
(then it moves on). Click an image to see the two results large. Your choices are saved in this browser.</p>
<main id="cards"></main>
<div id="zoom"><img id="z1"><img id="z2"></div>
<script>
const PAIRS = __PAIRS__;
const KEY = "ab:__PAGE_ID__";
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
const cards = document.getElementById("cards");
let current = 0;

function render() {
  cards.innerHTML = "";
  PAIRS.forEach((p, i) => {
    const c = document.createElement("section");
    c.className = "card" + (state[p.id] ? " done" : "") + (i === current ? " current" : "");
    c.id = "c" + i;
    const fig = (src, cap) => `<figure><img loading="lazy" src="img/${src}" alt="${cap}"><figcaption>${cap}</figcaption></figure>`;
    c.innerHTML = `<div class="top"><span class="num">${i + 1}</span><span class="kind">${p.kind}</span></div>
      <div class="imgs">${fig(p.id + "_p.jpg", "person")}${fig(p.id + "_g.jpg", "garment")}${fig(p.id + "_1.jpg", "Left")}${fig(p.id + "_2.jpg", "Right")}</div>
      <div class="pick"><span>Which is the better try-on?</span><div class="row">
        ${["left", "same", "right"].map(v => `<button data-v="${v}" class="${state[p.id] === v ? "on" : ""}">${v[0].toUpperCase() + v.slice(1)}</button>`).join("")}
      </div></div>`;
    c.querySelectorAll(".pick button").forEach(b => b.onclick = () => choose(i, b.dataset.v, false));
    c.querySelectorAll(".imgs img").forEach(img => img.onclick = () => zoom(p, img));
    c.onmouseenter = () => { current = i; mark(); };
    cards.appendChild(c);
  });
  count();
}
function mark() {
  document.querySelectorAll(".card").forEach((c, i) => c.classList.toggle("current", i === current));
}
function count() {
  const n = PAIRS.filter(p => state[p.id]).length;
  document.getElementById("n").textContent = n;
  document.getElementById("bar").style.width = (100 * n / PAIRS.length) + "%";
}
function choose(i, v, advance) {
  const p = PAIRS[i], c = document.getElementById("c" + i);
  state[p.id] = v; save();
  c.classList.add("done");
  c.querySelectorAll(".pick button").forEach(b => b.classList.toggle("on", b.dataset.v === v));
  count();
  if (advance) go(i + 1);
}
function go(i) {
  current = Math.max(0, Math.min(PAIRS.length - 1, i)); mark();
  document.getElementById("c" + current).scrollIntoView({ behavior: "smooth", block: "center" });
}
function zoom(p, img) {
  const z = document.getElementById("zoom");
  const single = !/_[12]\\.jpg$/.test(img.getAttribute("src"));
  document.getElementById("z1").src = single ? img.src : "img/" + p.id + "_1.jpg";
  document.getElementById("z2").src = single ? "" : "img/" + p.id + "_2.jpg";
  document.getElementById("z2").style.display = single ? "none" : "";
  z.style.display = "flex";
}
document.getElementById("zoom").onclick = e => { e.currentTarget.style.display = "none"; };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.metaKey || e.ctrlKey) return;
  const v = { "1": "left", "2": "same", "3": "right" }[e.key];
  if (v) choose(current, v, true);
  else if (e.key === "ArrowDown" || e.key === "j") go(current + 1);
  else if (e.key === "ArrowUp" || e.key === "k") go(current - 1);
  else if (e.key === "Escape") document.getElementById("zoom").style.display = "none";
  else return;
  e.preventDefault();
});
document.getElementById("next").onclick = () => {
  const i = PAIRS.findIndex(p => !state[p.id]);
  if (i >= 0) go(i);
};
document.getElementById("reset").onclick = () => {
  if (confirm("Clear every choice on this page?")) { state = {}; save(); render(); }
};
document.getElementById("csv").onclick = () => {
  const lines = ["page,id,choice"].concat(PAIRS.map(p => `__PAGE_ID__,${p.id},${state[p.id] || ""}`));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], { type: "text/csv" }));
  a.download = "ab_choices.csv";
  a.click();
};
render();
</script>
</body>
</html>
"""


def build(a_dir: Path, b_dir: Path, inputs: Path, out: Path, kinds: list[str], names: tuple[str, str], seed: int) -> int:
    pairs = []
    for kind in kinds:
        both = {p.stem for p in (a_dir / kind).glob("*.jpg")} & {p.stem for p in (b_dir / kind).glob("*.jpg")}
        pairs += [(kind, n) for n in sorted(both, key=lambda s: int(s) if s.isdigit() else 0)]
    if not pairs:
        raise SystemExit(f"no pairs in both {a_dir} and {b_dir} for {kinds}: python -m eval.ft_report --images ... first")
    rng = random.Random(seed)
    rng.shuffle(pairs)
    if out.exists():
        shutil.rmtree(out)
    (out / "img").mkdir(parents=True)
    key, cards = [], []
    for i, (kind, n) in enumerate(pairs, 1):
        pid = f"{i:03d}"
        b_left = rng.random() < 0.5
        left, right = (b_dir, a_dir) if b_left else (a_dir, b_dir)
        shutil.copy(left / kind / f"{n}.jpg", out / "img" / f"{pid}_1.jpg")
        shutil.copy(right / kind / f"{n}.jpg", out / "img" / f"{pid}_2.jpg")
        # Inputs are saved per kind; the unpaired set shares the paired set's people.
        src_kind = kind if (inputs / kind / f"{n}_person.jpg").exists() else "viton"
        shutil.copy(inputs / src_kind / f"{n}_person.jpg", out / "img" / f"{pid}_p.jpg")
        shutil.copy(inputs / kind / f"{n}_cloth.jpg", out / "img" / f"{pid}_g.jpg")
        key.append({"id": pid, "kind": kind, "n": n, "left": "b" if b_left else "a"})
        cards.append({"id": pid, "kind": KIND_NAMES.get(kind, kind)})
    page_id = f"{out.name}-{seed}"
    (out / "ab_key.json").write_text(json.dumps({"page": page_id, "a": names[0], "b": names[1], "pairs": key}, indent=1))
    (out / "ab.html").write_text(
        PAGE.replace("__PAIRS__", json.dumps(cards)).replace("__TOTAL__", str(len(cards))).replace("__PAGE_ID__", page_id)
    )
    return len(cards)


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def sign_p(wins: int, n: int) -> float:
    """Two-sided exact binomial test against 50%."""
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def score(choices: Path, key_path: Path) -> dict:
    key = json.loads(key_path.read_text())
    sides = {p["id"]: p for p in key["pairs"]}
    with choices.open() as f:
        picked = {r["id"].zfill(3): r["choice"].strip().lower() for r in csv.DictReader(f)
                  if r.get("page", key["page"]) == key["page"]}
    if not picked:
        raise SystemExit(f"{choices} has no rows for page {key['page']}: is it the CSV of this page?")
    rows = []
    for pid, p in sides.items():
        choice = picked.get(pid, "")
        winner = "" if not choice else "same" if choice == "same" else (
            "b" if (choice == "left") == (p["left"] == "b") else "a")
        rows.append({**p, "choice": choice, "winner": winner})
    with (key_path.parent / "ab_scored.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "n", "left_arm", "choice", "winner", "winner_name"])
        for r in rows:
            w.writerow([r["id"], r["kind"], r["n"], key[r["left"]], r["choice"], r["winner"],
                        key.get(r["winner"], r["winner"])])

    def line(label: str, some: list[dict]) -> dict:
        b, a = sum(r["winner"] == "b" for r in some), sum(r["winner"] == "a" for r in some)
        same, blank = sum(r["winner"] == "same" for r in some), sum(not r["winner"] for r in some)
        lo, hi = wilson(b, a + b)
        rate = b / (a + b) if a + b else float("nan")
        clear = sign_p(b, a + b) < 0.05  # the exact test; Wilson is approximate for few pairs
        verdict = "B wins" if clear and lo > 0.5 else "A wins" if clear and hi < 0.5 else "no clear winner"
        print(f"  {label:18s} B {b}  A {a}  same {same}  unrated {blank}   B win rate {rate:.0%} "
              f"[{lo:.0%}, {hi:.0%}]  sign test p={sign_p(b, a + b):.3f}   {verdict}")
        return {"b": b, "a": a, "same": same, "unrated": blank, "win_rate": rate, "ci": [lo, hi],
                "sign_p": sign_p(b, a + b), "verdict": verdict}

    print(f"A = {key['a']}\nB = {key['b']}\n(win rate over the pairs where a side was picked; Wilson 95% interval)")
    out = {"a": key["a"], "b": key["b"], "all": line("all", rows)}
    for kind in dict.fromkeys(r["kind"] for r in rows):
        out[kind] = line(KIND_NAMES.get(kind, kind), [r for r in rows if r["kind"] == kind])
    print("\nper pair (kind #n: winner):")
    for r in sorted(rows, key=lambda r: (r["kind"], int(r["n"]) if str(r["n"]).isdigit() else 0)):
        print(f"  {r['kind']} #{r['n']}: {key.get(r['winner'], r['winner'] or 'unrated')}")
    print(f"\nwrote {key_path.parent / 'ab_scored.csv'}")
    (key_path.parent / "ab_result.json").write_text(json.dumps(out, indent=2))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Blind A/B page for two arms, and its scoring.")
    p.add_argument("--split", default="test")
    p.add_argument("--a", default="base", help="arm A: a tag under eval/results/_finetune/<split>/")
    p.add_argument("--b", default="", help="arm B")
    p.add_argument("--a-dir", default="", help="instead of --a: any folder with <kind>/<n>.jpg")
    p.add_argument("--b-dir", default="")
    p.add_argument("--inputs", default="", help="folder with <kind>/<n>_person.jpg and <n>_cloth.jpg")
    p.add_argument("--kinds", default="fp,vitonu", help="kinds to include, when both arms have them")
    p.add_argument("--name", default="", help="output folder name (default ab_<a>_vs_<b>)")
    p.add_argument("--seed", type=int, default=0, help="shuffles the order and the sides")
    p.add_argument("--score", default="", metavar="CSV", help="score a downloaded CSV (needs --key)")
    p.add_argument("--key", default="", help="ab_key.json of the page the CSV came from")
    args = p.parse_args(argv)

    if args.score:
        if not args.key:
            raise SystemExit("--score needs --key <folder>/ab_key.json")
        score(Path(args.score).expanduser(), Path(args.key))
        return 0
    root = LOCAL / args.split
    a_dir = Path(args.a_dir) if args.a_dir else root / args.a
    b_dir = Path(args.b_dir) if args.b_dir else root / args.b
    if not args.b and not args.b_dir:
        raise SystemExit("--b <tag> (or --b-dir) is needed")
    inputs = Path(args.inputs) if args.inputs else root / "_inputs"
    kinds = [k for k in args.kinds.split(",") if (a_dir / k).is_dir() and (b_dir / k).is_dir()]
    out = root / (args.name or f"ab_{a_dir.name}_vs_{b_dir.name}")
    n = build(a_dir, b_dir, inputs, out, kinds, (a_dir.name, b_dir.name), args.seed)
    print(f"{n} pairs -> {out / 'ab.html'}\nkey (do not open before rating): {out / 'ab_key.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
