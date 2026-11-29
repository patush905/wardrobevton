"""
Turn a leffa_eval run into a clickable rating page.

    python -m eval.rating_page                      # eval/results/leffa_eval/rate.html
    python -m eval.rating_page --name lora_mask_aug --baseline leffa_eval
    python -m eval.rating_page --name fashionpedia_eval --dataset fashionpedia
    open eval/results/lora_mask_aug/rate.html

One card per pair (person | shirt | result) with OK / Fail buttons and
failure tags. Ratings save in the browser as you go; "Download CSV" exports
them in the same columns as ratings.csv. With --baseline each card also shows
that run's result and the verdict it was given, so a change to the pipeline
can be judged pair by pair. Images are referenced in place, so the page has
to stay in the results folder.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RESULTS = Path("eval/results")
TAGS = ["shape/length", "text/logo", "pattern", "color", "neckline", "sleeves", "arms/hands", "artifacts", "other"]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Leffa Ratings</title>
<style>
  :root { --bg:#f6f6f4; --card:#fff; --ink:#1b1b1b; --muted:#6b6b6b; --line:#e3e3e0;
          --ok:#1f8a4c; --ok-bg:#e6f4ec; --bad:#c23b2e; --bad-bg:#fbe9e7; --accent:#2d5bd7; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#141414; --card:#1e1e1e; --ink:#ececec; --muted:#9a9a9a; --line:#333;
            --ok:#4cc27e; --ok-bg:#16301f; --bad:#ef6b5e; --bad-bg:#3a1c19; --accent:#7d9cff; }
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui, -apple-system, sans-serif; }
  header { position:sticky; top:0; z-index:5; background:var(--card); border-bottom:1px solid var(--line);
           padding:10px 16px; display:flex; flex-wrap:wrap; gap:12px 20px; align-items:center; }
  h1 { font-size:16px; margin:0; }
  .stat b { font-size:18px; font-variant-numeric:tabular-nums; }
  .stat { color:var(--muted); }
  .acc b { color:var(--ok); }
  .bar { flex:1 1 160px; height:6px; background:var(--line); border-radius:3px; overflow:hidden; }
  .bar i { display:block; height:100%; background:var(--accent); width:0; }
  .tools { display:flex; gap:8px; flex-wrap:wrap; }
  button, select { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink);
                   border-radius:6px; padding:5px 10px; cursor:pointer; }
  main { padding:16px; display:grid; gap:14px; grid-template-columns:repeat(auto-fill, minmax(360px, 1fr)); }
  .card { background:var(--card); border:2px solid var(--line); border-radius:10px; padding:10px; }
  .card.ok { border-color:var(--ok); } .card.bad { border-color:var(--bad); }
  .top { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; }
  .num { font-weight:700; font-size:15px; } .ids { color:var(--muted); font-size:12px; }
  .imgs { display:grid; grid-template-columns:repeat(var(--cols, 3), 1fr); gap:4px; }
  .was { font-size:12px; margin:6px 0 0; color:var(--muted); }
  .was b.n { color:var(--bad); } .was b.y { color:var(--ok); }
  .imgs figure { margin:0; } .imgs figcaption { font-size:11px; color:var(--muted); text-align:center; }
  .imgs img { width:100%; aspect-ratio:3/4; object-fit:cover; border-radius:4px; background:var(--line); cursor:zoom-in; }
  .verdict { display:grid; grid-template-columns:1fr 1fr; gap:6px; margin:8px 0 6px; }
  .verdict button { padding:7px; font-weight:600; }
  .card.ok .v-ok { background:var(--ok-bg); border-color:var(--ok); color:var(--ok); }
  .card.bad .v-bad { background:var(--bad-bg); border-color:var(--bad); color:var(--bad); }
  .tags { display:none; flex-wrap:wrap; gap:4px; margin-bottom:6px; }
  .card.bad .tags { display:flex; }
  .tags button { font-size:12px; padding:2px 8px; border-radius:12px; }
  .tags button.on { background:var(--bad-bg); border-color:var(--bad); color:var(--bad); }
  .notes { width:100%; font:inherit; font-size:12px; padding:5px 7px; border:1px solid var(--line);
           border-radius:6px; background:transparent; color:var(--ink); }
  .hint { color:var(--muted); font-size:12px; }
  #zoom { position:fixed; inset:0; background:rgba(0,0,0,.85); display:none; align-items:center;
          justify-content:center; z-index:10; cursor:zoom-out; padding:16px; }
  #zoom img { max-width:100%; max-height:100%; }
  @media (max-width:420px) { main { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>Leffa ratings</h1>
  <span class="stat">rated <b id="rated">0</b>/<span id="total"></span></span>
  <span class="stat">ok <b id="okc">0</b></span>
  <span class="stat">fail <b id="badc">0</b></span>
  <span class="stat acc">accuracy <b id="acc">–</b></span>
  <div class="bar"><i id="prog"></i></div>
  <div class="tools">
    <select id="filter">
      <option value="all">Show all</option><option value="unrated">Unrated</option>
      <option value="ok">OK</option><option value="bad">Failed</option>__WASFAIL__
    </select>
    <button id="csv">Download CSV</button>
    <button id="reset">Clear all</button>
  </div>
  <span class="hint">Click any image to zoom. Ratings save in this browser.</span>
</header>
<main id="grid" style="--cols:__COLS__"></main>
<div id="zoom"><img alt=""></div>
<script>
const PAIRS = __PAIRS__;
const TAGS = __TAGS__;
const KEY = "leffa-ratings-" + __NAME__;
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
for (const p of PAIRS) {  // seed from ratings.csv when the browser has nothing yet
  if (!state[p.n] && (p.ok || p.failure || p.notes)) {
    state[p.n] = { ok: p.ok, tags: p.failure ? p.failure.split(";").filter(Boolean) : [], notes: p.notes };
  }
}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
const get = n => state[n] || (state[n] = { ok: "", tags: [], notes: "" });

const grid = document.getElementById("grid");
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;" }[c]));
grid.innerHTML = PAIRS.map(p => `
  <section class="card" data-n="${p.n}" data-was="${p.was ? esc(p.was.ok) : ''}">
    <div class="top"><span class="num">#${p.n}</span><span class="ids">${esc(p.person)} + ${esc(p.cloth)}</span></div>
    <div class="imgs">
      <figure><img loading="lazy" src="${esc(p.personSrc)}" alt="person"><figcaption>person</figcaption></figure>
      <figure><img loading="lazy" src="${esc(p.clothSrc)}" alt="shirt"><figcaption>shirt</figcaption></figure>
      ${p.beforeSrc ? `<figure><img loading="lazy" src="${esc(p.beforeSrc)}" alt="before"><figcaption>before</figcaption></figure>` : ""}
      <figure><img loading="lazy" src="${esc(p.resultSrc)}" alt="result"><figcaption>${p.beforeSrc ? "now" : "result"}</figcaption></figure>
    </div>
    ${p.was ? `<p class="was">before: <b class="${esc(p.was.ok)}">${p.was.ok === "y" ? "✓ OK" : "✗ Fail"}</b> ${esc([p.was.failure, p.was.notes].filter(Boolean).join(" - "))}</p>` : ""}
    <div class="verdict"><button class="v-ok">✓ OK</button><button class="v-bad">✗ Fail</button></div>
    <div class="tags">${TAGS.map(t => `<button data-tag="${esc(t)}">${esc(t)}</button>`).join("")}</div>
    <input class="notes" placeholder="notes (optional)">
  </section>`).join("");

function paint(card) {
  const r = get(card.dataset.n);
  card.classList.toggle("ok", r.ok === "y");
  card.classList.toggle("bad", r.ok === "n");
  card.querySelectorAll(".tags button").forEach(b => b.classList.toggle("on", r.tags.includes(b.dataset.tag)));
  card.querySelector(".notes").value = r.notes || "";
}
function tally() {
  const vals = PAIRS.map(p => (state[p.n] || {}).ok);
  const ok = vals.filter(v => v === "y").length, bad = vals.filter(v => v === "n").length;
  document.getElementById("total").textContent = PAIRS.length;
  document.getElementById("rated").textContent = ok + bad;
  document.getElementById("okc").textContent = ok;
  document.getElementById("badc").textContent = bad;
  document.getElementById("acc").textContent = ok + bad ? (100 * ok / (ok + bad)).toFixed(1) + "%" : "–";
  document.getElementById("prog").style.width = (100 * (ok + bad) / PAIRS.length) + "%";
  applyFilter();
}
function applyFilter() {
  const f = document.getElementById("filter").value;
  grid.querySelectorAll(".card").forEach(c => {
    const v = (state[c.dataset.n] || {}).ok || "";
    c.hidden = !(f === "all" || (f === "unrated" && !v) || (f === "ok" && v === "y") || (f === "bad" && v === "n")
      || (f === "wasfail" && c.dataset.was === "n"));
  });
}

grid.addEventListener("click", e => {
  const card = e.target.closest(".card"); if (!card) return;
  const r = get(card.dataset.n);
  if (e.target.tagName === "IMG") { openZoom(e.target.src); return; }
  if (e.target.closest(".v-ok")) { r.ok = r.ok === "y" ? "" : "y"; r.tags = []; }
  else if (e.target.closest(".v-bad")) r.ok = r.ok === "n" ? "" : "n";
  else if (e.target.dataset.tag) {
    const t = e.target.dataset.tag;
    r.tags = r.tags.includes(t) ? r.tags.filter(x => x !== t) : [...r.tags, t];
  } else return;
  save(); paint(card); tally();
});
grid.addEventListener("input", e => {
  if (!e.target.classList.contains("notes")) return;
  get(e.target.closest(".card").dataset.n).notes = e.target.value; save();
});
document.getElementById("filter").addEventListener("change", applyFilter);

const zoom = document.getElementById("zoom");
function openZoom(src) { zoom.querySelector("img").src = src; zoom.style.display = "flex"; }
zoom.addEventListener("click", () => zoom.style.display = "none");
document.addEventListener("keydown", e => { if (e.key === "Escape") zoom.style.display = "none"; });

document.getElementById("csv").addEventListener("click", () => {
  const q = s => `"${String(s || "").replace(/"/g, '""')}"`;
  const rows = [["n", "person", "cloth", "ok", "failure", "notes"].join(",")];
  for (const p of PAIRS) {
    const r = state[p.n] || {};
    rows.push([p.n, q(p.person), q(p.cloth), r.ok || "", q((r.tags || []).join(";")), q(r.notes)].join(","));
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], { type: "text/csv" }));
  a.download = "ratings.csv"; a.click();
});
document.getElementById("reset").addEventListener("click", () => {
  if (!document.getElementById("reset").dataset.armed) {
    const b = document.getElementById("reset"); b.dataset.armed = 1; b.textContent = "Click again to clear";
    setTimeout(() => { delete b.dataset.armed; b.textContent = "Clear all"; }, 3000); return;
  }
  state = {}; save(); grid.querySelectorAll(".card").forEach(paint); tally();
  const b = document.getElementById("reset"); delete b.dataset.armed; b.textContent = "Clear all";
});

grid.querySelectorAll(".card").forEach(paint); tally();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the rating page for a leffa_eval run.")
    parser.add_argument("--name", default="leffa_eval", help="run to rate: eval/results/<name>/")
    parser.add_argument("--baseline", default="", help="earlier run to show next to it")
    parser.add_argument("--dataset", default="",
                        help="for an eval/street_eval.py run: fashionpedia or street (its inputs and file names)")
    args = parser.parse_args(argv)
    # leffa_eval: _inputs/{image,cloth}/, result unpaired.png. street_eval:
    # _inputs/<dataset>/{person,cloth}/, result result.png.
    person_dir, cloth_dir, result_png = (
        (f"_inputs/{args.dataset}/person", f"_inputs/{args.dataset}/cloth", "result.png") if args.dataset
        else ("_inputs/image", "_inputs/cloth", "unpaired.png"))
    out = RESULTS / args.name

    with (out / "ratings.csv").open() as f:
        rows = list(csv.DictReader(f))
    before = {}
    if args.baseline:
        with (RESULTS / args.baseline / "ratings.csv").open() as f:
            before = {(r["person"], r["cloth"]): r for r in csv.DictReader(f)}

    pairs = []
    for r in rows:
        folder = f"{Path(r['person']).stem}__{Path(r['cloth']).stem}"
        was = before.get((r["person"], r["cloth"]))
        pairs.append({
            "n": int(r["n"]),
            "person": r["person"],
            "cloth": r["cloth"],
            "ok": r.get("ok", ""),
            "failure": r.get("failure", ""),
            "notes": r.get("notes", ""),
            "personSrc": f"../{person_dir}/{r['person']}",
            "clothSrc": f"../{cloth_dir}/{r['cloth']}",
            "resultSrc": f"{folder}/{result_png}",
            "beforeSrc": f"../{args.baseline}/{folder}/{result_png}" if args.baseline else "",
            "was": {k: was.get(k, "") for k in ("ok", "failure", "notes")} if was and was.get("ok") else None,
        })

    html = (
        PAGE.replace("__PAIRS__", json.dumps(pairs))
        .replace("__TAGS__", json.dumps(TAGS))
        .replace("__NAME__", json.dumps(args.name))
        .replace("__COLS__", "4" if args.baseline else "3")
        .replace("__WASFAIL__", '<option value="wasfail">Failed before</option>' if before else "")
    )
    (out / "rate.html").write_text(html)
    print(f"wrote {out / 'rate.html'} ({len(pairs)} pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
