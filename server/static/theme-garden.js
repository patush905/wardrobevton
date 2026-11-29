/*
  Theme "Garden": every garment hangs from a washing line in an English back garden.

  Interface used by catalog.js (see applyTheme there):
    render(root, ctx)   draw everything into root
    mark(root, id)      the selected garment changed
    badge(root, g)      a garment's try-on count changed
    find(root, id)      the element to focus
    destroy()           the theme was switched off

  Layout choices
  - Newest garment first, at the left end of the top line (the API order), so a new
    upload appears right where the eye starts.
  - A line holds at most ROW_MAX garments. More than that continues on a second line
    below (then a third...). Each line is its own scroll container, so a phone still
    swipes sideways along a line, but nothing scrolls "forever" and the whole
    wardrobe stays a short page you can skim.
  - Rows alternate brick wall / hedge / fence behind the line.
  - Category filter: little wooden signs stuck in the grass under the last line.

  All art is inline SVG. Strokes are hand-placed with a little irregularity and a
  feTurbulence + feDisplacementMap filter roughens the big static shapes (never the
  swaying garments, so animation stays cheap).
*/
import { h } from "/static/common.js";

const ROW_MAX = 8;
const INK = "#4a3d2c";
const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
const KINDS = [["all", "All"], ["upper_body", "Tops"], ["lower_body", "Bottoms"], ["dresses", "Dresses"]];

let host = null;
let teardown = [];   // listeners and observers of the current render
let popTimer = 0;
let popWatch = null;

const plural = (n) => `${n} ${n === 1 ? "try-on" : "try-ons"}`;
const svg = (markup) => {
  const t = document.createElement("template");
  t.innerHTML = markup.trim();
  return t.content.firstElementChild;
};

// A tiny seeded random, so the "hand-drawn" wobble is the same on every render.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Short diagonal pencil strokes filling a box: cross-hatching.
function hatch(x0, y0, x1, y1, gap, seed) {
  const r = rng(seed);
  let d = "";
  for (let y = y0; y < y1; y += gap) {
    const x = x0 + r() * 3;
    d += `M${x.toFixed(1)} ${(y + 7 + r() * 2).toFixed(1)}L${(x1 - r() * 4).toFixed(1)} ${(y + r() * 2).toFixed(1)}`;
  }
  return d;
}

// --- Art ---------------------------------------------------------------------

const DEFS = `<svg class="g-defs" width="0" height="0" aria-hidden="true" focusable="false"><defs>
<filter id="g-rough" x="-3%" y="-3%" width="106%" height="106%"><feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="2" seed="7" result="n"/><feDisplacementMap in="SourceGraphic" in2="n" scale="3.4" xChannelSelector="R" yChannelSelector="G"/></filter>
<symbol id="g-peg" viewBox="0 0 18 40">
  <path d="M3.6 2.4Q9 .4 14.4 2.4L13.8 22Q13 24.4 9.4 24.8Q5 24.4 4.2 22Z" fill="#dcbc84" stroke="#5b4326" stroke-width="1.3" stroke-linejoin="round"/>
  <path d="M4.2 22L5 37Q9 39.6 13 37L13.8 22" fill="#d0aa6c" stroke="#5b4326" stroke-width="1.3" stroke-linejoin="round"/>
  <path d="M9.2 19V37.4M6 6.5l3.4-1M6.4 10.5l4.6-1.4M11 14.5l2.4-.6" fill="none" stroke="#5b4326" stroke-width=".9" stroke-linecap="round"/>
  <circle cx="9" cy="14.2" r="1.7" fill="none" stroke="#5b4326" stroke-width=".9"/>
</symbol>
<symbol id="g-leaf" viewBox="0 0 24 14"><path d="M1 8Q8 -2 23 6Q12 16 1 8Z" fill="#a9c07c" stroke="#566d34" stroke-width="1.1" stroke-linejoin="round"/><path d="M2 8Q12 6 21 6" fill="none" stroke="#566d34" stroke-width=".9"/></symbol>
<symbol id="g-cloud" viewBox="0 0 140 60"><path d="M12 50Q-4 44 8 34Q6 20 24 22Q30 6 52 12Q66-2 86 12Q108 6 112 26Q134 26 128 42Q130 52 114 50Z" fill="#fff" fill-opacity=".8" stroke="#8795a0" stroke-width="1.3" stroke-linejoin="round"/><path d="M26 42Q58 48 100 41M40 34Q52 36 66 33" fill="none" stroke="#8795a0" stroke-width=".9" stroke-linecap="round"/></symbol>
<pattern id="g-brick" width="52" height="30" patternUnits="userSpaceOnUse">
  <rect width="52" height="30" fill="#e6cdb3"/>
  <path d="M0 .6H52M0 15.4H52M0 30H52M26 .6V15.4M0 15.4V30M52 15.4V30" fill="none" stroke="#9b7a62" stroke-width="1.3"/>
  <path d="M5 6l9-1M32 8l10-1M10 22l8-1M37 23l9-1M30 20l5 0" fill="none" stroke="#b69078" stroke-width=".8" stroke-linecap="round"/>
</pattern>
<pattern id="g-hedge" width="64" height="150" patternUnits="userSpaceOnUse">
  <path d="M0 40Q8 14 24 22Q34 6 46 20Q60 16 64 40V150H0Z" fill="#a8bd82"/>
  <path d="M0 40Q8 14 24 22Q34 6 46 20Q60 16 64 40" fill="none" stroke="#56703a" stroke-width="1.4" stroke-linecap="round"/>
  <path d="M10 60l5-5M22 52l5-6M36 58l5-5M48 50l5-6M8 82l6-4M26 76l6-5M44 84l6-4M14 108l5-4M34 104l6-5M52 110l5-4M6 132l5-3M28 130l5-4M46 134l6-4" fill="none" stroke="#56703a" stroke-width="1" stroke-linecap="round"/>
</pattern>
<pattern id="g-fence" width="46" height="170" patternUnits="userSpaceOnUse">
  <path d="M6 170V30L17 15L28 30V170Z" fill="#eadfc4" stroke="#8a7656" stroke-width="1.3" stroke-linejoin="round"/>
  <path d="M10 60l12-4M10 80l12-4M10 100l12-4M10 120l12-4M10 140l12-4" fill="none" stroke="#b6a47e" stroke-width=".8" stroke-linecap="round"/>
  <path d="M0 70H46M0 128H46" fill="none" stroke="#8a7656" stroke-width="1.6"/>
</pattern>
<pattern id="g-grass" width="230" height="100" patternUnits="userSpaceOnUse">
  <path d="M0 34Q22 26 44 34T88 31T132 35T176 29T230 34V100H0Z" fill="#bccf93"/>
  <path d="M0 58Q58 50 116 60T230 58V100H0Z" fill="#a9be80" fill-opacity=".65"/>
  <g fill="none" stroke="#5f7a3c" stroke-width="1.3" stroke-linecap="round">
    <path d="M22 36l-5-15M22 36l1-18M22 36l6-14"/><path d="M96 34l-4-13M96 34l2-16M96 34l5-11"/><path d="M178 33l-5-14M178 33l1-17M178 33l6-12"/>
    <path d="M60 62l-3-9M60 62l3-10M140 64l-3-9M140 64l4-10M206 62l-3-8M206 62l3-9"/>
  </g>
  <g transform="translate(150 24)"><path d="M0 0V13" stroke="#5f7a3c" stroke-width="1.3" fill="none"/><g fill="#fff" stroke="#8a8574" stroke-width=".8"><ellipse cx="0" cy="-5" rx="2.2" ry="4.2"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(60)"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(120)"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(180)"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(240)"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(300)"/></g><circle r="2.3" fill="#e8b93e" stroke="#8a6a1c" stroke-width=".7"/></g>
  <g transform="translate(40 38) scale(.8)"><path d="M0 0V12" stroke="#5f7a3c" stroke-width="1.3" fill="none"/><g fill="#fff" stroke="#8a8574" stroke-width=".8"><ellipse cx="0" cy="-5" rx="2.2" ry="4.2"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(72)"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(144)"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(216)"/><ellipse cx="0" cy="-5" rx="2.2" ry="4.2" transform="rotate(288)"/></g><circle r="2.3" fill="#e8b93e"/></g>
</pattern>
</defs></svg>`;

function postArt() {
  const grain = hatch(25, 40, 40, 300, 17, 11);
  return `<svg class="g-post-art" viewBox="0 0 64 320" aria-hidden="true" focusable="false"><g filter="url(#g-rough)" stroke="${INK}" stroke-linejoin="round" stroke-linecap="round">
<path d="M23 30L21 317L44 318L42 29Z" fill="#cfae7c" stroke-width="2"/>
<path d="M3 16L58 11L61 28L6 33Z" fill="#dbc08f" stroke-width="2"/>
<path d="${grain}" fill="none" stroke-width="1" opacity=".55"/>
<path d="M28 40Q31 120 27 200T30 310M36 36Q34 110 37 190T35 312" fill="none" stroke-width=".9" opacity=".5"/>
<path d="M8 22l44-4M10 28l40-3" fill="none" stroke-width=".9" opacity=".5"/>
<circle cx="57" cy="22" r="3.4" fill="none" stroke-width="1.6"/>
</g></svg>`;
}

function structArt(variant) {
  const fill = ["url(#g-brick)", "url(#g-hedge)", "url(#g-fence)"][variant];
  const top = [10, 4, 6][variant];
  const extra = variant === 0
    ? `<rect x="0" y="${top - 10}" width="100%" height="12" fill="#d8c2a6" stroke="#9b7a62" stroke-width="1.3"/>`
    : "";
  return `<svg class="g-struct" aria-hidden="true" focusable="false" width="100%" height="100%"><g filter="url(#g-rough)">
<rect x="0" y="${top}" width="100%" height="100%" fill="${fill}"/>${extra}
</g></svg>`;
}

function cloudsArt() {
  return `<svg class="g-clouds" viewBox="0 0 900 110" preserveAspectRatio="xMidYMin slice" aria-hidden="true" focusable="false">
<use href="#g-cloud" x="40" y="14" width="150" height="64"/><use href="#g-cloud" x="360" y="4" width="120" height="52"/>
<use href="#g-cloud" x="640" y="26" width="170" height="72"/></svg>`;
}

function wireArt(i, filler) {
  const r = rng(i * 31 + 5);
  const sag = 21 + r() * 4;
  const mid = 90 + r() * 14;
  const w = filler ? 200 : 188;
  const a = `M0 8Q${mid} ${sag} ${w} 8`;
  const b = `M0 8.9Q${mid + 3} ${sag + 1.1} ${w} 8.6`;
  return `<svg class="g-wire" viewBox="0 0 ${w} 30" preserveAspectRatio="none" aria-hidden="true" focusable="false">
<path d="${a}" fill="none" stroke="#5f5442" stroke-width="1.7" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
<path d="${b}" fill="none" stroke="#5f5442" stroke-width=".8" opacity=".45" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>`;
}

const pegArt = (cls) => `<svg class="g-peg ${cls}" viewBox="0 0 18 40" aria-hidden="true" focusable="false"><use href="#g-peg"/></svg>`;
const ribbonArt = () => `<svg class="g-ribbon" viewBox="0 0 30 40" aria-hidden="true" focusable="false">
<path d="M15 12L5 36L11 32L14 38L16 14Z" fill="#c8694f" stroke="#7d3b2a" stroke-width="1.1" stroke-linejoin="round"/>
<path d="M15 12L25 34L19 31L16 38L14 14Z" fill="#d98a6f" stroke="#7d3b2a" stroke-width="1.1" stroke-linejoin="round"/>
<path d="M9 8Q15 2 21 8Q15 14 9 8Z" fill="#c8694f" stroke="#7d3b2a" stroke-width="1.1"/><circle cx="15" cy="9" r="2.4" fill="#b5533c" stroke="#7d3b2a" stroke-width="1"/></svg>`;
const leafArt = () => `<svg class="g-leaf" viewBox="0 0 24 14" aria-hidden="true" focusable="false"><use href="#g-leaf"/></svg>`;
const basketArt = () => `<svg class="g-basket" viewBox="0 0 150 90" aria-hidden="true" focusable="false">
<use href="#g-peg" x="34" y="0" width="18" height="40" transform="rotate(-12 43 20)"/><use href="#g-peg" x="62" y="-4" width="18" height="40"/>
<use href="#g-peg" x="92" y="2" width="18" height="40" transform="rotate(14 101 22)"/><use href="#g-peg" x="48" y="10" width="18" height="40" transform="rotate(-4 57 30)"/>
<g filter="url(#g-rough)" stroke="${INK}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round">
<path d="M14 36Q75 28 136 36L126 84Q75 90 24 84Z" fill="#dcbc80"/>
<path d="M18 48Q75 42 132 48M21 61Q75 55 129 61M23 74Q75 68 127 74M42 33L48 86M66 31L68 88M90 31L90 88M114 33L108 86" fill="none" stroke-width="1" opacity=".6"/>
</g></svg>`;

function chunk(list, n) {
  const out = [];
  for (let i = 0; i < list.length; i += n) out.push(list.slice(i, i + n));
  return out.length ? out : [[]];
}

// --- Building ---------------------------------------------------------------

function slot(g, i, ctx) {
  const n = g.tryon_count || 0;
  const label = n > 0 ? `${g.name}, ${plural(n)}` : g.name;
  const tilt = (((i * 7) % 5) - 2) * 0.35; // each garment hangs a hair differently
  const item = h("button", {
    type: "button", class: "t-item g-item", "data-id": g.id, "aria-label": label,
    "aria-pressed": String(g.id === ctx.selectedId),
    onclick: () => ctx.onSelect(g.id),
  });
  const sway = h("span", { class: "g-sway", style: `--tilt:${tilt}deg` });
  const cloth = h("span", { class: "g-cloth" },
    ctx.guard(h("img", { src: g.image_url, alt: "", loading: "lazy", draggable: "false" })));
  const tag = h("span", { class: "g-tag", "data-badge": "", hidden: n === 0 }, n > 0 ? plural(n) : "");
  sway.append(svg(pegArt("g-peg-l")), svg(pegArt("g-peg-r")), svg(ribbonArt()), cloth, tag);
  item.append(sway, h("span", { class: "g-name", title: g.name }, g.name));
  const el = h("div", { class: "g-slot", role: "listitem" }, svg(wireArt(i, false)), item);
  return el;
}

function arrow(dir) {
  const b = h("button", { type: "button", class: `g-arrow g-arrow-${dir}`, "aria-label": dir === "l" ? "Scroll the line left" : "Scroll the line right" });
  b.append(svg(`<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="${dir === "l" ? "M15 4.5Q9 10 8 12.2Q9 14 15.4 19.6" : "M9 4.5Q15 10 16 12.2Q15 14 8.6 19.6"}" fill="none" stroke="${INK}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`));
  return b;
}

function row(list, rowIndex, ctx, start) {
  const scroller = h("div", { class: "g-scroller" });
  const track = h("div", { class: "g-track", role: "list", "aria-label": rowIndex ? `Washing line ${rowIndex + 1}` : "Washing line" });
  const post = (cls) => h("div", { class: `g-post ${cls}`, "aria-hidden": "true", role: "presentation" }, svg(postArt()));
  const filler = h("div", { class: "g-filler", "aria-hidden": "true", role: "presentation" }, svg(wireArt(rowIndex + 40, true)));
  track.append(post("g-post-l"), ...list.map((g, k) => slot(g, start + k, ctx)), filler, post("g-post-r"));
  scroller.append(track);
  const left = arrow("l");
  const right = arrow("r");
  const el = h("section", { class: `g-row g-v${rowIndex % 3}` },
    h("div", { class: "g-back", "aria-hidden": "true" }, rowIndex === 0 ? svg(cloudsArt()) : null, svg(structArt(rowIndex % 3))),
    scroller, left, right);
  wireScroll(scroller, left, right);
  return el;
}

function wireScroll(scroller, left, right) {
  const update = () => {
    const max = scroller.scrollWidth - scroller.clientWidth;
    left.hidden = scroller.scrollLeft < 4;
    right.hidden = max < 4 || scroller.scrollLeft > max - 4;
  };
  const by = (dir) => scroller.scrollBy({ left: dir * Math.max(180, scroller.clientWidth * 0.7), behavior: calm.matches ? "auto" : "smooth" });
  left.addEventListener("click", () => by(-1));
  right.addEventListener("click", () => by(1));
  // The wheel moves along the line, until the line ends: then the page scrolls as usual.
  const wheel = (e) => {
    if (e.ctrlKey || Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
    const max = scroller.scrollWidth - scroller.clientWidth;
    const next = scroller.scrollLeft + e.deltaY;
    if (max < 4 || (e.deltaY < 0 && scroller.scrollLeft <= 0) || (e.deltaY > 0 && scroller.scrollLeft >= max - 1)) return;
    e.preventDefault();
    scroller.scrollLeft = Math.max(0, Math.min(max, next));
  };
  scroller.addEventListener("wheel", wheel, { passive: false });
  scroller.addEventListener("scroll", update, { passive: true });
  scroller.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const items = [...scroller.querySelectorAll(".g-item")];
    const at = items.indexOf(document.activeElement);
    if (at < 0) return;
    const to = items[at + (e.key === "ArrowRight" ? 1 : -1)];
    if (to) { to.focus(); e.preventDefault(); }
  });
  const ro = new ResizeObserver(update);
  ro.observe(scroller);
  teardown.push(() => ro.disconnect());
  requestAnimationFrame(update);
}

function signs(all, ctx) {
  const counts = { all: all.length };
  for (const [k] of KINDS.slice(1)) counts[k] = all.filter((g) => g.category === k).length;
  const kinds = KINDS.slice(1).filter(([k]) => counts[k] > 0).length;
  if (kinds < 2) return null;
  const wrap = h("div", { class: "g-signs", role: "group", "aria-label": "Show" });
  for (const [k, label] of KINDS) {
    if (k !== "all" && !counts[k]) continue;
    wrap.append(h("button", {
      type: "button", class: "g-sign", "aria-pressed": String(ctx.tab === k),
      onclick: () => ctx.setTab(k),
    }, h("span", null, label), h("span", { class: "g-sign-n" }, String(counts[k]))));
  }
  return wrap;
}

function emptyScene(ctx) {
  const r = row([], 0, ctx, 0);
  r.classList.add("g-empty-row");
  r.append(h("div", { class: "g-empty" },
    svg(basketArt()),
    h("p", { class: "g-empty-text" }, "Hang up your first garment"),
    h("p", { class: "g-empty-sub muted" }, "Add photos of clothes, yours or ones you are thinking of buying, and try them on."),
    h("button", { type: "button", class: "btn primary", onclick: ctx.openAdd }, "Add a garment")));
  return r;
}

// --- Public interface -------------------------------------------------------

export function render(root, ctx) {
  host = root;
  clearRuntime();
  const saved = [...root.querySelectorAll(".g-scroller")].map((s) => s.scrollLeft);
  const all = ctx.garments;
  const list = ctx.tab === "all" ? all : all.filter((g) => g.category === ctx.tab);

  const garden = h("div", { class: "g-garden" });
  garden.append(svg(DEFS));
  if (!all.length) {
    garden.append(emptyScene(ctx));
  } else {
    const rows = chunk(list, ROW_MAX);
    rows.forEach((part, i) => garden.append(row(part, i, ctx, i * ROW_MAX)));
  }
  garden.append(h("div", { class: "g-ground" },
    svg(`<svg class="g-grass" aria-hidden="true" focusable="false" width="100%" height="100"><rect width="100%" height="100" fill="url(#g-grass)"/></svg>`),
    all.length ? signs(all, ctx) : null));
  root.replaceChildren(garden);

  root.querySelectorAll(".g-scroller").forEach((s, i) => { if (saved[i]) s.scrollLeft = saved[i]; });
  if (ctx.justAddedId) popIn(root, ctx.justAddedId);
}

export function mark(root, id) {
  for (const el of root.querySelectorAll(".t-item")) el.setAttribute("aria-pressed", String(el.dataset.id === id));
}

export function badge(root, g) {
  const el = find(root, g.id);
  if (!el) return;
  const n = g.tryon_count || 0;
  const tag = el.querySelector(".g-tag");
  tag.textContent = n > 0 ? plural(n) : "";
  tag.hidden = n === 0;
  el.setAttribute("aria-label", n > 0 ? `${g.name}, ${plural(n)}` : g.name);
}

export function find(root, id) {
  return [...root.querySelectorAll(".t-item")].find((el) => el.dataset.id === id) || null;
}

export function destroy() {
  clearRuntime();
  if (host) host.replaceChildren();
  host = null;
}

function clearRuntime() {
  for (const fn of teardown) fn();
  teardown = [];
  clearTimeout(popTimer);
  if (popWatch) popWatch.disconnect();
  popWatch = null;
}

// --- Pop-in of a new upload ---------------------------------------------------
// The garment drops in from above, the pegs clip on, it bounces and sways, and a
// leaf or two drift past. With reduced motion it just appears.
// On a phone the open panel is a sheet over the whole page (catalog.js: max-width 959px).
const covered = () => document.body.classList.contains("sheet-open") && window.matchMedia("(max-width: 959px)").matches;

function popIn(root, id) {
  if (calm.matches) return;
  const item = find(root, id);
  const el = item && item.closest(".g-slot");
  if (!el) return;
  el.classList.add("g-wait"); // hidden until we know the panel is not covering the line
  const start = () => {
    el.classList.remove("g-wait");
    el.classList.add("g-pop");
    el.append(svg(leafArt()), svg(leafArt()));
    el.scrollIntoView({ block: "nearest", inline: "nearest" });
    popTimer = setTimeout(() => {
      el.classList.remove("g-pop");
      el.querySelectorAll(".g-leaf").forEach((l) => l.remove());
    }, 2800);
  };
  // select() runs right after render: wait a frame, then (on a phone) for the sheet to close.
  requestAnimationFrame(() => {
    if (!covered()) return start();
    popWatch = new MutationObserver(() => {
      if (covered()) return;
      popWatch.disconnect();
      popWatch = null;
      start();
    });
    popWatch.observe(document.body, { attributes: true, attributeFilter: ["class"] });
  });
}
