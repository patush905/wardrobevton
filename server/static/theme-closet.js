/*
  Theme "Walk-in": a spacious, airy walk-in closet drawn in pencil.

  Same interface as theme-garden.js (render / mark / badge / find / destroy).

  Layout
  - The room shows four big zones, each one a single button: a tops rail (hangers),
    a tall dresses nook, shelves for bottoms, and a full-length mirror. Each shows a
    few of its garments as a preview and a hand-written label with the count.
  - Clicking a zone "walks up" to it: the room scales up toward that zone and fades
    while the zone's own view fades in, showing every garment large enough to pick
    (hangers on a rail, shelf compartments). "Back to the room" or Esc walks back.
  - The mirror opens the user's photo and recent try-ons in a mirror-framed dialog
    (read-only; /me and /tryons stay the places to change things).
  - Reduced motion: zones switch instantly.
*/
import { h, icon, api, openLightbox, closeOnBackdrop, timeAgo } from "/static/common.js";

const INK = "#3f3a40";
const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

const ZONES = [
  { id: "tops", cat: "upper_body", title: "Tops rail", hand: "Tops", kind: "rail", max: 7 },
  { id: "dresses", cat: "dresses", title: "Dresses nook", hand: "Dresses", kind: "nook", max: 3 },
  { id: "bottoms", cat: "lower_body", title: "Bottoms shelves", hand: "Bottoms", kind: "shelf", max: 6 },
];

let root = null;
let last = null;       // the ctx of the latest render
let focus = null;      // the zone being walked up to, or null for the whole room
let seen = false;      // has a first render happened (to honour ?garment= once)
let keyHandler = null;
let popTimer = 0;

const plural = (n) => `${n} ${n === 1 ? "try-on" : "try-ons"}`;
const svg = (markup) => {
  const t = document.createElement("template");
  t.innerHTML = markup.trim();
  return t.content.firstElementChild;
};
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function hatch(x0, y0, x1, y1, gap, seed, slant = 8) {
  const r = rng(seed);
  let d = "";
  for (let y = y0; y < y1; y += gap) {
    d += `M${(x0 + r() * 3).toFixed(1)} ${(y + slant + r() * 2).toFixed(1)}L${(x1 - r() * 3).toFixed(1)} ${(y + r() * 2).toFixed(1)}`;
  }
  return d;
}

// --- Art ---------------------------------------------------------------------

const DEFS = `<svg class="c-defs" width="0" height="0" aria-hidden="true" focusable="false"><defs>
<filter id="c-rough" x="-3%" y="-3%" width="106%" height="106%"><feTurbulence type="fractalNoise" baseFrequency="0.03" numOctaves="2" seed="4" result="n"/><feDisplacementMap in="SourceGraphic" in2="n" scale="3.2" xChannelSelector="R" yChannelSelector="G"/></filter>
<linearGradient id="c-light" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff6d8" stop-opacity=".9"/><stop offset="1" stop-color="#fff6d8" stop-opacity="0"/></linearGradient>
<linearGradient id="c-glass" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#e3eef0"/><stop offset="1" stop-color="#cddde0"/></linearGradient>
<symbol id="c-hanger" viewBox="0 0 80 42"><path d="M40 3Q48 2 47 9Q46 14 40.5 17" fill="none" stroke="${INK}" stroke-width="1.7" stroke-linecap="round"/><path d="M40 17L5 34Q2 37 6 38.5L74 38.5Q78 37 75 34Z" fill="none" stroke="${INK}" stroke-width="1.7" stroke-linejoin="round"/></symbol>
</defs></svg>`;

function railArt() {
  const rays = hatch(70, 30, 150, 190, 14, 3, 14);
  return `<svg class="c-art" viewBox="0 0 600 300" preserveAspectRatio="none" aria-hidden="true" focusable="false"><g filter="url(#c-rough)" stroke="${INK}" stroke-linecap="round" stroke-linejoin="round">
<rect x="70" y="12" width="460" height="205" fill="#e9f2f2" stroke-width="2.2"/>
<rect x="70" y="12" width="460" height="205" fill="url(#c-light)" stroke="none"/>
<path d="M300 12V217M70 112H530" fill="none" stroke-width="2"/>
<path d="${rays}" fill="none" stroke-width=".8" opacity=".28"/>
<rect x="62" y="217" width="476" height="9" fill="#f1e8d6" stroke-width="2"/>
<path d="M22 66Q300 60 578 66" fill="none" stroke-width="9" stroke="#d8b988"/><path d="M22 62Q300 56 578 62M22 71Q300 65 578 71" fill="none" stroke-width="1.8"/>
<path d="M18 52V84M582 52V84" fill="none" stroke-width="5"/>
</g></svg>`;
}
function nookArt() {
  const shade = hatch(26, 60, 52, 330, 10, 9, 8) + hatch(348, 60, 374, 330, 10, 12, 8);
  return `<svg class="c-art" viewBox="0 0 400 420" preserveAspectRatio="none" aria-hidden="true" focusable="false"><g filter="url(#c-rough)" stroke="${INK}" stroke-linecap="round" stroke-linejoin="round">
<path d="M16 410V120Q16 14 200 12Q384 14 384 120V410Z" fill="#f2ebdc" stroke-width="2.2"/>
<path d="M36 400V126Q36 36 200 32Q364 36 364 126V400Z" fill="#e8dfcc" stroke-width="1.4"/>
<path d="${shade}" fill="none" stroke-width=".8" opacity=".3"/>
<path d="M30 78Q200 70 370 78" fill="none" stroke-width="9" stroke="#d8b988"/><path d="M30 74Q200 66 370 74M30 83Q200 75 370 83" fill="none" stroke-width="1.8"/>
<path d="M30 400H370" fill="none" stroke-width="2.4"/>
</g></svg>`;
}
function shelfArt() {
  const side = hatch(8, 14, 20, 300, 11, 5, 8);
  return `<svg class="c-art" viewBox="0 0 400 320" preserveAspectRatio="none" aria-hidden="true" focusable="false"><g filter="url(#c-rough)" stroke="${INK}" stroke-linecap="round" stroke-linejoin="round">
<rect x="6" y="8" width="388" height="304" fill="#f3ecdd" stroke-width="2.2"/>
<rect x="6" y="8" width="16" height="304" fill="#dcc096" stroke-width="2"/><rect x="378" y="8" width="16" height="304" fill="#dcc096" stroke-width="2"/>
<path d="${side}" fill="none" stroke-width=".8" opacity=".5"/>
<path d="M22 112H378V122H22ZM22 214H378V224H22ZM6 304H394V316H6Z" fill="#dcc096" stroke-width="2"/>
</g></svg>`;
}
function mirrorArt() {
  return `<svg class="c-art c-art-mirror" viewBox="0 0 170 340" preserveAspectRatio="xMidYMid meet" aria-hidden="true" focusable="false"><g filter="url(#c-rough)" stroke="${INK}" stroke-linecap="round" stroke-linejoin="round">
<path d="M20 330V90Q20 10 85 10Q150 10 150 90V330Z" fill="#cdb089" stroke-width="2.4"/>
<path d="M34 320V92Q34 26 85 26Q136 26 136 92V320Z" fill="url(#c-glass)" stroke-width="1.8"/>
<path d="M56 120L110 60M52 170L128 84M54 222L120 150M70 268L100 232" fill="none" stroke="#fff" stroke-width="5" opacity=".7"/>
<path d="M42 300H128" fill="none" stroke-width=".8" opacity=".4"/>
<path d="M44 334L30 336M126 334L140 336" fill="none" stroke-width="3"/>
</g></svg>`;
}
const floorArt = () => {
  let d = "";
  const r = rng(21);
  for (let y = 26; y < 90; y += 22) d += `M0 ${y}H1000`;
  for (let row = 0; row < 3; row++) for (let x = (row % 2) * 70; x < 1000; x += 140) d += `M${(x + r() * 20).toFixed(0)} ${26 + row * 22}v22`;
  return `<svg class="c-floor" viewBox="0 0 1000 90" preserveAspectRatio="none" aria-hidden="true" focusable="false"><g filter="url(#c-rough)" stroke="${INK}" stroke-width="1" stroke-linecap="round">
<rect y="6" width="1000" height="90" fill="#e8d9bd" stroke="none"/><rect y="0" width="1000" height="10" fill="#f6efdf" stroke-width="1.6"/><path d="${d}" fill="none" opacity=".4"/></g></svg>`;
};
const rugArt = () => `<svg class="c-rug" viewBox="0 0 520 90" preserveAspectRatio="none" aria-hidden="true" focusable="false"><g filter="url(#c-rough)" stroke="${INK}" stroke-linecap="round">
<path d="M30 14H490L516 76H4Z" fill="#c4d6d0" stroke-width="1.8" stroke-linejoin="round"/><path d="M46 24H474L496 66H24Z" fill="none" stroke-width="1.2" stroke-dasharray="7 5"/>
<path d="M60 44Q130 30 200 44T340 44T460 44" fill="none" stroke-width="1" opacity=".5"/></g></svg>`;

// --- Clothes cover the drawing ------------------------------------------------
// Garment photos are drawn solid, so the window bars and shelves never show
// through them. The plain white around a cut-out garment is made transparent:
// flood-filled in from the photo's edges only, so a white print or a light
// garment inside its own outline stays solid. A photo with a real background
// (a bed, a floor) has no white border to clear and simply shows as a photo.

const NEAR_WHITE = 232; // every channel at least this...
const MAX_TINT = 18;    // ...and this close together (cream and pastels stop the fill)
const WORK = 480;       // px, longest side of the processed copy
const cleared = new Map(); // image path -> Promise<data URL | null>

function floodClear(im) {
  const s = Math.min(1, WORK / Math.max(im.naturalWidth, im.naturalHeight));
  const w = Math.max(1, Math.round(im.naturalWidth * s));
  const ht = Math.max(1, Math.round(im.naturalHeight * s));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = ht;
  const x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(im, 0, 0, w, ht);
  const d = x.getImageData(0, 0, w, ht);
  const p = d.data;
  const bg = new Uint8Array(w * ht);
  const stack = [];
  const push = (i) => {
    if (bg[i]) return;
    const r = p[i * 4], g = p[i * 4 + 1], b = p[i * 4 + 2];
    const lo = Math.min(r, g, b);
    if (lo < NEAR_WHITE || Math.max(r, g, b) - lo > MAX_TINT) return;
    bg[i] = 1;
    stack.push(i);
  };
  for (let i = 0; i < w; i++) { push(i); push((ht - 1) * w + i); }
  for (let j = 0; j < ht; j++) { push(j * w); push(j * w + w - 1); }
  let n = 0;
  while (stack.length) {
    const i = stack.pop();
    const cx = i % w;
    n++;
    if (cx > 0) push(i - 1);
    if (cx < w - 1) push(i + 1);
    if (i >= w) push(i - w);
    if (i < w * (ht - 1)) push(i + w);
  }
  const share = n / (w * ht);
  if (share < 0.05 || share > 0.92) return null; // no white backdrop, or nothing left of the garment
  let x0 = w, y0 = ht, x1 = 0, y1 = 0; // the garment's box, so it hangs right off its hanger
  for (let i = 0; i < w * ht; i++) {
    if (bg[i]) { p[i * 4 + 3] = 0; continue; }
    const cx = i % w, cy = (i - cx) / w;
    if (cx < x0) x0 = cx;
    if (cx > x1) x1 = cx;
    if (cy < y0) y0 = cy;
    if (cy > y1) y1 = cy;
    // soften the outline: a garment pixel touching the backdrop is part see-through
    if ((cx > 0 && bg[i - 1]) || (cx < w - 1 && bg[i + 1]) || (i >= w && bg[i - w]) || (i < w * (ht - 1) && bg[i + w])) p[i * 4 + 3] = 150;
  }
  x.putImageData(d, 0, 0);
  const out = document.createElement("canvas");
  out.width = x1 - x0 + 1;
  out.height = y1 - y0 + 1;
  out.getContext("2d").drawImage(c, x0, y0, out.width, out.height, 0, 0, out.width, out.height);
  return out.toDataURL("image/png");
}

function clearWhite(src) {
  const key = src.split("?")[0]; // signed URLs change on every refetch; the path doesn't
  if (!cleared.has(key)) {
    cleared.set(key, new Promise((resolve) => {
      const im = new Image();
      im.crossOrigin = "anonymous";
      im.onload = () => {
        try { resolve(floodClear(im)); } catch { resolve(null); } // e.g. no CORS: show the photo as is
      };
      im.onerror = () => { cleared.delete(key); resolve(null); };
      im.src = src;
    }));
  }
  return cleared.get(key);
}

function clothes(g, ctx) {
  const img = ctx.guard(h("img", { alt: "", draggable: "false", class: "c-wait" }));
  clearWhite(g.image_url).then((url) => {
    img.src = url || g.image_url;
    img.classList.remove("c-wait");
  });
  return img;
}

// --- Preview pieces ---------------------------------------------------------

function pimg(g, ctx) {
  return h("span", { class: "c-pimg" }, clothes(g, ctx));
}
function preview(def, list, ctx) {
  if (!list.length) return h("span", { class: `c-prev c-empty-prev c-empty-${def.kind}` }, h("span", { class: "c-nothing" }, "nothing here yet"));
  const shown = list.slice(0, def.max);
  const more = list.length - shown.length;
  const tail = more > 0 ? h("span", { class: "c-more" }, `+${more} more`) : null;
  if (def.kind === "shelf") {
    const rows = [0, 1, 2].map((r) => h("span", { class: "c-shelfrow" }, ...shown.filter((_, i) => i % 3 === r).map((g) => pimg(g, ctx))));
    return h("span", { class: "c-prev c-prev-shelf" }, ...rows, tail);
  }
  const w = def.kind === "nook" ? [0, 56, 42, 30][shown.length] : shown.length <= 3 ? 24 : 17;
  return h("span", { class: `c-prev c-prev-${def.kind}`, style: `--w:${w}%` },
    ...shown.map((g, i) => h("span", { class: "c-hang" }, svg(`<svg class="c-hanger" viewBox="0 0 80 42" aria-hidden="true" focusable="false"><use href="#c-hanger"/></svg>`), pimg(g, ctx))),
    tail);
}

function label(text, n) {
  return h("span", { class: "c-label" }, h("b", null, text), n === null ? null : h("i", null, String(n)));
}

function zoneButton(def, list, ctx) {
  const n = list.length;
  const art = { rail: railArt, nook: nookArt, shelf: shelfArt }[def.kind]();
  return h("button", {
    type: "button", class: `c-zone c-z-${def.id}`, "data-zone": def.id,
    "aria-label": `${def.title}, ${n === 1 ? "1 garment" : `${n} garments`}. Walk up to it.`,
    onclick: () => go(def.id),
  }, svg(art), preview(def, list, ctx), label(def.hand, n));
}

function mirrorButton(ctx) {
  return h("button", {
    type: "button", class: "c-zone c-z-mirror", "data-zone": "mirror",
    "aria-label": "Mirror. See your photo and your recent try-ons.",
    onclick: (e) => openMirror(ctx, e.currentTarget),
  }, svg(mirrorArt()), label("Mirror", null), h("span", { class: "c-sub" }, "photos & try-ons"));
}

// --- Zone view ----------------------------------------------------------------

function item(def, g, i, ctx) {
  const n = g.tryon_count || 0;
  const el = h("button", {
    type: "button", class: `t-item c-item c-item-${def.kind}`, "data-id": g.id,
    "aria-label": n > 0 ? `${g.name}, ${plural(n)}` : g.name,
    "aria-pressed": String(g.id === ctx.selectedId),
    onclick: () => ctx.onSelect(g.id),
  });
  const body = h("span", { class: "c-body" });
  if (def.kind !== "shelf") {
    body.append(svg(`<svg class="c-rodseg" viewBox="0 0 100 12" preserveAspectRatio="none" aria-hidden="true" focusable="false"><path d="M0 4.5Q50 2.5 100 4.5L100 9Q50 8 0 9Z" fill="#d8b988" stroke="${INK}" stroke-width="1.3" vector-effect="non-scaling-stroke"/></svg>`),
      svg(`<svg class="c-hanger" viewBox="0 0 80 42" aria-hidden="true" focusable="false"><use href="#c-hanger"/></svg>`));
  }
  body.append(h("span", { class: "c-img" }, clothes(g, ctx)));
  if (def.kind === "shelf") body.append(svg(`<svg class="c-board" viewBox="0 0 100 14" preserveAspectRatio="none" aria-hidden="true" focusable="false"><path d="M0 2L100 2L100 11L0 12Z" fill="#dcc096" stroke="${INK}" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>`));
  body.append(h("span", { class: "c-tag", "data-badge": "", hidden: n === 0 }, n > 0 ? plural(n) : ""));
  el.append(body, h("span", { class: "c-name", title: g.name }, g.name));
  return el;
}

function focusView(def, list, ctx) {
  const view = h("section", { class: `c-focus c-f-${def.kind}`, "aria-label": def.title });
  const back = h("button", { type: "button", class: "btn c-back", onclick: () => back_() }, "← Back to the room");
  view.append(h("header", { class: "c-focus-head" }, back,
    h("h2", { class: "c-focus-title" }, def.title, h("span", null, String(list.length)))));
  view.append(list.length
    ? h("div", { class: `c-items c-items-${def.kind}`, role: "list" }, ...list.map((g, i) => h("div", { role: "listitem" }, item(def, g, i, ctx))))
    : h("p", { class: "c-nothing c-nothing-big" }, "nothing here yet — add a garment and it will appear on this ", def.kind === "shelf" ? "shelf" : def.kind === "nook" ? "rail" : "rail"));
  view.append(svg(floorArt()));
  return view;
}

// --- Walking up / back -------------------------------------------------------------

const parts = () => ({
  stage: root.querySelector(".c-stage"),
  room: root.querySelector(".c-room"),
  view: root.querySelector(".c-focus"),
});

function go(zoneId) {
  const def = ZONES.find((z) => z.id === zoneId);
  if (!def || !last) return;
  const { stage, room } = parts();
  const zoneEl = room.querySelector(`[data-zone="${zoneId}"]`);
  focus = zoneId;
  const view = focusView(def, last.garments.filter((g) => g.category === def.cat), last);
  const old = stage.querySelector(".c-focus");
  if (old) old.remove();
  stage.append(view);
  if (calm.matches) {
    room.hidden = true;
    return focusStart(view);
  }
  const r = zoneEl.getBoundingClientRect();
  const s = stage.getBoundingClientRect();
  const scale = Math.min(3, Math.max(1.5, (s.width / r.width) * 0.8));
  room.style.transformOrigin = `${r.left + r.width / 2 - s.left}px ${r.top + r.height / 2 - s.top}px`;
  room.dataset.scale = String(scale);
  stage.classList.add("c-moving");
  room.animate([{ transform: "scale(1)", opacity: 1 }, { transform: `scale(${scale})`, opacity: 0 }],
    { duration: 480, easing: "cubic-bezier(.55,0,.25,1)", fill: "forwards" }).finished.then(() => {
    room.hidden = true;
    room.getAnimations().forEach((a) => a.cancel());
    stage.classList.remove("c-moving");
  }, () => {});
  view.animate([{ opacity: 0, transform: "scale(.88)" }, { opacity: 1, transform: "none" }],
    { duration: 420, delay: 180, easing: "cubic-bezier(.2,.7,.2,1)", fill: "backwards" });
  focusStart(view);
}

function focusStart(view) {
  const first = view.querySelector(".c-item") || view.querySelector(".c-back");
  first.focus({ preventScroll: true });
  root.scrollIntoView({ block: "nearest" });
}

function back_() {
  if (!focus) return;
  const id = focus;
  focus = null;
  const { stage, room, view } = parts();
  room.hidden = false;
  const done = () => {
    if (view) view.remove();
    stage.classList.remove("c-moving");
    const z = room.querySelector(`[data-zone="${id}"]`);
    if (z) z.focus({ preventScroll: true });
  };
  if (calm.matches) return done();
  const scale = room.dataset.scale || "1.8";
  stage.classList.add("c-moving");
  room.animate([{ transform: `scale(${scale})`, opacity: 0 }, { transform: "scale(1)", opacity: 1 }],
    { duration: 420, easing: "cubic-bezier(.25,0,.2,1)" });
  if (view) view.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: "scale(.9)" }], { duration: 260, fill: "forwards" });
  setTimeout(done, 430);
}

// --- The mirror ------------------------------------------------------------------

async function openMirror(ctx, trigger) {
  const photo = h("div", { class: "c-glass" }, h("p", { class: "c-glass-note" }, "Looking in the mirror…"));
  const side = h("div", { class: "c-mirror-side" }, h("p", { class: "muted small" }, "Loading your try-ons…"));
  const dialog = h("dialog", { class: "dialog c-mirror", "aria-labelledby": "c-mirror-title" },
    h("header", { class: "dialog-head" },
      h("h2", { id: "c-mirror-title" }, "The mirror"),
      h("button", { type: "button", class: "icon-btn", "aria-label": "Close", onclick: () => dialog.close() }, icon("close"))),
    h("div", { class: "c-mirror-body" },
      h("div", { class: "c-frame" }, photo,
        h("a", { class: "btn small c-change", href: "/me" }, "Change photo")),
      side));
  closeOnBackdrop(dialog);
  dialog.addEventListener("close", () => {
    dialog.remove();
    if (trigger && trigger.isConnected) trigger.focus({ preventScroll: true });
  });
  document.body.append(dialog);
  dialog.showModal();

  const [avatars, tryons] = await Promise.all([
    api("GET", "/api/avatars").catch(() => null),
    api("GET", "/api/tryons").catch(() => null),
  ]);
  if (!dialog.isConnected) return;
  const me = avatars && (avatars.find((a) => a.is_current) || avatars[0]);
  photo.replaceChildren(me
    ? ctx.guard(h("img", { class: "c-me", src: me.image_url, alt: "Your current photo" }))
    : h("p", { class: "c-glass-note" }, avatars ? "No photo of you yet." : "Couldn't load your photo."));
  const done = (tryons || []).filter((t) => t.status === "COMPLETED" && t.result_url).slice(0, 8);
  const nameOf = (t) => (ctx.byId(t.garment_id) || {}).name || "Try-on";
  side.replaceChildren(
    h("h3", { class: "c-recent-h" }, "Recent try-ons"),
    !tryons ? h("p", { class: "error small" }, "Couldn't load your try-ons.")
      : done.length
        ? h("div", { class: "c-recent" }, ...done.map((t) => h("button", {
          type: "button", class: "c-recent-item", "aria-label": `Open the try-on of ${nameOf(t)}, ${timeAgo(t.created_at)}`,
          onclick: () => openLightbox(t, { name: nameOf(t), guard: ctx.guard, catalogLink: !!ctx.byId(t.garment_id) }),
        }, ctx.guard(h("img", { src: t.result_url, alt: "", loading: "lazy" })), h("span", null, nameOf(t)))))
        : h("p", { class: "muted" }, "No finished try-ons yet. Pick a garment and try it on."),
    h("a", { class: "c-all", href: "/tryons" }, "See all try-ons"));
}

// --- Public interface -------------------------------------------------------------

export function render(el, ctx) {
  root = el;
  last = ctx;
  const all = ctx.garments;
  if (!seen) {
    seen = true;
    const sel = all.find((g) => g.id === ctx.selectedId);
    const z = sel && ZONES.find((d) => d.cat === sel.category);
    if (z) focus = z.id;
  }
  if (!all.length) focus = null;
  const wasOpen = !!root.querySelector(".c-focus") && focus;
  const room = h("div", { class: "c-room" });
  room.append(svg(DEFS));
  if (!all.length) {
    room.classList.add("c-room-empty");
  }
  for (const def of ZONES) room.append(zoneButton(def, all.filter((g) => g.category === def.cat), ctx));
  room.append(mirrorButton(ctx), svg(floorArt()), svg(rugArt()));
  const stage = h("div", { class: "c-stage" }, room);
  if (!all.length) {
    room.append(h("div", { class: "c-welcome" },
      h("p", { class: "c-welcome-text" }, "A whole room, and nothing in it yet"),
      h("p", { class: "muted" }, "Add photos of clothes, yours or ones you are thinking of buying, and try them on."),
      h("button", { type: "button", class: "btn primary", onclick: ctx.openAdd }, "Add your first garment")));
  }
  if (focus) {
    const def = ZONES.find((z) => z.id === focus);
    stage.append(focusView(def, all.filter((g) => g.category === def.cat), ctx));
    room.hidden = true;
  }
  root.replaceChildren(stage);
  void wasOpen;

  if (!keyHandler) {
    keyHandler = (e) => {
      if (e.key !== "Escape" || !focus || !last) return;
      if (document.querySelector("dialog[open]")) return;
      if (last.getSelectedId() !== null) return; // first Esc closes the panel
      e.preventDefault();
      back_();
    };
    document.addEventListener("keydown", keyHandler, true);
  }
  if (ctx.justAddedId) {
    const g = all.find((x) => x.id === ctx.justAddedId);
    const target = g && root.querySelector(focus ? `[data-id="${CSS.escape(g.id)}"]` : `[data-zone="${(ZONES.find((z) => z.cat === g.category) || {}).id}"]`);
    if (target && !calm.matches) {
      target.classList.add("c-new");
      clearTimeout(popTimer);
      popTimer = setTimeout(() => target.classList.remove("c-new"), 1800);
    }
  }
}

export function mark(el, id) {
  for (const b of el.querySelectorAll(".t-item")) b.setAttribute("aria-pressed", String(b.dataset.id === id));
}

export function badge(el, g) {
  const b = find(el, g.id);
  if (!b) return;
  const n = g.tryon_count || 0;
  const tag = b.querySelector(".c-tag");
  tag.textContent = n > 0 ? plural(n) : "";
  tag.hidden = n === 0;
  b.setAttribute("aria-label", n > 0 ? `${g.name}, ${plural(n)}` : g.name);
}

export function find(el, id) {
  return [...el.querySelectorAll(".t-item")].find((b) => b.dataset.id === id) || null;
}

export function destroy() {
  if (keyHandler) document.removeEventListener("keydown", keyHandler, true);
  keyHandler = null;
  clearTimeout(popTimer);
  if (root) root.replaceChildren();
  root = null;
  last = null;
  focus = null;
  seen = false;
}
