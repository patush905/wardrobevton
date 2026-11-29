/*
  /catalog, the main screen: grid of garment tiles -> item panel -> try on.

    GET    /api/garments                 the tiles (filtered by tab in the browser)
    GET    /api/avatars                  to find the current photo
    POST   /api/garments                 "Add garment" (multipart: image, category, name?)
    PATCH  /api/garments/{id}            rename / recategorise from the panel
    DELETE /api/garments/{id}
    GET    /api/tryons?garment_id=…      the selected garment's saved try-ons
    POST   /api/tryons                   multipart: garment_id, avatar_id, fit, seed,
                                         protect_hands, keep?  -> 202 {id, status}
    GET    /api/tryons/{id}              every 2 s until COMPLETED or FAILED
*/
import {
  $, h, api, boot, toast, timeAgo, expiryGuard, wirePicker, smallGarmentWarning, getConfig, modelLabel,
  CATEGORIES, CATEGORY_LABEL, isActive, pollTryon, failureSentence, WAIT_NOTE, tryonDetails, openLightbox,
} from "/static/common.js";
import { currentTheme, setTheme } from "/static/theme.js";

const state = {
  garments: null,     // null until the first load
  avatar: null,       // the current Avatar, or null
  avatarsLoaded: false,
  tab: "all",
  selectedId: null,
  tryons: [],         // of the selected garment, newest first
  shown: null,        // the Tryon in the progress / result area
  startingFor: null,  // garment id whose POST /api/tryons is in flight
  seq: 0,             // bumps on every selection, to drop stale answers
  models: [],         // [{id, label}] from /api/config, default first
  model: null,        // the chosen model id
};
const polls = new Map(); // tryon id -> stop()
let lightbox = null;

const form = $("item");
const guard = expiryGuard(() => refreshAll());
for (const id of ["item-img", "result-img", "item-avatar"]) guard($(id));
const sheet = window.matchMedia("(max-width: 959px)");
const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

// --- Themes ------------------------------------------------------------------
// Sleek is the tile grid below. Garden and Walk-in are separate modules that draw
// the garments into #scene instead, through a small interface:
//   render(root, ctx)  draw everything      mark(root, selectedId)  selection changed
//   badge(root, g)     a try-on count moved  find(root, id)          the element to focus
//   destroy()          the theme was switched off
let themeMod = null;
let themeFor = "sleek";
let justAddedId = null; // handed to the theme once, for the pop-in of a new upload
const sceneEl = $("scene");

async function applyTheme() {
  const name = currentTheme();
  if (themeMod && themeMod.destroy) themeMod.destroy();
  themeMod = null;
  themeFor = name;
  if (name !== "sleek") {
    try {
      const mod = await import(`/static/theme-${name}.js`);
      if (themeFor === name) themeMod = mod;
    } catch {
      setTheme("sleek"); // the module wouldn't load: fall back to the grid
      return;
    }
  }
  if (state.garments) renderGrid();
}
window.addEventListener("themechange", applyTheme);

const byId = (id) => (state.garments || []).find((g) => g.id === id) || null;
const selected = () => byId(state.selectedId);
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

function showError(id, message) {
  $(id).textContent = message;
  $(id).hidden = !message;
}

// --- Loading -----------------------------------------------------------------

async function loadGarments() {
  try {
    state.garments = await api("GET", "/api/garments");
    showError("catalog-error", "");
  } catch (err) {
    if (!state.garments) state.garments = [];
    showError("catalog-error", err.message);
  }
  if (state.selectedId && !selected()) deselect();
  renderTabs();
  renderGrid();
}

async function loadAvatar(force = false) {
  try {
    const avatars = await api("GET", "/api/avatars");
    state.avatar = avatars.find((a) => a.is_current) || avatars[0] || null;
    state.avatarsLoaded = true;
  } catch {
    // Leave the Try on button in place: the server says so if there is no photo.
  }
  renderAvatar(force);
}

// An image URL expired: fetch everything again for fresh ones.
async function refreshAll() {
  await Promise.all([loadGarments(), loadAvatar(true)]);
  const g = selected();
  if (!g) return;
  $("item-img").src = g.image_url;
  const seq = state.seq;
  try {
    const list = await api("GET", `/api/tryons?garment_id=${encodeURIComponent(g.id)}`);
    if (seq !== state.seq) return;
    state.tryons = list;
    if (state.shown) state.shown = list.find((t) => t.id === state.shown.id) || state.shown;
    $("result").dataset.id = "";
    renderRun();
    renderStrip();
    const open = lightbox && list.find((t) => t.id === lightbox.id);
    if (open) lightbox.update(open);
  } catch {
    // The grid already shows the error if the server is unreachable.
  }
}

// --- Grid and tabs -----------------------------------------------------------

function renderTabs() {
  const all = state.garments || [];
  const counts = { all: all.length };
  for (const [value] of CATEGORIES) counts[value] = all.filter((g) => g.category === value).length;
  // A tab for a category with nothing in it is just noise; with a single
  // category there is nothing to filter, so the whole bar goes.
  const kinds = CATEGORIES.filter(([value]) => counts[value] > 0).length;
  if (state.garments && state.tab !== "all" && !counts[state.tab]) state.tab = "all";
  $("tabs").hidden = !state.garments || kinds < 2;
  for (const tab of $("tabs").querySelectorAll("[role=tab]")) {
    const key = tab.dataset.tab;
    const on = key === state.tab;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
    tab.hidden = key !== "all" && !counts[key];
    tab.querySelector(".count").textContent = state.garments ? String(counts[key]) : "";
  }
}

// Words that already say what a garment is, so the category isn't repeated under the name.
const SAYS_CATEGORY = {
  upper_body: /\b(tops?|tees?|t-?shirts?|shirts?|blouses?|sweaters?|jumpers?|cardigans?|hoodies?|sweatshirts?|jackets?|coats?|blazers?|vests?|tanks?)\b/i,
  lower_body: /\b(bottoms?|pants?|trousers?|jeans?|shorts?|skirts?|leggings?|chinos?|joggers?)\b/i,
  dresses: /\b(dress(es)?|gowns?|jumpsuits?|rompers?)\b/i,
};

// "2 try-ons", nothing at all for 0.
const countText = (n) => (n > 0 ? plural(n, "try-on", "try-ons") : "");

function subText(g) {
  const parts = [];
  if (state.tab === "all" && CATEGORY_LABEL[g.category] && !SAYS_CATEGORY[g.category].test(g.name)) {
    parts.push(CATEGORY_LABEL[g.category]);
  }
  const n = countText(g.tryon_count || 0);
  if (n) parts.push(n);
  return parts.join(" · ");
}

function tile(g) {
  return h("button", {
    type: "button", class: "tile", "data-id": g.id,
    "aria-pressed": String(g.id === state.selectedId),
    onclick: () => select(g.id),
  },
    h("span", { class: "tile-img well garment" },
      guard(h("img", { src: g.image_url, alt: "", loading: "lazy" }))),
    h("span", { class: "tile-meta" },
      h("span", { class: "tile-name", title: g.name }, g.name),
      h("span", { class: "tile-sub" }, subText(g))));
}

function renderGrid() {
  const grid = $("grid");
  grid.setAttribute("aria-busy", "false");
  const all = state.garments || [];
  const list = state.tab === "all" ? all : all.filter((g) => g.category === state.tab);
  $("catalog-sub").textContent = all.length
    ? `${plural(all.length, "item", "items")} in your wardrobe. Pick one to try it on.`
    : "Your wardrobe starts here.";

  if (themeFor !== "sleek") {
    if (!themeMod) return;
    sceneEl.setAttribute("aria-busy", "false");
    const pop = justAddedId;
    justAddedId = null;
    themeMod.render(sceneEl, {
      garments: all, tab: state.tab, setTab, selectedId: state.selectedId, justAddedId: pop,
      onSelect: select, openAdd, guard, byId, countText, getSelectedId: () => state.selectedId,
    });
    return;
  }
  if (!all.length) {
    grid.replaceChildren(h("div", { class: "empty" },
      h("h2", null, "Your wardrobe is empty"),
      h("p", { class: "muted" }, "Add photos of clothes, yours or ones you are thinking of buying, and try them on."),
      h("button", { type: "button", class: "btn primary", onclick: openAdd }, "Upload your first garment")));
    return;
  }
  grid.replaceChildren(...list.map(tile));
}

function tileEl(id) {
  if (themeFor !== "sleek") return themeMod && id ? themeMod.find(sceneEl, id) : null;
  return id ? $("grid").querySelector(`.tile[data-id="${CSS.escape(id)}"]`) : null;
}

function markSelected() {
  if (themeFor !== "sleek") {
    if (themeMod) themeMod.mark(sceneEl, state.selectedId);
    return;
  }
  for (const el of $("grid").querySelectorAll(".tile[data-id]")) {
    el.setAttribute("aria-pressed", String(el.dataset.id === state.selectedId));
  }
}

function updateBadge(g) {
  if (themeFor !== "sleek") {
    if (themeMod) themeMod.badge(sceneEl, g);
    return;
  }
  const el = tileEl(g.id);
  if (el) el.querySelector(".tile-sub").textContent = subText(g);
}

function setTab(key) {
  state.tab = key;
  renderTabs();
  renderGrid();
}

// --- The current photo -------------------------------------------------------

function renderAvatar(force) {
  const a = state.avatar;
  const none = state.avatarsLoaded && !a;
  $("no-photo").hidden = !none;
  $("with-photo").hidden = !a;
  $("keep-box").hidden = !a;
  $("go").hidden = none;
  $("need-photo").hidden = !none;
  $("need-photo-note").hidden = !none;
  if (!a) return;
  for (const id of ["item-avatar"]) {
    if (force || $(id).dataset.avatar !== a.id) {
      $(id).dataset.avatar = a.id;
      $(id).src = a.image_url;
    }
  }
  loadKeepEditor(a, force);
}

// --- Keep untouched: paint over the current photo -----------------------------
// The canvas is the photo's natural size (the stored photo is already upright),
// scaled down by CSS. Only the strokes are on the canvas, never the photo, so
// exporting it works even though the photo comes from another origin.
const canvas = $("keep-canvas");
const ctx = canvas.getContext("2d");
let painted = false;
let keepAvatarId = null;

function syncKeepTag() {
  $("keep-tag").textContent = painted && !$("keep-editor").hidden ? "painted" : "";
}

function loadKeepEditor(avatar, force) {
  const fresh = keepAvatarId !== avatar.id;
  if (!fresh && !force) return;
  keepAvatarId = avatar.id;
  const photo = $("keep-photo");
  photo.onload = () => {
    if (fresh || canvas.width !== photo.naturalWidth || canvas.height !== photo.naturalHeight) {
      canvas.width = photo.naturalWidth;
      canvas.height = photo.naturalHeight;
      painted = false;
    }
    $("keep-editor").hidden = false;
    $("keep-unavailable").hidden = true;
    syncKeepTag();
  };
  photo.onerror = () => {
    painted = false;
    $("keep-editor").hidden = true;
    $("keep-unavailable").hidden = false;
    syncKeepTag();
  };
  photo.src = avatar.image_url;
}

function brushPoint(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * (canvas.width / r.width), (e.clientY - r.top) * (canvas.height / r.height)];
}

let last = null;
function stroke(e) {
  const [x, y] = brushPoint(e);
  const erase = $("tool-erase").checked;
  ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
  ctx.strokeStyle = ctx.fillStyle = "#e0245e";
  ctx.lineWidth = (Number($("brush").value) / 100) * canvas.width;
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.beginPath();
  if (last) ctx.moveTo(last[0], last[1]);
  else ctx.moveTo(x, y);
  ctx.lineTo(x, y);
  ctx.stroke();
  last = [x, y];
  if (!erase && !painted) {
    painted = true;
    syncKeepTag();
  }
}
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  last = null;
  stroke(e);
});
canvas.addEventListener("pointermove", (e) => {
  if (last) stroke(e);
});
for (const ev of ["pointerup", "pointercancel"]) {
  canvas.addEventListener(ev, () => {
    last = null;
  });
}
$("keep-clear").addEventListener("click", () => {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  painted = false;
  syncKeepTag();
});

// White where painted, black elsewhere, as a PNG. null if nothing is painted.
function keepMask() {
  if (!painted || $("keep-editor").hidden || !canvas.width) return Promise.resolve(null);
  const out = document.createElement("canvas");
  out.width = canvas.width;
  out.height = canvas.height;
  const o = out.getContext("2d");
  o.drawImage(canvas, 0, 0);
  o.globalCompositeOperation = "source-in";
  o.fillStyle = "#fff";
  o.fillRect(0, 0, out.width, out.height);
  o.globalCompositeOperation = "destination-over";
  o.fillStyle = "#000";
  o.fillRect(0, 0, out.width, out.height);
  return new Promise((resolve) => out.toBlob(resolve, "image/png"));
}

// --- The item panel ----------------------------------------------------------

// Fit only applies to tops, and only the Leffa model reads it.
function syncFit(g) {
  const top = g.category === "upper_body";
  const leffa = state.model !== "fashn";
  $("fit").disabled = !top || !leffa;
  $("fit-tag").textContent = "";
  const note = !leffa ? "Fit options apply to Leffa." : !top ? "Fit options apply to tops only." : "";
  $("fit-note").textContent = note;
  $("fit-note").hidden = !note;
}

// --- The model: which try-on model the next try-on runs on -------------------

function renderModels() {
  const row = $("model-row");
  row.hidden = state.models.length < 2;
  if (row.hidden) return;
  $("model-seg").replaceChildren(...state.models.flatMap((m, i) => [
    h("input", { type: "radio", name: "model", id: `model-${i}`, value: m.id, checked: m.id === state.model,
      onchange: () => setModel(m.id) }),
    h("label", { for: `model-${i}` }, m.label),
  ]));
}

function setModel(id) {
  state.model = id;
  try { localStorage.setItem("tryon-model", id); } catch { /* private mode: it just isn't remembered */ }
  const g = selected();
  if (g) syncFit(g);
}

async function loadModels() {
  const config = await getConfig();
  state.models = (config && Array.isArray(config.models)) ? config.models : [];
  let saved = null;
  try { saved = localStorage.getItem("tryon-model"); } catch { saved = null; }
  const ids = state.models.map((m) => m.id);
  state.model = ids.includes(saved) ? saved : (config && config.default_model) || ids[0] || null;
  renderModels();
  const g = selected();
  if (g) syncFit(g);
}

function resetDeleteConfirm() {
  $("item-delete").hidden = false;
  $("item-delete-confirm").hidden = true;
}

function renderItem() {
  const g = selected();
  form.hidden = !g;
  if (!g) return;
  $("item-img").src = g.image_url;
  $("item-img").alt = `${g.name}: the garment photo`;
  $("item-name").value = g.name;
  for (const radio of form.elements["item-cat"]) radio.checked = radio.value === g.category;
  $("item-saved").textContent = "";
  syncFit(g);
  resetDeleteConfirm();
  showError("item-error", "");
  form.querySelector(".panel-scroll").scrollTop = 0;
}

function announce(message) {
  $("run-live").textContent = message;
}

function renderRun() {
  const t = state.shown;
  const starting = state.selectedId !== null && state.startingFor === state.selectedId;
  const active = starting || Boolean(t && isActive(t));
  $("go").disabled = active;
  $("go-label").textContent = active ? "Trying it on…" : "Try on";
  $("run").hidden = !active;
  if (active) {
    $("elapsed").textContent = `${Math.round((t && t.elapsed_s) || 0)} s`;
    const stage = !t || t.status === "QUEUED" ? "Queued. " : "Painting the garment onto your photo. ";
    $("run-note").textContent = stage + WAIT_NOTE;
  }
  const done = !active && t && t.status === "COMPLETED" && t.result_url;
  const result = $("result");
  result.hidden = !done;
  if (!done) {
    result.dataset.id = "";
  } else if (result.dataset.id !== t.id) {
    result.dataset.id = t.id;
    $("result-img").src = t.result_url;
    $("result-model").textContent = t.model ? `Made with ${modelLabel(t.model)}` : "";
    $("result-details").replaceChildren(tryonDetails(t));
  }
}

function renderStrip(loading = false) {
  const strip = $("strip");
  const items = state.tryons.filter((t) => isActive(t) || (t.status === "COMPLETED" && t.result_url));
  const done = items.filter((t) => t.status === "COMPLETED").length;
  $("saved-count").textContent = done ? String(done) : "";
  if (loading) {
    strip.replaceChildren(...[0, 1, 2].map(() => h("div", { class: "thumb skeleton", "aria-hidden": "true" })));
    return;
  }
  if (!items.length) {
    strip.replaceChildren(h("p", { class: "muted small strip-empty" }, "No try-ons yet."));
    return;
  }
  // The real result image; a plain skeleton only while a try-on is still running.
  strip.replaceChildren(...items.map((t) => isActive(t)
    ? h("div", { class: "thumb skeleton", role: "img", "aria-label": "Try-on in progress" })
    : h("button", {
      type: "button", class: "thumb well",
      title: t.model ? `${timeAgo(t.created_at)} · ${modelLabel(t.model)}` : timeAgo(t.created_at),
      "aria-label": `Open the try-on from ${timeAgo(t.created_at)}${t.model ? `, made with ${modelLabel(t.model)}` : ""}`,
      onclick: () => openTryon(t),
    }, guard(h("img", { src: t.result_url, alt: "", loading: "lazy" })))));
}

function openSheet() {
  $("panel").classList.add("open");
  $("shop").classList.add("has-panel");
  document.body.classList.add("sheet-open");
}

function closeSheet() {
  $("panel").classList.remove("open");
  $("shop").classList.remove("has-panel");
  document.body.classList.remove("sheet-open");
}

async function select(id) {
  const g = byId(id);
  if (!g) return;
  if (state.selectedId === id) {
    openSheet();
    $("panel").focus({ preventScroll: true });
    return;
  }
  state.selectedId = id;
  state.tryons = [];
  state.shown = null;
  const seq = ++state.seq;
  markSelected();
  renderItem();
  renderRun();
  renderStrip(true);
  announce("");
  openSheet();
  $("panel").focus({ preventScroll: true });
  history.replaceState(null, "", `/catalog?garment=${encodeURIComponent(id)}`);

  try {
    const list = await api("GET", `/api/tryons?garment_id=${encodeURIComponent(id)}`);
    if (seq !== state.seq) return;
    state.tryons = list;
  } catch (err) {
    if (seq !== state.seq) return;
    showError("item-error", err.message);
  }
  // A try-on started earlier (even on another page) is picked up again here.
  for (const t of state.tryons) if (isActive(t)) watch(t.id);
  state.shown = state.tryons.find(isActive) || null;
  renderRun();
  renderStrip();
}

function deselect() {
  const id = state.selectedId;
  if (id === null) return;
  state.selectedId = null;
  state.tryons = [];
  state.shown = null;
  state.seq++;
  markSelected();
  renderItem();
  closeSheet();
  history.replaceState(null, "", "/catalog");
  const back = tileEl(id);
  if (back) back.focus({ preventScroll: true });
}

async function patchGarment(fields) {
  const g = selected();
  if (!g) return;
  $("item-saved").textContent = "Saving…";
  try {
    const updated = await api("PATCH", `/api/garments/${encodeURIComponent(g.id)}`, { json: fields });
    Object.assign(g, updated);
    renderTabs();
    renderGrid();
    if (state.selectedId !== g.id) return;
    $("item-name").value = g.name;
    syncFit(g);
    $("item-saved").textContent = "Saved.";
  } catch (err) {
    if (state.selectedId !== g.id) return;
    $("item-saved").textContent = "";
    $("item-name").value = g.name;
    for (const radio of form.elements["item-cat"]) radio.checked = radio.value === g.category;
    showError("item-error", err.message);
  }
}

$("item-name").addEventListener("change", () => {
  const g = selected();
  if (!g) return;
  const name = $("item-name").value.trim();
  if (!name) {
    $("item-name").value = g.name;
    return;
  }
  if (name !== g.name) patchGarment({ name });
});
$("item-name").addEventListener("keydown", (e) => {
  if (e.key !== "Enter") return;
  e.preventDefault(); // Enter saves the name; it must not start a try-on.
  $("item-name").blur();
});
for (const radio of form.elements["item-cat"]) {
  radio.addEventListener("change", () => {
    const g = selected();
    if (g && radio.checked && radio.value !== g.category) patchGarment({ category: radio.value });
  });
}

$("item-close").addEventListener("click", deselect);
$("sheet-backdrop").addEventListener("click", deselect);

$("item-delete").addEventListener("click", () => {
  const g = selected();
  if (!g) return;
  const n = g.tryon_count || 0;
  $("item-delete-q").textContent = n
    ? `Delete “${g.name}” and its ${plural(n, "saved try-on", "saved try-ons")}? This can't be undone.`
    : `Delete “${g.name}”? This can't be undone.`;
  $("item-delete").hidden = true;
  $("item-delete-confirm").hidden = false;
  $("item-delete-no").focus();
});
$("item-delete-no").addEventListener("click", () => {
  resetDeleteConfirm();
  $("item-delete").focus();
});
$("item-delete-yes").addEventListener("click", async () => {
  const g = selected();
  if (!g) return;
  $("item-delete-yes").disabled = true;
  try {
    await api("DELETE", `/api/garments/${encodeURIComponent(g.id)}`);
    state.garments = state.garments.filter((x) => x.id !== g.id);
    deselect();
    renderTabs();
    renderGrid();
    toast(`Deleted “${g.name}”.`);
  } catch (err) {
    showError("item-error", err.message);
    resetDeleteConfirm();
  }
  $("item-delete-yes").disabled = false;
});

// --- Try on ------------------------------------------------------------------

function watch(id) {
  if (polls.has(id)) return;
  polls.set(id, pollTryon(id, (t) => onJob(id, t)));
}

function onJob(id, t) {
  if (!t) {
    // Deleted elsewhere while it ran.
    polls.delete(id);
    state.tryons = state.tryons.filter((x) => x.id !== id);
    if (state.shown && state.shown.id === id) state.shown = null;
    renderRun();
    renderStrip();
    return;
  }
  const ended = !isActive(t);
  const g = byId(t.garment_id);
  if (ended) {
    polls.delete(id);
    if (t.status === "COMPLETED" && g) {
      g.tryon_count = (g.tryon_count || 0) + 1;
      g.latest_result_url = t.result_url;
      updateBadge(g);
    }
  }
  if (lightbox && lightbox.id === t.id) lightbox.update(t);

  if (t.garment_id !== state.selectedId) {
    if (t.status === "COMPLETED") toast(`Your try-on of ${g ? `“${g.name}”` : "a garment"} is ready.`, "ok");
    if (t.status === "FAILED") toast(failureSentence(t), "bad");
    return;
  }
  const i = state.tryons.findIndex((x) => x.id === t.id);
  if (i >= 0) state.tryons[i] = t;
  else state.tryons.unshift(t);

  if (state.shown && state.shown.id === t.id) {
    state.shown = t;
    if (t.status === "FAILED") {
      state.shown = null;
      showError("item-error", failureSentence(t));
      announce("The try-on failed.");
    }
    renderRun();
    if (t.status === "COMPLETED") {
      announce("The try-on is finished. The result is shown below.");
      $("result").scrollIntoView({ block: "nearest", behavior: calm.matches ? "auto" : "smooth" });
    }
  }
  if (ended) renderStrip();
}

async function tryOn(seed) {
  const g = selected();
  if (!g || state.startingFor || (state.shown && isActive(state.shown))) return;
  showError("item-error", "");
  state.startingFor = g.id;
  state.shown = null;
  renderRun();
  announce("Try-on started.");

  const body = new FormData();
  body.set("garment_id", g.id);
  // The photo on screen, which is also the one the keep mask was painted on.
  if (state.avatar) body.set("avatar_id", state.avatar.id);
  body.set("seed", String(seed));
  body.set("protect_hands", $("protect-hands").checked ? "true" : "false");
  if (state.model) body.set("model", state.model);
  if (g.category === "upper_body" && state.model !== "fashn") {
    // Not form.elements[name]: "length" there is the number of fields.
    for (const name of ["length", "width", "tuck", "crop"]) {
      body.set(name, form.querySelector(`input[name="${name}"]:checked`).value);
    }
  }
  const keep = await keepMask();
  if (keep) body.append("keep", keep, "keep.png");

  let accepted;
  try {
    accepted = await api("POST", "/api/tryons", { body });
  } catch (err) {
    state.startingFor = null;
    renderRun();
    if (state.selectedId === g.id) {
      showError("item-error", err.message);
      announce("");
    } else {
      toast(err.message, "bad");
    }
    return;
  }
  state.startingFor = null;
  watch(accepted.id);
  if (state.selectedId !== g.id) {
    renderRun();
    return;
  }
  // Enough of a Tryon to draw progress with until the first poll answers.
  const t = {
    id: accepted.id, status: accepted.status || "QUEUED", garment_id: g.id, category: g.category,
    garment_image_url: g.image_url, person_image_url: state.avatar ? state.avatar.image_url : "",
    result_url: null, mask_url: null, model: null, seed, elapsed_s: 0, created_at: new Date().toISOString(),
  };
  state.tryons.unshift(t);
  state.shown = t;
  renderRun();
  renderStrip();
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  tryOn(1);
});
$("again").addEventListener("click", () => tryOn(Math.floor(Math.random() * 1e6)));

async function deleteTryon(t) {
  await api("DELETE", `/api/tryons/${encodeURIComponent(t.id)}`);
  state.tryons = state.tryons.filter((x) => x.id !== t.id);
  if (state.shown && state.shown.id === t.id) state.shown = null;
  const g = byId(t.garment_id);
  if (g && t.status === "COMPLETED") {
    g.tryon_count = Math.max(0, (g.tryon_count || 0) - 1);
    updateBadge(g);
  }
  renderRun();
  renderStrip();
  toast("Try-on deleted.");
}

function openTryon(t) {
  const g = byId(t.garment_id);
  lightbox = openLightbox(t, {
    name: g ? g.name : "",
    guard,
    onDelete: deleteTryon,
    onClose: () => {
      lightbox = null;
    },
  });
}
$("result-open").addEventListener("click", () => {
  if (state.shown) openTryon(state.shown);
});

// --- Add garment -------------------------------------------------------------

const addDialog = $("add-dialog");
const addPicker = wirePicker($("add-picker"), {
  onPick: (file, img) => {
    showError("add-error", "");
    showError("add-warning", smallGarmentWarning(img));
    requestCutout(file, img);
  },
  onError: (message) => {
    showError("add-warning", "");
    showError("add-error", message);
    clearCutout();
  },
});

// Background removal. The server cuts the garment out of whatever it lies on
// and puts it on white; the user sees both versions and picks one. Nothing is
// replaced without them seeing it, and a cut-out the server doesn't trust is
// never offered.
const cutout = { turn: 0, blob: null, pending: null };

function clearCutout() {
  cutout.turn++;
  cutout.blob = null;
  cutout.pending = null;
  for (const id of ["add-bg-removed", "add-bg-original"]) {
    const el = $(id);
    if (el.src.startsWith("blob:") && id === "add-bg-removed") URL.revokeObjectURL(el.src);
    el.removeAttribute("src");
  }
  $("add-bg").hidden = true;
  $("add-checks").hidden = true;
  $("add-checks-list").replaceChildren();
  showError("add-bg-status", "");
}

function requestCutout(file, previewImg) {
  clearCutout();
  const mine = cutout.turn;
  showError("add-bg-status", "Removing the background…");
  const body = new FormData();
  body.set("image", file);
  cutout.pending = (async () => {
    let res;
    try {
      res = await fetch("/api/garments/cutout", { method: "POST", body, credentials: "same-origin" });
    } catch {
      if (mine === cutout.turn) showError("add-bg-status", "Couldn't remove the background. Your original photo will be used.");
      return;
    }
    if (mine !== cutout.turn) return;
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      showError("add-bg-status", typeof data.detail === "string" ? data.detail
        : "Couldn't remove the background. Your original photo will be used.");
      return;
    }
    const evened = res.headers.get("X-Shadows-Evened") === "1";
    let checks = [];
    try { checks = JSON.parse(res.headers.get("X-Photo-Checks") || "[]"); } catch { checks = []; }
    const blob = await res.blob();
    if (mine !== cutout.turn) return;
    $("add-bg-removed-label").textContent = evened ? "Background removed · shadows evened" : "Background removed";
    const list = $("add-checks-list");
    list.replaceChildren(...checks.map((c) => h("li", {}, c.message)));
    $("add-checks").hidden = checks.length === 0;
    cutout.blob = blob;
    $("add-bg-removed").src = URL.createObjectURL(blob);
    if (previewImg.src && !previewImg.hidden) $("add-bg-original").src = previewImg.src;
    $("add-form").elements.bg.value = "removed";
    showError("add-bg-status", "");
    $("add-bg").hidden = false;
  })();
}

function resetAdd() {
  $("add-form").reset();
  addPicker.reset();
  clearCutout();
  showError("add-error", "");
  showError("add-warning", "");
  $("add-submit").disabled = false;
  $("add-submit").textContent = "Add to catalog";
}

function openAdd() {
  resetAdd();
  if (state.tab !== "all") {
    for (const radio of $("add-form").elements.category) radio.checked = radio.value === state.tab;
  }
  addDialog.showModal();
}

$("add-open").addEventListener("click", openAdd);
$("add-close").addEventListener("click", () => addDialog.close());
$("add-cancel").addEventListener("click", () => addDialog.close());
addDialog.addEventListener("click", (e) => {
  if (e.target === addDialog) addDialog.close();
});

$("add-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = addPicker.input.files[0];
  if (!file) return showError("add-error", "Choose a photo of the garment first.");
  showError("add-error", "");
  const button = $("add-submit");
  button.disabled = true;
  if (cutout.pending) {
    // Still removing the background: wait, so the choice the user sees is the one used.
    button.textContent = "Removing background…";
    await cutout.pending;
  }
  const body = new FormData();
  const useCutout = cutout.blob && $("add-form").elements.bg.value === "removed";
  if (useCutout) body.set("image", cutout.blob, "garment.jpg");
  else body.set("image", file);
  body.set("category", $("add-form").elements.category.value);
  const name = $("add-name").value.trim();
  if (name) body.set("name", name);

  button.textContent = "Adding…";
  try {
    const g = await api("POST", "/api/garments", { body });
    state.garments = [g, ...(state.garments || [])];
    if (state.tab !== "all" && state.tab !== g.category) state.tab = "all";
    addDialog.close();
    justAddedId = g.id;
    renderTabs();
    renderGrid();
    select(g.id);
  } catch (err) {
    showError("add-error", err.message);
    button.disabled = false;
    button.textContent = "Add to catalog";
  }
});

// --- Keys --------------------------------------------------------------------

$("tabs").addEventListener("click", (e) => {
  const tab = e.target.closest("[role=tab]");
  if (tab) setTab(tab.dataset.tab);
});
$("tabs").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  const tabs = [...$("tabs").querySelectorAll("[role=tab]")].filter((tab) => !tab.hidden);
  const at = tabs.findIndex((tab) => tab.dataset.tab === state.tab);
  const to = tabs[(at + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
  setTab(to.dataset.tab);
  to.focus();
  e.preventDefault();
});

document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || e.defaultPrevented) return;
  if (document.querySelector("dialog[open]")) return; // the dialog closes itself
  if (!$("item-delete-confirm").hidden) {
    resetDeleteConfirm();
    $("item-delete").focus();
    return;
  }
  if (state.selectedId !== null) deselect();
});

// Rotating a phone or widening the window: the sheet lock only makes sense on a narrow screen.
sheet.addEventListener("change", () => {
  if (state.selectedId !== null) openSheet();
});

// --- Start -------------------------------------------------------------------

async function init() {
  await boot();
  await applyTheme();
  const wanted = new URLSearchParams(location.search).get("garment");
  await Promise.all([loadGarments(), loadAvatar(), loadModels()]);
  if (wanted && byId(wanted)) select(wanted);
}

init().catch((err) => {
  $("grid").replaceChildren();
  showError("catalog-error", err.message);
});
