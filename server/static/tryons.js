/*
  /tryons, the history.

    GET    /api/tryons          every try-on, newest first (max 100)
    GET    /api/garments        only for the garments' names
    GET    /api/tryons/{id}     every 2 s for each one still QUEUED or RUNNING
    DELETE /api/tryons/{id}
*/
import {
  $, h, icon, api, boot, toast, timeAgo, expiryGuard, confirmDialog, CATEGORY_LABEL,
  isActive, pollTryon, failureSentence, statusPill, openLightbox,
} from "/static/common.js";

let tryons = null;
let names = new Map(); // garment id -> name
let filter = "all";
let lightbox = null;
const polls = new Map(); // tryon id -> stop()
const guard = expiryGuard(() => load());

const FILTERS = {
  all: () => true,
  done: (t) => t.status === "COMPLETED",
  running: isActive,
  failed: (t) => t.status === "FAILED",
};
const EMPTY = {
  done: "No finished try-ons.",
  running: "Nothing is running right now.",
  failed: "No failed try-ons.",
};

function showError(message) {
  $("tryons-error").textContent = message;
  $("tryons-error").hidden = !message;
}

const nameOf = (t) => names.get(t.garment_id) || CATEGORY_LABEL[t.category] || "Garment";

async function load() {
  const [list, garments] = await Promise.allSettled([api("GET", "/api/tryons"), api("GET", "/api/garments")]);
  if (garments.status === "fulfilled") names = new Map(garments.value.map((g) => [g.id, g.name]));
  if (list.status === "fulfilled") {
    tryons = list.value;
    showError("");
  } else {
    if (!tryons) tryons = [];
    showError(list.reason.message);
  }
  for (const t of tryons) if (isActive(t)) watch(t.id);
  render();
  // An open result gets the fresh image URLs too.
  const open = lightbox && tryons.find((t) => t.id === lightbox.id);
  if (open) lightbox.update(open);
}

function watch(id) {
  if (polls.has(id)) return;
  polls.set(id, pollTryon(id, (t) => onJob(id, t)));
}

function onJob(id, t) {
  const i = tryons.findIndex((x) => x.id === id);
  if (!t) {
    // Deleted elsewhere while it ran.
    polls.delete(id);
    if (i >= 0) tryons.splice(i, 1);
    render();
    return;
  }
  const before = i >= 0 ? tryons[i].status : null;
  if (i >= 0) tryons[i] = t;
  if (!isActive(t)) polls.delete(id);
  if (lightbox && lightbox.id === id) lightbox.update(t);

  if (before === t.status) {
    // Only the seconds moved: update them in place, so nothing flickers.
    const el = $("list").querySelector(`[data-id="${CSS.escape(id)}"] .elapsed`);
    if (el) el.textContent = `${Math.round(t.elapsed_s || 0)} s`;
    return;
  }
  if (t.status === "COMPLETED") $("tryons-live").textContent = `The try-on of ${nameOf(t)} is finished.`;
  if (t.status === "FAILED") $("tryons-live").textContent = `The try-on of ${nameOf(t)} failed.`;
  render();
}

function open(t) {
  lightbox = openLightbox(t, {
    name: nameOf(t),
    guard,
    catalogLink: names.has(t.garment_id),
    onDelete: destroy,
    onClose: () => {
      lightbox = null;
    },
  });
}

async function destroy(t) {
  await api("DELETE", `/api/tryons/${encodeURIComponent(t.id)}`);
  const stop = polls.get(t.id);
  if (stop) stop();
  polls.delete(t.id);
  tryons = tryons.filter((x) => x.id !== t.id);
  render();
  toast("Try-on deleted.");
}

async function askDelete(t) {
  const sure = await confirmDialog({
    title: "Delete this try-on?",
    body: `${nameOf(t)}, ${timeAgo(t.created_at)}. The saved result is removed for good.`,
  });
  if (!sure) return;
  try {
    await destroy(t);
  } catch (err) {
    showError(err.message);
  }
}

function card(t) {
  const name = nameOf(t);
  const verb = t.status === "COMPLETED" ? "Open the result of" : "Open";
  return h("article", { class: `tile history-tile ${t.status.toLowerCase()}`, "data-id": t.id },
    h("button", { type: "button", class: "tile-open", "aria-label": `${verb} ${name}, ${timeAgo(t.created_at)}`, onclick: () => open(t) },
      h("span", { class: "tile-img well garment" },
        icon("hanger", "hanger"),
        guard(h("img", { src: t.garment_image_url, alt: "", loading: "lazy" })),
        t.status === "COMPLETED" && h("span", { class: "view" }, icon("expand"), "View result"))),
    h("div", { class: "tile-meta" },
      h("div", { class: "tile-row" },
        h("span", { class: "tile-name" }, name),
        h("button", { type: "button", class: "icon-btn small danger", "aria-label": `Delete the try-on of ${name}`, onclick: () => askDelete(t) }, icon("trash"))),
      h("div", { class: "tile-row" },
        statusPill(t),
        h("span", { class: "tile-cat" }, timeAgo(t.created_at))),
      isActive(t) && h("div", { class: "progress slim" },
        h("div", { class: "bar" }),
        h("span", { class: "elapsed" }, `${Math.round(t.elapsed_s || 0)} s`)),
      t.status === "FAILED" && h("p", { class: "error small" }, failureSentence(t))));
}

function renderTabs() {
  for (const tab of $("tabs").querySelectorAll("[role=tab]")) {
    const key = tab.dataset.tab;
    const on = key === filter;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
    tab.querySelector(".count").textContent = tryons ? String(tryons.filter(FILTERS[key]).length) : "";
  }
}

function render() {
  renderTabs();
  const box = $("list");
  box.setAttribute("aria-busy", "false");
  if (!tryons.length) {
    box.replaceChildren(h("div", { class: "empty" },
      icon("spark", "big"),
      h("h2", null, "No try-ons yet"),
      h("p", { class: "muted" }, "Pick something from your catalog and try it on. Every result is saved here."),
      h("a", { class: "btn primary", href: "/catalog" }, "Go to the catalog", icon("arrow"))));
    return;
  }
  const list = tryons.filter(FILTERS[filter]);
  if (!list.length) {
    box.replaceChildren(h("p", { class: "grid-note muted" }, EMPTY[filter]));
    return;
  }
  box.replaceChildren(...list.map(card));
}

function setFilter(key) {
  filter = key;
  render();
}

$("tabs").addEventListener("click", (e) => {
  const tab = e.target.closest("[role=tab]");
  if (tab) setFilter(tab.dataset.tab);
});
$("tabs").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  const tabs = [...$("tabs").querySelectorAll("[role=tab]")];
  const at = tabs.findIndex((tab) => tab.dataset.tab === filter);
  const to = tabs[(at + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
  setFilter(to.dataset.tab);
  to.focus();
  e.preventDefault();
});

boot().then(load).catch((err) => {
  $("list").replaceChildren();
  showError(err.message);
});
