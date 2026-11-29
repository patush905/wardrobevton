/*
  Shared by every page: the API wrapper (with the request log and the 401 ->
  /login redirect), the Supabase session hand-off, the top nav, and the small
  UI pieces more than one page uses (confirm dialog, try-on lightbox, toasts).

  The contract these calls follow is docs/api-contract.md.
*/

export const $ = (id) => document.getElementById(id);

const SUPABASE_SRC = "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.45.4/dist/umd/supabase.min.js";
const SVG_NS = "http://www.w3.org/2000/svg";
export const POLL_MS = 2000;
export const MAX_BYTES = 20 * 1024 * 1024;

export const CATEGORIES = [
  ["upper_body", "Top", "Tops"],
  ["lower_body", "Bottoms", "Bottoms"],
  ["dresses", "Dress", "Dresses"],
];
export const CATEGORY_LABEL = Object.fromEntries(CATEGORIES.map(([value, one]) => [value, one]));

// --- DOM helpers -------------------------------------------------------------

// h("button", {class: "btn", onclick: fn}, "Label", child). Text children are
// set as text, never parsed as HTML, so names typed by the user are safe.
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, value);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

export function icon(name, cls = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", `icon ${cls}`.trim());
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

export function timeAgo(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const s = Math.round((Date.now() - date.getTime()) / 1000);
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 7 * 86400) return `${Math.round(s / 86400)} d ago`;
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

export function toast(message, kind = "") {
  const box = $("toasts");
  if (!box) return;
  const el = h("div", { class: `toast ${kind}`.trim() }, message);
  box.append(el);
  setTimeout(() => el.remove(), 5000);
}

// Signed image URLs expire. The returned function marks an <img> so that, when
// it fails to load, the page refetches its lists - once, not in a loop.
export function expiryGuard(refetch) {
  let last = 0;
  return (img) => {
    img.addEventListener("load", () => img.classList.remove("broken"));
    img.addEventListener("error", () => {
      if (!img.getAttribute("src")) return;
      img.classList.add("broken");
      const now = Date.now();
      if (now - last < 60000) return;
      last = now;
      refetch();
    });
    return img;
  };
}

// --- Request log (debug: shown in the collapsed "Details" at the page foot) --

export function logRequest(method, url, status, note = "") {
  const text = `${new Date().toLocaleTimeString()}  ${method} ${url} → ${status}${note ? "  " + note : ""}`;
  const list = $("reqlog");
  if (!list) return;
  list.prepend(h("li", null, text));
  while (list.children.length > 200) list.lastElementChild.remove();
}

// --- API ---------------------------------------------------------------------

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// Error bodies come in two shapes: {"detail": "sentence"} from the app, and
// FastAPI's validation list {"detail": [{loc, msg}, ...]}.
export function detail(data) {
  if (!data || !data.detail) return "";
  if (typeof data.detail === "string") return data.detail;
  if (Array.isArray(data.detail)) {
    return data.detail
      .map((d) => {
        const field = Array.isArray(d.loc) && d.loc.length ? d.loc[d.loc.length - 1] : "";
        return field ? `${field}: ${d.msg}` : String(d.msg);
      })
      .join("; ");
  }
  return "";
}

function goLogin() {
  if (location.pathname !== "/login") {
    const next = location.pathname + location.search;
    location.replace(`/login?next=${encodeURIComponent(next)}`);
  }
  // Never resolves: the page is on its way out, so callers show no error first.
  return new Promise(() => {});
}

/*
  api("GET", "/api/garments")                    -> parsed JSON
  api("POST", "/api/garments", {body: formData}) -> parsed JSON
  api("PATCH", url, {json: {...}})               -> parsed JSON
  api("DELETE", url)                             -> null (204)
  api("POST", url, {body, blob: true})           -> Blob

  Throws ApiError(status, sentence). A 401 first tries to renew the server's
  cookie from the Supabase session in this browser, then goes to /login.
*/
export async function api(method, path, opts = {}) {
  const init = { method, credentials: "same-origin", headers: { Accept: "application/json" } };
  if (opts.json !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(opts.json);
  } else if (opts.body) {
    init.body = opts.body;
  }

  let res;
  for (let attempt = 0; ; attempt++) {
    try {
      res = await fetch(path, init);
    } catch {
      logRequest(method, path, "no answer");
      throw new ApiError(0, "Could not reach the server. Check your connection and try again.");
    }
    if (res.status !== 401) break;
    logRequest(method, path, 401);
    if (attempt === 0 && (await renewServerSession())) continue;
    if (opts.allow401) throw new ApiError(401, "You are not signed in.");
    return goLogin();
  }

  if (res.status === 204) {
    logRequest(method, path, 204);
    return null;
  }
  if (res.ok && opts.blob) {
    logRequest(method, path, res.status);
    return res.blob();
  }
  const data = await res.json().catch(() => null);
  const note = data && typeof data.status === "string" ? data.status : "";
  logRequest(method, path, res.status, note);
  if (!res.ok) throw new ApiError(res.status, detail(data) || `The server answered ${res.status}.`);
  return data;
}

// --- Auth --------------------------------------------------------------------

let configPromise = null;

// Try-on model ids -> names; filled in from /api/config, with these as the fallback.
const MODEL_LABELS = { leffa: "Leffa", fashn: "FASHN v1.5" };
export const modelLabel = (id) => (id ? MODEL_LABELS[id] || id : "");

// {auth: "supabase" | "dev", supabase_url, supabase_anon_key}, or null if the
// server could not be asked.
export function getConfig() {
  if (!configPromise) {
    configPromise = fetch("/api/config", { headers: { Accept: "application/json" } })
      .then(async (res) => {
        logRequest("GET", "/api/config", res.status);
        return res.ok ? res.json() : null;
      })
      .then((config) => {
        for (const m of (config && config.models) || []) MODEL_LABELS[m.id] = m.label;
        return config;
      })
      .catch(() => null);
  }
  return configPromise;
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = src;
    script.onload = resolve;
    script.onerror = () => reject(new Error("Could not load the sign-in library. Check your connection."));
    document.head.append(script);
  });
}

const posted = new Map();

// Hand the browser's Supabase session to the server, which keeps it in an
// httpOnly cookie. Resolves to true if the server accepted it.
export function postSession(session, force = false) {
  const key = session.access_token;
  if (!force && posted.has(key)) return posted.get(key);
  const sent = fetch("/auth/session", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ access_token: session.access_token, refresh_token: session.refresh_token }),
  })
    .then((res) => {
      logRequest("POST", "/auth/session", res.status);
      return res.ok;
    })
    .catch(() => false);
  posted.set(key, sent);
  return sent;
}

let authPromise = null;

// The supabase-js client, or null in dev mode. On every page it re-posts the
// session whenever supabase-js reports one (SIGNED_IN, TOKEN_REFRESHED,
// INITIAL_SESSION), so the server's cookie never holds a stale access token.
export function initAuth() {
  if (!authPromise) {
    authPromise = (async () => {
      const config = await getConfig();
      if (!config || config.auth !== "supabase") return null;
      if (!window.supabase) await loadScript(SUPABASE_SRC);
      const client = window.supabase.createClient(config.supabase_url, config.supabase_anon_key);
      client.auth.onAuthStateChange((_event, session) => {
        if (session) postSession(session);
      });
      return client;
    })();
  }
  return authPromise;
}

// The cookie's access token ran out but this browser may still hold a session
// that supabase-js can refresh: post it again. True if the server took it.
async function renewServerSession() {
  try {
    const client = await initAuth();
    if (!client) return false;
    const { data } = await client.auth.getSession();
    if (!data || !data.session) return false;
    return await postSession(data.session, true);
  } catch {
    return false;
  }
}

export async function signOut() {
  try {
    const client = await initAuth();
    if (client) await client.auth.signOut();
  } catch {
    // Signing out of the server below is what matters.
  }
  try {
    const res = await fetch("/auth/logout", { method: "POST", credentials: "same-origin" });
    logRequest("POST", "/auth/logout", res.status);
  } catch {
    // Offline: the login page still shows.
  }
  location.href = "/login";
}

// Call first on every signed-in page. Resolves to the User, or leaves for
// /login. Also fills in the nav.
export async function boot() {
  initAuth().catch(() => {});
  const [user, config] = await Promise.all([api("GET", "/api/me"), getConfig()]);
  const email = $("nav-email");
  if (email) {
    email.textContent = user.email || "";
    email.title = user.email || "";
  }
  const out = $("sign-out");
  if (out) {
    if (config && config.auth === "dev") {
      email.textContent = `${user.email || "dev user"} · dev mode`;
    } else {
      out.hidden = false;
      out.addEventListener("click", () => {
        out.disabled = true;
        signOut();
      });
    }
  }
  return user;
}

// --- Uploads -----------------------------------------------------------------

// The photo itself if the browser can show it, else a JPEG from the server.
// Chrome and Firefox can't show HEIC, which is what iPhones save by default.
// Resolves to "" when neither works.
export function previewUrl(file) {
  const local = URL.createObjectURL(file);
  return new Promise((resolve) => {
    const probe = new Image();
    probe.onload = () => resolve(local);
    probe.onerror = async () => {
      URL.revokeObjectURL(local);
      const body = new FormData();
      body.append("photo", file);
      try {
        const blob = await api("POST", "/api/tryons/preview", { body, blob: true });
        resolve(URL.createObjectURL(blob));
      } catch {
        resolve("");
      }
    };
    probe.src = local;
  });
}

/*
  Wires a `.picker` (a <label> holding an <input type=file>, an <img> and a
  hint) so that picking a file shows it. onPick(file, img) runs once the
  preview is on screen (img.naturalWidth is 0 if it could not be shown);
  onError(sentence) for a file over 20 MB. Returns {reset()}.
*/
export function wirePicker(picker, { onPick, onError }) {
  const input = picker.querySelector("input[type=file]");
  const img = picker.querySelector("img");
  let turn = 0;

  function reset() {
    turn++;
    input.value = "";
    img.hidden = true;
    img.removeAttribute("src");
    picker.classList.remove("filled", "loading", "no-preview");
  }

  input.addEventListener("change", async () => {
    const file = input.files[0];
    if (!file) return;
    if (file.size > MAX_BYTES) {
      reset();
      onError("That photo is over 20 MB. Pick a smaller one.");
      return;
    }
    const mine = ++turn;
    picker.classList.add("filled", "loading");
    img.hidden = true;
    const url = await previewUrl(file);
    if (mine !== turn) return;
    picker.classList.remove("loading");
    if (!url) {
      // No preview, but the upload itself may still work: the server converts.
      picker.classList.add("no-preview");
      onPick(file, img);
      return;
    }
    picker.classList.remove("no-preview");
    img.onload = () => {
      if (mine === turn) onPick(file, img);
    };
    img.src = url;
    img.hidden = false;
  });

  return { reset, input };
}

// Small store thumbnails lose colour and detail: the model enlarges the
// garment to 1024 px tall and copies from that. "" when the photo is fine.
export function smallGarmentWarning(img) {
  if (!img.naturalWidth) return "";
  if (Math.min(img.naturalWidth, img.naturalHeight) >= 600) return "";
  return `This garment photo is small (${img.naturalWidth}×${img.naturalHeight}). ` +
    "Colours and details may come out off. A larger photo works better, ideally 800 px or more.";
}

// --- Try-ons -----------------------------------------------------------------

export const isActive = (t) => t.status === "QUEUED" || t.status === "RUNNING";

const STATUS = {
  QUEUED: ["Queued", "run"],
  RUNNING: ["Running", "run"],
  COMPLETED: ["Finished", "ok"],
  FAILED: ["Failed", "bad"],
};

export function statusPill(t) {
  const [label, cls] = STATUS[t.status] || [t.status, ""];
  return h("span", { class: `pill ${cls}`.trim() }, label);
}

export function failureSentence(t) {
  if (t.error_code === "interrupted") return "The server restarted while this try-on was running. Try again.";
  if (t.error_code === "bad_request") return `The try-on could not run: ${t.error_detail}.`;
  return `The try-on failed (${t.error_code || "unknown"}): ${t.error_detail || "no detail"}. Try again.`;
}

export const WAIT_NOTE = "Usually under half a minute. The first try-on after a quiet spell takes about a minute while the GPU starts.";

// GET the try-on every 2 s until it is COMPLETED or FAILED. onUpdate gets each
// Tryon, or null if it no longer exists. Returns a function that stops polling.
export function pollTryon(id, onUpdate) {
  let stopped = false;
  let timer = null;
  const tick = async () => {
    if (stopped) return;
    let t;
    try {
      t = await api("GET", `/api/tryons/${encodeURIComponent(id)}`);
    } catch (err) {
      if (stopped) return;
      if (err.status === 404) {
        onUpdate(null);
        return;
      }
      timer = setTimeout(tick, POLL_MS); // network blip: keep trying
      return;
    }
    if (stopped) return;
    onUpdate(t);
    if (isActive(t)) timer = setTimeout(tick, POLL_MS);
  };
  timer = setTimeout(tick, POLL_MS);
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}

function show(value) {
  return value !== null && typeof value === "object" ? JSON.stringify(value) : String(value);
}

// The debug facts about one try-on, collapsed: repainted area, mask changes,
// seed, model, GPU time. (The request log is in "Details" at the page foot.)
export function tryonDetails(t) {
  const applied = Object.entries(t.applied || {}).map(([k, v]) => `${k}: ${show(v)}`).join(", ");
  const fit = Object.entries(t.fit || {}).map(([k, v]) => `${k}: ${show(v)}`).join(", ");
  const rows = [
    ["Mask changes", t.status === "COMPLETED" ? applied || "none (Leffa's own mask)" : applied],
    ["Fit asked for", fit],
    ["Seed", t.seed],
    ["Model", t.model ? `${modelLabel(t.model)}${t.model_version ? ` (${t.model_version})` : ""}` : t.model_version],
    ["GPU time", t.duration_ms != null ? `${(t.duration_ms / 1000).toFixed(1)} s` : null],
    ["Total wait", t.elapsed_s != null ? `${Math.round(t.elapsed_s * 10) / 10} s` : null],
    ["Error code", t.error_code],
    ["Try-on id", t.id],
  ].filter(([, value]) => value !== null && value !== undefined && value !== "");

  const dl = h("dl", { class: "meta" });
  for (const [key, value] of rows) dl.append(h("dt", null, key), h("dd", null, String(value)));

  return h("details", { class: "details" },
    h("summary", null, "Details"),
    t.mask_url && h("figure", { class: "mask" },
      h("img", { src: t.mask_url, alt: "Repainted area, shown in white", loading: "lazy" }),
      h("figcaption", null, "Area repainted (white)")),
    dl);
}

// --- Dialogs -----------------------------------------------------------------

// A click on the dimmed area around a modal <dialog> closes it.
export function closeOnBackdrop(dialog) {
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });
}

// In-page replacement for window.confirm. Resolves to true or false.
export function confirmDialog({ title, body = "", confirm = "Delete", danger = true }) {
  return new Promise((resolve) => {
    const dialog = h("dialog", { class: "dialog confirm", "aria-labelledby": "confirm-title" },
      h("form", { method: "dialog", class: "dialog-body" },
        h("h2", { id: "confirm-title" }, title),
        body && h("p", { class: "muted" }, body),
        h("div", { class: "actions end" },
          h("button", { class: "btn", value: "cancel" }, "Cancel"),
          h("button", { class: `btn ${danger ? "danger" : "primary"}`, value: "ok" }, confirm))));
    closeOnBackdrop(dialog);
    dialog.addEventListener("close", () => {
      resolve(dialog.returnValue === "ok");
      dialog.remove();
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}

/*
  The full view of one try-on: the result (or its progress, or why it failed),
  what went in, and the collapsed details.

    opts.name         heading, usually the garment's name
    opts.catalogLink  add "Open in catalog"
    opts.onDelete     async (tryon) => void; adds a Delete button
    opts.guard        expiryGuard() of the page

  Returns {id, update(tryon), close()}: call update() with fresher polls.
*/
export function openLightbox(tryon, opts = {}) {
  let t = tryon;
  let drawn = null;
  let detailsOpen = false;
  const guard = opts.guard || ((img) => img);
  const stage = h("div", { class: "lb-stage" });
  const side = h("div", { class: "lb-side" });
  const dialog = h("dialog", { class: "dialog lightbox", "aria-labelledby": "lb-title" },
    h("header", { class: "dialog-head" },
      h("h2", { id: "lb-title" }, opts.name || CATEGORY_LABEL[t.category] || "Try-on"),
      h("button", { type: "button", class: "icon-btn", "aria-label": "Close", onclick: () => dialog.close() }, icon("close"))),
    h("div", { class: "lb-body" }, stage, side));

  async function remove() {
    const sure = await confirmDialog({
      title: "Delete this try-on?",
      body: "The saved result is removed for good.",
    });
    if (!sure) return;
    try {
      await opts.onDelete(t);
      dialog.close();
    } catch (err) {
      toast(err.message, "bad");
    }
  }

  function render() {
    // While it runs only the seconds change: don't rebuild (and restart the
    // progress animation) every 2 s.
    if (drawn === t.status && isActive(t)) {
      const elapsed = stage.querySelector(".elapsed");
      if (elapsed) elapsed.textContent = `${Math.round(t.elapsed_s || 0)} s`;
      return;
    }
    const old = side.querySelector("details");
    if (old) detailsOpen = old.open;
    drawn = t.status;

    if (t.status === "COMPLETED" && t.result_url) {
      stage.replaceChildren(guard(h("img", { class: "lb-result", src: t.result_url, alt: "Try-on result: you wearing the garment" })));
    } else if (t.status === "FAILED") {
      stage.replaceChildren(h("div", { class: "lb-note" }, icon("alert", "big"), h("p", { class: "error" }, failureSentence(t))));
    } else {
      stage.replaceChildren(h("div", { class: "lb-note" },
        h("div", { class: "progress" }, h("div", { class: "bar" }), h("span", { class: "elapsed" }, `${Math.round(t.elapsed_s || 0)} s`)),
        h("p", { class: "muted small" }, WAIT_NOTE)));
    }

    const details = tryonDetails(t);
    details.open = detailsOpen;
    side.replaceChildren(
      h("div", { class: "lb-status" }, statusPill(t),
        h("span", { class: "muted small" }, [timeAgo(t.created_at), modelLabel(t.model)].filter(Boolean).join(" · "))),
      h("div", { class: "lb-inputs" },
        h("figure", null,
          h("div", { class: "well garment" }, guard(h("img", { src: t.garment_image_url, alt: "The garment", loading: "lazy" }))),
          h("figcaption", null, "Garment")),
        h("figure", null,
          h("div", { class: "well" }, guard(h("img", { src: t.person_image_url, alt: "The photo of you that was used", loading: "lazy" }))),
          h("figcaption", null, "Your photo"))),
      h("div", { class: "actions" },
        t.status === "COMPLETED" && t.result_url &&
          h("a", { class: "btn small", href: t.result_url, target: "_blank", rel: "noopener" }, "Open full size"),
        opts.catalogLink &&
          h("a", { class: "btn small", href: `/catalog?garment=${encodeURIComponent(t.garment_id)}` }, "Open in catalog"),
        opts.onDelete &&
          h("button", { type: "button", class: "btn small danger-ghost", onclick: remove }, "Delete")),
      details);
  }

  closeOnBackdrop(dialog);
  dialog.addEventListener("close", () => {
    dialog.remove();
    if (opts.onClose) opts.onClose();
  });
  render();
  document.body.append(dialog);
  dialog.showModal();

  return {
    get id() { return t.id; },
    update(next) {
      t = next;
      render();
    },
    close() {
      if (dialog.open) dialog.close();
    },
  };
}
