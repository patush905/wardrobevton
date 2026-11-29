/*
  /me, my photos.

    GET    /api/avatars                 the list, newest first
    POST   /api/avatars                 multipart: photo -> 201, and it becomes current
    POST   /api/avatars/{id}/current    "Use this one"
    DELETE /api/avatars/{id}
    POST   /api/tryons/preview          only for a picked file this browser can't show (HEIC)
*/
import { $, h, icon, api, boot, toast, timeAgo, expiryGuard, wirePicker, confirmDialog } from "/static/common.js";

let avatars = null;
const guard = expiryGuard(() => load());

function showError(id, message) {
  $(id).textContent = message;
  $(id).hidden = !message;
}

async function load() {
  try {
    avatars = await api("GET", "/api/avatars");
    showError("photos-error", "");
  } catch (err) {
    if (!avatars) avatars = [];
    showError("photos-error", err.message);
  }
  render();
}

function card(a) {
  const when = timeAgo(a.created_at);
  return h("article", { class: `photo-card${a.is_current ? " current" : ""}` },
    h("div", { class: "photo-img well person" },
      guard(h("img", { src: a.image_url, alt: a.is_current ? "Your current photo" : `Photo added ${when}`, loading: "lazy" })),
      a.is_current && h("span", { class: "badge solid" }, icon("check"), "Current")),
    h("div", { class: "photo-foot" },
      h("span", { class: "muted small" }, `Added ${when}`),
      h("div", { class: "actions" },
        a.is_current
          ? h("span", { class: "muted small grow" }, "Used for try-ons")
          : h("button", { type: "button", class: "btn small grow", onclick: (e) => makeCurrent(a, e.currentTarget) }, "Use this one"),
        h("button", {
          type: "button", class: "icon-btn danger", "aria-label": `Delete the photo added ${when}`,
          onclick: () => remove(a),
        }, icon("trash")))));
}

function render() {
  const box = $("photos");
  box.setAttribute("aria-busy", "false");
  $("photos-count").textContent = avatars.length ? String(avatars.length) : "";
  if (!avatars.length) {
    box.replaceChildren(h("div", { class: "empty" },
      icon("user", "big"),
      h("h2", null, "No photos yet"),
      h("p", { class: "muted" }, "Add one photo of yourself and you can try on everything in your catalog."),
      h("button", { type: "button", class: "btn primary", onclick: () => $("photo").click() }, icon("plus"), "Add your first photo")));
    return;
  }
  box.replaceChildren(...avatars.map(card));
}

async function makeCurrent(a, button) {
  button.disabled = true;
  try {
    await api("POST", `/api/avatars/${encodeURIComponent(a.id)}/current`);
    // Flip the flags here instead of refetching: fresh signed URLs would reload every image.
    for (const other of avatars) other.is_current = other.id === a.id;
    render();
    toast("That photo is now used for try-ons.", "ok");
  } catch (err) {
    button.disabled = false;
    showError("photos-error", err.message);
  }
}

async function remove(a) {
  const sure = await confirmDialog({
    title: "Delete this photo?",
    body: a.is_current
      ? "It is your current photo, so your newest remaining photo becomes current."
      : "This can't be undone.",
  });
  if (!sure) return;
  try {
    await api("DELETE", `/api/avatars/${encodeURIComponent(a.id)}`);
    toast("Photo deleted.");
    await load(); // the server picks the new current one
  } catch (err) {
    showError("photos-error", err.message);
  }
}

// --- Upload ------------------------------------------------------------------

const picker = wirePicker($("photo-picker"), {
  onPick: () => {
    showError("upload-error", "");
    $("upload-go").disabled = false;
  },
  onError: (message) => {
    $("upload-go").disabled = true;
    showError("upload-error", message);
  },
});

$("upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = picker.input.files[0];
  if (!file) return showError("upload-error", "Choose a photo first.");
  showError("upload-error", "");
  const button = $("upload-go");
  button.disabled = true;
  button.textContent = "Saving…";
  const body = new FormData();
  body.set("photo", file);
  try {
    await api("POST", "/api/avatars", { body });
    picker.reset();
    toast("Photo saved. It is now your current photo.", "ok");
    await load();
  } catch (err) {
    showError("upload-error", err.message);
    button.disabled = false;
  }
  button.textContent = "Save photo";
});

boot().then(load).catch((err) => {
  $("photos").replaceChildren();
  showError("photos-error", err.message);
});
