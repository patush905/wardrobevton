/*
  The try-on page. Two requests, both visible in the network tab and in the
  "Requests this page made" panel:

    1. POST /api/tryons        multipart: person, garment, category, fit, seed
                               -> 202 {id, status}
    2. GET  /api/tryons/{id}   every 2 s until COMPLETED or FAILED
*/
const $ = (id) => document.getElementById(id);
const form = $("tryon");
let timer = null;

function logRequest(method, url, status, note) {
  const li = document.createElement("li");
  li.textContent = `${new Date().toLocaleTimeString()}  ${method} ${url} → ${status}${note ? "  " + note : ""}`;
  $("log").prepend(li);
}

for (const name of ["person", "garment"]) {
  $(name).addEventListener("change", () => {
    const file = $(name).files[0];
    const img = $(name + "-preview");
    if (!file) return;
    if (file.size > 20 * 1024 * 1024) {
      showError(`That ${name} photo is over 20 MB. Pick a smaller one.`);
      $(name).value = "";
      return;
    }
    img.closest(".picker").classList.add("filled");
    if (name === "garment") checkGarmentSize(img);
    previewUrl(file).then((url) => {
      img.src = url;
      img.hidden = false;
      if (name === "person") loadKeepEditor(url);
    });
  });
}

// The photo itself if the browser can show it, else a JPEG from the server.
// Chrome and Firefox can't show HEIC, which is what iPhones save by default.
function previewUrl(file) {
  const local = URL.createObjectURL(file);
  return new Promise((resolve) => {
    const probe = new Image();
    probe.onload = () => resolve(local);
    probe.onerror = async () => {
      URL.revokeObjectURL(local);
      const body = new FormData();
      body.append("photo", file);
      try {
        const res = await fetch("/api/tryons/preview", { method: "POST", body });
        logRequest("POST", "/api/tryons/preview", res.status, "preview for a format this browser can't show");
        resolve(res.ok ? URL.createObjectURL(await res.blob()) : "");
      } catch {
        resolve("");
      }
    };
    probe.src = local;
  });
}

// Small store thumbnails lose colour and detail: the model enlarges the
// garment to 1024 px tall and copies from that.
function checkGarmentSize(img) {
  const warn = $("garment-warning");
  warn.hidden = true;
  img.addEventListener("load", () => {
    const side = Math.min(img.naturalWidth, img.naturalHeight);
    if (side >= 600) return;
    warn.textContent = `This garment photo is small (${img.naturalWidth}×${img.naturalHeight}). ` +
      "Colours and details may come out off. A larger photo works better, ideally 800 px or more.";
    warn.hidden = false;
  }, { once: true });
}

// --- Keep untouched: paint over the person photo ---------------------------
// The canvas is the photo's natural size (upright, as the browser shows it,
// which is how the server straightens it too), scaled down by CSS.
const canvas = $("keep-canvas");
const ctx = canvas.getContext("2d");
let painted = false;

function loadKeepEditor(src) {
  const photo = $("keep-photo");
  photo.onload = () => {
    canvas.width = photo.naturalWidth;
    canvas.height = photo.naturalHeight;
    painted = false;
    $("keep-editor").hidden = false;
    $("keep-unavailable").hidden = true;
  };
  photo.onerror = () => {
    painted = false;
    $("keep-editor").hidden = true;
    $("keep-unavailable").hidden = false;
  };
  photo.src = src;
}

function brushPoint(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * (canvas.width / r.width), (e.clientY - r.top) * (canvas.height / r.height)];
}

let last = null;
function stroke(e) {
  const [x, y] = brushPoint(e);
  const erase = form.elements.tool.value === "erase";
  ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
  ctx.strokeStyle = ctx.fillStyle = "#e0245e";
  ctx.lineWidth = (Number($("brush").value) / 100) * canvas.width;
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.beginPath();
  if (last) ctx.moveTo(...last);
  else ctx.moveTo(x, y);
  ctx.lineTo(x, y);
  ctx.stroke();
  last = [x, y];
  if (!erase) painted = true;
}
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  last = null;
  stroke(e);
});
canvas.addEventListener("pointermove", (e) => { if (last) stroke(e); });
for (const ev of ["pointerup", "pointercancel"]) canvas.addEventListener(ev, () => { last = null; });
$("keep-clear").addEventListener("click", () => {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  painted = false;
});

// White where painted, black elsewhere, as a PNG. null if nothing is painted.
function keepMask() {
  if (!painted || $("keep-editor").hidden) return Promise.resolve(null);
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

// Fit only applies to tops, so grey it out for the other types.
form.addEventListener("change", (e) => {
  if (e.target.name === "category") $("fit").disabled = e.target.value !== "upper_body";
});

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}

function setBusy(busy) {
  $("go").disabled = busy;
  $("again").disabled = busy;
  $("progress").hidden = !busy;
  if (busy) $("empty").hidden = true;
}

async function submit() {
  showError("");
  if (!$("person").files[0] || !$("garment").files[0]) {
    showError("Add both photos first.");
    return;
  }
  setBusy(true);
  $("result").hidden = true;
  $("elapsed").textContent = "0 s";
  const body = new FormData(form);
  // A disabled fieldset leaves its fields out of the form data, which is what we want.
  body.delete("tool");
  body.set("protect_hands", $("protect-hands").checked ? "true" : "false");
  const keep = await keepMask();
  if (keep) body.append("keep", keep, "keep.png");
  let res;
  try {
    res = await fetch("/api/tryons", { method: "POST", body });
  } catch {
    setBusy(false);
    showError("Could not reach the server. Is it running?");
    return;
  }
  const data = await res.json().catch(() => ({}));
  logRequest("POST", "/api/tryons", res.status, data.id ? `id ${data.id.slice(0, 8)}` : "");
  if (res.status !== 202) {
    setBusy(false);
    showError(detail(data) || `The server answered ${res.status}.`);
    return;
  }
  poll(data.id);
}

function detail(data) {
  if (!data.detail) return "";
  if (typeof data.detail === "string") return data.detail;
  return data.detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
}

function poll(id) {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const url = `/api/tryons/${id}`;
    let res, job;
    try {
      res = await fetch(url);
      job = await res.json();
    } catch {
      poll(id); // network blip: keep trying
      return;
    }
    logRequest("GET", url, res.status, job.status);
    $("elapsed").textContent = `${Math.round(job.elapsed_s)} s`;
    if (job.status === "COMPLETED") return show(job);
    if (job.status === "FAILED") {
      setBusy(false);
      showError(job.error_code === "bad_request"
        ? `The try-on could not run: ${job.error_detail}.`
        : `The try-on failed (${job.error_code}): ${job.error_detail || "no detail"}. Try again.`);
      return;
    }
    poll(id);
  }, 2000);
}

function show(job) {
  setBusy(false);
  $("result-img").src = job.image;
  $("mask-img").src = job.mask;
  const applied = Object.entries(job.applied || {}).map(([k, v]) => `${k}: ${v}`).join(", ");
  $("meta").innerHTML = "";
  for (const [k, v] of [
    ["Mask changes", applied || "none (Leffa's own mask)"],
    ["Seed", job.seed],
    ["Model", job.model_version],
    ["GPU time", `${(job.duration_ms / 1000).toFixed(1)} s`],
    ["Total wait", `${job.elapsed_s} s`],
  ]) {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k;
    dd.textContent = v;
    $("meta").append(dt, dd);
  }
  $("result").hidden = false;
  $("again").hidden = false;
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  $("seed").value = "1";
  submit();
});
$("again").addEventListener("click", () => {
  $("seed").value = String(Math.floor(Math.random() * 1e6));
  submit();
});
