/*
  /login. Asks /api/config how auth works:

    dev       no sign-in: a note and a link on to the catalog
    supabase  email + password through supabase-js, then
              POST /auth/session {access_token, refresh_token}
              so the server can set its cookie, then on to ?next=
*/
import { $, getConfig, initAuth, postSession, logRequest } from "/static/common.js";

// Only ever go to a path on this site.
function safeNext(value) {
  if (!value || !value.startsWith("/") || value.startsWith("//") || value.includes("\\")) return "/catalog";
  if (value === "/login" || value.startsWith("/login?")) return "/catalog";
  return value;
}
const next = safeNext(new URLSearchParams(location.search).get("next"));

let client = null;
let mode = "signin";

function showOnly(id) {
  for (const part of ["auth-loading", "auth-dev", "auth-failed", "auth-form"]) $(part).hidden = part !== id;
}

function fail(message) {
  $("auth-failed-text").textContent = message;
  showOnly("auth-failed");
}

function showError(message) {
  $("auth-error").textContent = message;
  $("auth-error").hidden = !message;
}

function setMode(nextMode) {
  mode = nextMode;
  const signup = mode === "signup";
  $("tab-signin").setAttribute("aria-selected", String(!signup));
  $("tab-signup").setAttribute("aria-selected", String(signup));
  $("tab-signin").tabIndex = signup ? -1 : 0;
  $("tab-signup").tabIndex = signup ? 0 : -1;
  $("auth-submit").textContent = signup ? "Create account" : "Sign in";
  $("password").autocomplete = signup ? "new-password" : "current-password";
  $("password-hint").hidden = !signup;
  showError("");
}

// Give the session to the server and check that it now knows who we are.
async function establish(session) {
  if (!(await postSession(session, true))) return false;
  try {
    const res = await fetch("/api/me", { credentials: "same-origin" });
    logRequest("GET", "/api/me", res.status);
    return res.ok;
  } catch {
    return false;
  }
}

async function submit(e) {
  e.preventDefault();
  showError("");
  const email = $("email").value.trim();
  const password = $("password").value;
  if (!email || !$("email").checkValidity()) return showError("Enter your email address.");
  if (password.length < 6) return showError("The password needs at least 6 characters.");

  const button = $("auth-submit");
  button.disabled = true;
  button.textContent = mode === "signup" ? "Creating account…" : "Signing in…";
  try {
    const { data, error } = mode === "signup"
      ? await client.auth.signUp({ email, password })
      : await client.auth.signInWithPassword({ email, password });
    if (error) {
      showError(error.message || "That did not work. Try again.");
    } else if (!data || !data.session) {
      // Sign-up without a session means the project still asks for email confirmation.
      showError("The account was created, but it has to be confirmed by email before you can sign in.");
    } else if (await establish(data.session)) {
      location.replace(next);
      return;
    } else {
      showError("Signed in, but the server did not accept the session. Try again in a moment.");
    }
  } catch {
    showError("Could not reach the sign-in service. Check your connection and try again.");
  }
  button.disabled = false;
  button.textContent = mode === "signup" ? "Create account" : "Sign in";
}

async function start() {
  showOnly("auth-loading");
  const config = await getConfig();
  if (!config) return fail("Could not load the sign-in settings from the server.");

  if (config.auth === "dev") {
    $("dev-continue").href = next;
    showOnly("auth-dev");
    return;
  }

  try {
    client = await initAuth();
    if (!client) throw new Error("Sign-in is not set up on this server.");
    // Already signed in on this browser (say the server's cookie ran out)? Go straight on.
    const { data } = await client.auth.getSession();
    if (data && data.session && (await establish(data.session))) {
      location.replace(next);
      return;
    }
  } catch (err) {
    return fail(err.message || "Could not start sign-in.");
  }
  showOnly("auth-form");
  $("email").focus();
}

$("tab-signin").addEventListener("click", () => setMode("signin"));
$("tab-signup").addEventListener("click", () => setMode("signup"));
for (const tab of [$("tab-signin"), $("tab-signup")]) {
  tab.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const other = tab.id === "tab-signin" ? $("tab-signup") : $("tab-signin");
    other.focus();
    other.click();
  });
}
$("auth-form").addEventListener("submit", submit);
$("auth-retry").addEventListener("click", () => location.reload());

start();
