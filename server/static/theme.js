/*
  Theme switcher. The theme itself is applied by the inline script in
  base.html's <head> (so there is no flash); this wires the nav control and
  tells the page (a "themechange" event on window) when the choice changes.

  Themes: sleek (the editorial grid), garden (washing line), closet (walk-in).
*/
const THEMES = ["sleek", "garden", "closet"];
const FONT = "https://fonts.googleapis.com/css2?family=Caveat:wght@500;700&display=swap";

export const currentTheme = () => {
  const t = document.documentElement.dataset.theme;
  return THEMES.includes(t) ? t : "sleek";
};

function sync() {
  const now = currentTheme();
  for (const b of document.querySelectorAll("[data-theme-pick]")) {
    b.setAttribute("aria-pressed", String(b.dataset.themePick === now));
  }
}

export function setTheme(t) {
  if (!THEMES.includes(t) || t === currentTheme()) return;
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("theme", t); } catch { /* private mode: the choice just isn't remembered */ }
  if (t !== "sleek" && !document.querySelector(`link[href="${FONT}"]`)) {
    const l = document.createElement("link");
    l.rel = "stylesheet";
    l.href = FONT;
    document.head.append(l);
  }
  sync();
  window.dispatchEvent(new CustomEvent("themechange", { detail: t }));
}

sync();
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-theme-pick]");
  if (b) setTheme(b.dataset.themePick);
});
