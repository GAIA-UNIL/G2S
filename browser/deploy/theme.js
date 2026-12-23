// Match the operating system until the reader chooses a theme.
(() => {
  const key = "g2s-color-theme";
  const system = matchMedia("(prefers-color-scheme: light)");
  let choice;
  try {
    choice = localStorage.getItem(key);
  } catch {
    // The preference still works for this page when storage is disabled.
  }
  function apply() {
    const light = choice ? choice === "light" : system.matches;
    document.documentElement.dataset.theme = light ? "light" : "dark";
    const button = document.querySelector(".theme-button");
    if (button) {
      button.title = "Use " + (light ? "dark" : "light") + " theme";
      button.setAttribute("aria-label", button.title);
    }
  }
  apply();
  system.addEventListener("change", apply);
  document.addEventListener("DOMContentLoaded", () => {
    apply();
    document.querySelector(".theme-button")?.addEventListener("click", () => {
      choice = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      apply();
      try {
        localStorage.setItem(key, choice);
      } catch {
        // Keep the in-memory preference.
      }
    });
  });
})();
