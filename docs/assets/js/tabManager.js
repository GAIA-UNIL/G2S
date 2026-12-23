// Each preference is shared by the installation guides, examples and browser client.
(() => {
  const language = document.getElementById("language");
  const template = document.getElementById("client-selector");
  if (language && template) {
    // The standalone demo still owns its select and generates the snippets.
    const label = language.closest("label");
    label.before(template.content.cloneNode(true));
    label.hidden = true;
  }

  const buttons = [...document.querySelectorAll(".tablinks[data-group]")];
  if (!buttons.length) return;
  const panels = document.querySelectorAll(".langcontent");
  const preferences = { interface: "g2s-language", os: "g2s-platform" };
  const platform = /Mac|iPhone|iPad/.test(navigator.platform) ? "macOS"
    : /Win/.test(navigator.platform) ? "Windows" : "linux";

  function select(group, value, remember = false) {
    const choices = buttons.filter((button) => button.dataset.group === group);
    if (!choices.length) return;
    // Pages without R show Python without overwriting the reader's preference.
    const active = choices.find((button) => button.dataset.value === value) || choices[0];
    const current = active.dataset.value;
    panels.forEach((panel) => {
      if (panel.classList.contains(group)) panel.hidden = !panel.classList.contains(current);
    });
    choices.forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.value === current));
    });
    if (group === "interface" && language) {
      language.value = active.getAttribute("aria-label");
      language.dispatchEvent(new Event("change"));
    }
    if (remember) {
      try {
        localStorage.setItem(preferences[group], current);
      } catch {
        // The current page still works with browser storage disabled.
      }
    }
  }

  function restore() {
    for (const [group, key] of Object.entries(preferences)) {
      let saved;
      try {
        saved = localStorage.getItem(key);
      } catch {
        // Use the detected platform and the first available language.
      }
      select(group, saved || (group === "os" ? platform : "python"));
    }
  }

  for (const button of buttons) {
    button.addEventListener("click", () => {
      // Updating earlier examples can move this one by several screens.
      const top = button.getBoundingClientRect().top;
      select(button.dataset.group, button.dataset.value, true);
      const delta = button.getBoundingClientRect().top - top;
      if (delta) window.scrollBy(0, delta);
      if (document.getElementById(location.hash.slice(1))?.closest("[hidden]")) {
        history.replaceState(history.state, "", location.pathname + location.search);
      }
    });
  }

  function revealAnchor() {
    const target = document.getElementById(location.hash.slice(1));
    if (!target?.closest(".langcontent[hidden]")) return;
    // An explicit link to a language or nested platform takes precedence.
    for (let node = target; node; node = node.parentElement) {
      if (!node.hidden || !node.classList.contains("langcontent")) continue;
      const match = buttons.find(({ dataset }) =>
        node.classList.contains(dataset.group) && node.classList.contains(dataset.value)
      );
      if (match) select(match.dataset.group, match.dataset.value, true);
    }
    target.scrollIntoView();
  }

  restore();
  revealAnchor();
  window.addEventListener("hashchange", revealAnchor);
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) restore();
  });
  window.addEventListener("storage", (event) => {
    if (Object.values(preferences).includes(event.key)) restore();
  });
})();
