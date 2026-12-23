(() => {
  const menu = document.getElementById("menu-button");
  const sectionButton = document.getElementById("section-button");
  const toggles = [menu, sectionButton].filter(Boolean);

  function showMenu(selected) {
    for (const button of toggles) {
      const open = button === selected;
      button.setAttribute("aria-expanded", String(open));
      document.getElementById(button.getAttribute("aria-controls")).classList.toggle("open", open);
    }
  }

  for (const button of toggles) {
    button.addEventListener("click", () => {
      showMenu(button.getAttribute("aria-expanded") === "true" ? null : button);
      if (button === sectionButton) revealCurrent();
    });
  }
  document.addEventListener("click", (event) => {
    if (event.target.closest("a") || !event.target.closest(".guide, .page-index")) showMenu(null);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const active = toggles.find((button) => button.getAttribute("aria-expanded") === "true");
    if (active) {
      showMenu(null);
      active.focus();
    }
  });
  if (!sectionButton) return;

  // Show the short worked example alongside the full desktop section list.
  const featured = document.querySelector("details.featured-code");
  if (featured && matchMedia("(min-width: 1200px)").matches) featured.open = true;

  // A shared fragment or a catalogue link should expose the code immediately.
  function openExample() {
    const id = location.hash.slice(1);
    const example = [...document.querySelectorAll("details[data-section]")]
      .find((element) => element.dataset.section === id);
    if (!example || example.open) return;
    example.open = true;
    document.getElementById(id)?.scrollIntoView();
  }
  openExample();
  window.addEventListener("hashchange", openExample);

  const panel = document.getElementById("section-list");
  const filter = panel.querySelector("input");
  const empty = panel.querySelector('[role="status"]');
  const list = panel.querySelector(".section-nav");
  const current = document.getElementById("current-heading");
  const headings = [...list.querySelectorAll("a[href^='#']")].map((link) => ({
    link,
    label: link.textContent.trim().toLowerCase(),
    heading: document.getElementById(decodeURIComponent(link.hash.slice(1))),
    flags: [],
  })).filter((item) => item.heading);

  // Index flags from each section's own tables so the menu needs no second flag list.
  const sections = new Map(headings.map((item) => [item.heading, item]));
  let section;
  for (const node of document.querySelectorAll("#main-content :is(h2,h3,h4), #main-content td:first-child code")) {
    if (node.tagName !== "CODE") section = sections.get(node);
    else if (node.textContent.startsWith("-")) section?.flags.push(node.textContent.toLowerCase());
  }
  if (headings.some((item) => item.flags.length)) {
    filter.placeholder = "Find a section or flag";
    filter.setAttribute("aria-label", filter.placeholder);
  }
  function matches(item, query) {
    return item.label.includes(query) || item.flags.some((flag) => flag.startsWith(query) || flag.slice(1) === query);
  }

  let entries = headings;

  // The list scrolls independently from the article. Move it only as the
  // active heading changes so the reader can browse elsewhere in the list.
  let active;
  function followHeading() {
    const inset = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) + 5;
    let next;
    for (const item of entries) {
      if (!item.heading.getClientRects().length) continue;
      if (item.heading.getBoundingClientRect().top > inset) {
        next ??= item;
        break;
      }
      next = item;
    }
    if (scrollY > 0 && window.innerHeight + scrollY >= document.documentElement.scrollHeight - 2) {
      next = entries.find((item) => item.link.hash === location.hash &&
        item.heading.getBoundingClientRect().top >= inset - 5) || entries.at(-1);
    }
    if (active === next) return;
    active?.link.removeAttribute("aria-current");
    active = next;
    current.textContent = active?.link.textContent || "";
    if (!active) return;
    active.link.setAttribute("aria-current", "location");
    revealCurrent();
  }
  function revealCurrent() {
    if (active && !filter.value && list.clientHeight) {
      const linkRect = active.link.getBoundingClientRect();
      const bounds = list.getBoundingClientRect();
      if (linkRect.top < bounds.top || linkRect.bottom > bounds.bottom)
        list.scrollTop += linkRect.top - bounds.top - list.clientHeight / 3;
    }
  }

  // Direct links still reveal the matching language, but the menu follows
  // the sections visible under the current selection.
  function syncSections() {
    entries = headings.filter(({ link, heading }) => {
      const shown = !heading.closest("[hidden]");
      link.closest("li").hidden = !shown;
      return shown;
    });
    filter.hidden = entries.length < 7;
    findSections();
    update();
  }
  function findSections() {
    const query = filter.value.trim().toLowerCase();
    // A parent stays visible when one of its nested sections matches.
    for (const item of entries) {
      let row = item.link.closest("li");
      row.hidden = !matches(item, query);
      if (row.hidden) continue;
      while ((row = row.parentElement.closest("li"))) row.hidden = false;
    }
    empty.hidden = entries.some(({ link }) => !link.closest("li").hidden);
    list.scrollTop = 0;
  }
  filter.addEventListener("input", findSections);
  filter.addEventListener("keydown", (event) => {
    const query = filter.value.trim().toLowerCase();
    if (event.key === "Escape" && query) {
      event.stopPropagation();
      filter.value = "";
      findSections();
      revealCurrent();
    }
    if (event.key !== "Enter" || !query) return;
    const match = entries.find(({ label, flags }) => label === query || flags.includes(query))
      || entries.find(({ label }) => label.startsWith(query))
      || entries.find((item) => matches(item, query));
    match?.link.click();
  });
  panel.addEventListener("click", (event) => {
    if (filter.value && event.target.closest("a")) {
      filter.value = "";
      findSections();
      revealCurrent();
    }
  });

  // Recheck after fragment navigation, font loading and language changes.
  let pending = false;
  function update() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      followHeading();
    });
  }
  window.addEventListener("scroll", update, { passive: true });
  window.addEventListener("hashchange", update);
  window.addEventListener("resize", update);
  const article = document.getElementById("main-content");
  new ResizeObserver(update).observe(article);
  if (headings.some(({ heading }) => heading.closest(".langcontent"))) {
    new MutationObserver(syncSections).observe(article, { subtree: true, attributeFilter: ["hidden"] });
  }
  syncSections();
})();
