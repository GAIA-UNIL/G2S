(() => {
  const catalogue = document.querySelector("#catalogue");
  const search = catalogue.querySelector("#task-search");
  const method = catalogue.querySelector("#task-method");
  const count = catalogue.querySelector("#task-count");
  const empty = catalogue.querySelector("#no-tasks");
  const tasks = [...catalogue.querySelectorAll(".task")].map((row) => ({
    row,
    terms: (row.textContent + " " + row.dataset.keywords).toLowerCase(),
  }));

  function filter() {
    const words = search.value.toLowerCase().trim().split(/\s+/);
    const matlab = catalogue.querySelector('[data-value="matlab"]').getAttribute("aria-pressed") === "true";
    let matches = 0;
    for (const { row, terms } of tasks) {
      row.hidden = (matlab && row.hasAttribute("data-python-only")) ||
        (method.value && method.value !== row.dataset.method) ||
        !words.every((word) => terms.includes(word));
      if (!row.hidden) matches++;
    }
    count.textContent = matches + (matches === 1 ? " simulation" : " simulations");
    empty.hidden = matches > 0;
  }
  new MutationObserver(filter).observe(catalogue.querySelector('[data-value="matlab"]'),
    { attributeFilter: ["aria-pressed"] });
  search.addEventListener("input", filter);
  method.addEventListener("change", filter);
  search.addEventListener("keydown", (event) => {
    if (event.key === "Enter") catalogue.querySelector(".task:not([hidden]) .task-title")?.click();
  });
  empty.querySelector("button").addEventListener("click", () => {
    search.value = method.value = "";
    filter();
    search.focus();
  });
  window.addEventListener("pageshow", filter);
  filter();
  catalogue.querySelector(".catalogue-tools").hidden = false;
})();
