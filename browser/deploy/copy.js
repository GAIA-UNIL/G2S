// The same control copies a documentation example or a live client snippet.
export function bindCopy(button, code) {
  button.classList.add("copy");
  button.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none"
    stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <g class="sheets"><rect x="8" y="8" width="13" height="13" rx="2"/>
      <path d="M15 5V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h1"/></g>
    <path class="check" d="m4 12 5 5L20 6"/>
  </svg>`;
  let timer;
  function label(text) {
    button.setAttribute("aria-label", text);
    button.title = text;
  }
  function reset() {
    clearTimeout(timer);
    button.classList.remove("copied");
    label("Copy code");
  }
  reset();
  button.addEventListener("click", async () => {
    reset();
    try {
      await navigator.clipboard.writeText(code.textContent.trim());
      button.classList.add("copied");
      label("Copied");
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      label("Code selected. Use your keyboard to copy.");
    }
    timer = setTimeout(reset, 1800);
  });
  return reset;
}
