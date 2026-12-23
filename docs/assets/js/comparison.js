(() => {
  const dialog = document.getElementById("comparison");
  if (!dialog?.showModal) return;

  const pairs = [...document.querySelectorAll("a[data-compare]")];
  const grids = dialog.querySelector(".comparison-grids");
  const controls = dialog.querySelector("footer");
  const [close, previous, next] = dialog.querySelectorAll("button");
  let visible, index;

  function display(position) {
    index = (position + visible.length) % visible.length;
    const pair = visible[index];
    dialog.querySelector("h2").textContent = pair.dataset.compare;
    dialog.querySelector(".volume-tools")?.remove();
    const volume = pair.hasAttribute("data-volume");
    grids.classList.toggle("volume-pair", volume);
    grids.replaceChildren();
    const originals = [...pair.querySelectorAll("img")];
    for (const original of originals) {
      const figure = document.createElement("figure");
      const label = document.createElement("figcaption");
      const image = new Image();
      image.alt = "";
      image.src = original.src;
      label.textContent = original.alt;
      figure.append(image, label);
      grids.append(figure);
    }
    if (volume) {
      // Capture the current figures. The reader can move on while the grids load.
      const figures = [...grids.children];
      import("./volume.js")
        .then(({ showVolumes }) => showVolumes(figures, originals, pair.dataset))
        .catch(error => console.warn("Showing the saved volume images.", error));
    }
    controls.hidden = visible.length < 2;
    controls.querySelector("span").textContent = (index + 1) + " / " + visible.length;
  }

  for (const pair of pairs) {
    pair.setAttribute("aria-haspopup", "dialog");
    pair.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      event.preventDefault();
      visible = pairs.filter((link) => !link.closest("[hidden]"));
      display(visible.indexOf(pair));
      dialog.showModal();
    });
  }
  close.onclick = () => dialog.close();
  function openLinkedVolume() {
    const linked = document.getElementById(location.hash.slice(1));
    if (!dialog.open && linked?.matches("a[data-volume]") && !linked.closest("[hidden]")) linked.click();
  }
  openLinkedVolume();
  window.addEventListener("hashchange", openLinkedVolume);
  previous.onclick = () => display(index - 1);
  next.onclick = () => display(index + 1);
  dialog.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") display(index - 1);
    if (event.key === "ArrowRight") display(index + 1);
  });
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
})();
