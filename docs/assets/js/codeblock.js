import { bindCopy } from "../../browser/copy.js";

document.querySelectorAll(".reading pre.highlight").forEach((pre) => {
  const code = pre.querySelector("code");
  if (!code) return;
  pre.classList.toggle("single-line", !code.textContent.trim().includes("\n"));
  const button = document.createElement("button");
  button.type = "button";
  bindCopy(button, code);
  pre.parentElement.prepend(button);
});
