/* G2S WebAssembly demo · SPDX-License-Identifier: GPL-3.0-or-later */
import { bindCopy } from "./copy.js";
import { startG2SLocalBridge } from "./engine/g2s-bridge.js";

export function configureClients({ workerUrl, algo, threads, variableType }) {
  const $ = (selector) => document.querySelector(selector);
  const button = $("#connect"),
    status = $("#connection-state"),
    language = $("#language"),
    resetCopy = bindCopy($("#copy"), $("#snippet"));
  let bridge, release;
  function update(message, warning = false) {
    status.textContent = message;
    status.classList.toggle("warn", warning);
  }
  function refresh() {
    const es = algo() === "es",
      type = variableType(),
      dt = type === "categorical" ? 1 : 0,
      n = threads();
    $("#client-type").textContent = type;
    bridge?.setMaxThreads(n);
    $("#version-note").textContent = es
      ? "Browser ES requires the experimental Python extension or MATLAB MEX. Released clients support browser QS."
      : "Use a G2S client built with browser support. The local G2S server can stay off.";
    const step = es ? "1.5" : "1.2",
      neighbors = es ? 32 : 50;
    $("#snippet").textContent =
      language.value === "Python"
        ? "import numpy as np\nfrom g2s import run\n\n" +
          "di = np.full(ti.shape, np.nan, dtype=np.float32)\n" +
          'result = run("-sa", "browser", "-a", "' +
          algo() +
          '",\n' +
          '             "-ti", ti, "-di", di, "-dt", [' + dt + '],\n' +
          '             "-n", ' +
          neighbors +
          ', "-k", ' +
          step +
          ', "-s", 1927, "-j", ' +
          n +
          ",\n" +
          '             "-browserOrigin", "' +
          location.origin +
          '")\n' +
          'simulation = result["simulation"]'
        : "di = nan(size(ti), 'single');\n" +
          "result = g2s('-sa', 'browser', '-a', '" +
          algo() +
          "', ...\n" +
          "             '-ti', ti, '-di', di, '-dt', " + dt + ", ...\n" +
          "             '-n', " +
          neighbors +
          ", '-k', " +
          step +
          ", '-s', 1927, '-j', " +
          n +
          ", ...\n" +
          "             '-browserOrigin', '" +
          location.origin +
          "');\n" +
          "simulation = result.simulation;";
    resetCopy();
  }
  function disconnect() {
    bridge?.stop();
    bridge = null;
    release?.();
    release = null;
    button.textContent = "Connect";
    update("Disconnected");
  }
  function connect() {
    button.textContent = "Disconnect";
    bridge = startG2SLocalBridge({
      workerUrl: workerUrl(),
      maxThreads: threads(),
      onStatus: (state, message) => {
        if (state === "waiting" && status.classList.contains("warn")) return;
        if (state === "waiting") update("Waiting for a Python or MATLAB command");
        else if (state === "running") update("Running a client simulation…");
        else if (state === "complete") update("Result sent to the client");
        else update(message, state === "error");
      },
      onProgress: ({ percent }) => update("Client simulation · " + Math.round(percent) + "%"),
    });
  }
  button.disabled = false;
  button.onclick = () => {
    if (bridge) {
      disconnect();
      return;
    }
    if (!navigator.locks) {
      connect();
      return;
    }
    button.disabled = true;
    navigator.locks
      .request("g2s-browser-bridge", { ifAvailable: true }, async (lock) => {
        button.disabled = false;
        if (!lock) {
          update("Another G2S tab is connected. Disconnect it first.", true);
          return;
        }
        connect();
        await new Promise((resolve) => {
          release = resolve;
        });
      })
      .catch((error) => {
        disconnect();
        button.disabled = false;
        update(error.message, true);
      });
  };
  language.onchange = refresh;
  window.addEventListener("pagehide", disconnect);
  return { refresh };
}
