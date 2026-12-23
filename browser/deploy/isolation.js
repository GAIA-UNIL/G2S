/* G2S WebAssembly demo · SPDX-License-Identifier: GPL-3.0-or-later */
const sw = new URL("coi-serviceworker.js", import.meta.url);
const scope = new URL("./", sw).href;
const reloadKey = "g2s-isolation:" + scope;

function canShareMemory() {
  return self.crossOriginIsolated === true && typeof SharedArrayBuffer !== "undefined";
}

async function register() {
  const registration = await navigator.serviceWorker.register(sw, {
    scope,
    updateViaCache: "none",
  });
  if (registration.scope !== scope) throw new Error("Unexpected service worker scope");
  if (navigator.serviceWorker.controller?.scriptURL === sw.href) return;
  await new Promise((resolve) => {
    const onChange = () => {
      if (navigator.serviceWorker.controller?.scriptURL !== sw.href) return;
      navigator.serviceWorker.removeEventListener("controllerchange", onChange);
      resolve();
    };
    navigator.serviceWorker.addEventListener("controllerchange", onChange);
    onChange();
  });
}

export async function chooseBundle() {
  if (new URL(location.href).searchParams.get("single") === "1") return false;
  if (canShareMemory()) {
    try {
      sessionStorage.removeItem(reloadKey);
    } catch {
      /* Storage is optional. */
    }
    return true;
  }
  if (!isSecureContext || !navigator.serviceWorker || !("crossOriginIsolated" in self)) return false;
  let timeout;
  try {
    // At most one reload per attempt. Only the test directory is controlled.
    if (sessionStorage.getItem(reloadKey) || navigator.serviceWorker.controller?.scriptURL === sw.href)
      return false;
    await Promise.race([
      register(),
      new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error("Service worker activation timed out")), 8000);
      }),
    ]);
    sessionStorage.setItem(reloadKey, "1");
    location.reload();
    // Never start a job on the page being replaced.
    await new Promise(() => {});
  } catch (error) {
    console.warn("Using the single-threaded build.", error);
    return false;
  } finally {
    clearTimeout(timeout);
  }
}
