/* G2S browser simulations - SPDX-License-Identifier: GPL-3.0-or-later */
import { G2S } from "./engine/g2s-api.js";

const $ = (selector) => document.querySelector(selector);
const trainingImages = Object.freeze({
  stone: Object.freeze({
    name: "Stone",
    url: "./assets/Stone.png",
    variableType: "continuous",
  }),
  strebelle: Object.freeze({
    name: "Strebelle",
    url: "./assets/Strebelle.png",
    variableType: "categorical",
  }),
});

async function loadTrainingImage(example) {
  const image = new Image();
  image.decoding = "async";
  image.src = example.url;
  await image.decode();

  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const values = new Float32Array(canvas.width * canvas.height);
  for (let index = 0; index < values.length; index += 1) {
    const value = rgba[index * 4] / 255;
    values[index] = example.variableType === "categorical" ? (value >= 0.5 ? 1 : 0) : value;
  }
  return { data: values, shape: [canvas.width, canvas.height] };
}

function randomSeed() {
  const value = new Uint32Array(1);
  crypto.getRandomValues(value);
  return value[0] || 1;
}

function drawResult(data, shape) {
  const canvas = $("#result-canvas");
  const width = shape[0];
  const height = shape[1];
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  const image = context.createImageData(width, height);
  for (let i = 0; i < data.length; i += 1) {
    const shade = Math.round(255 * data[i]);
    image.data.set([shade, shade, shade, 255], i * 4);
  }
  context.putImageData(image, 0, 0);
}

import { chooseBundle } from "./isolation.js";
import { configureClients } from "./clients.js";
const params = new URL(location.href).searchParams;
const algorithms = $("#algorithms"),
  dataset = $("#dataset"),
  count = $("#threads");
const run = $("#run"),
  cancel = $("#cancel"),
  progress = $("#progress"),
  statusText = $("#status");
const radios = [...algorithms.querySelectorAll("input")];
const algo = () => radios.find((r) => r.checked).value;
const saved = new Map();
const key = () => algo() + "/" + dataset.value;
const fmt = new Intl.NumberFormat("en-US");
const names = { es: "Echo Sampling", qs: "QuickSampling" };
const size = () => (dataset.value === "stone" ? 200 : 250);
function info(n) {
  return n + " thread" + (n === 1 ? "" : "s") + " · " + size() + " × " + size();
}
function showStatus(text, done = false) {
  statusText.textContent = text;
  statusText.toggleAttribute("data-done", done);
}
function warn(text = "") {
  $("#error").hidden = !text;
  $("#error").textContent = text;
}

const isolated = await chooseBundle();
const max = isolated ? Math.max(1, Math.min(navigator.hardwareConcurrency || 1, 8)) : 1;
let engine,
  job,
  pending = false,
  aborted = false;
let threaded = isolated;
function workerUrl() {
  return new URL("./engine/g2s-worker.js" + (threaded ? "?threaded=1" : ""), import.meta.url);
}
function setupThreads() {
  count.replaceChildren();
  const limit = threaded ? max : 1;
  for (const n of [1, 2, 4, 8]) if (n <= limit) count.add(new Option(String(n), String(n)));
  count.value = String(Math.max(...Array.from(count.options, (o) => Number(o.value)).filter((n) => n <= 4)));
  $("#mode").hidden = limit > 1;
  $("#mode").textContent = "Single-thread mode";
}
setupThreads();
if (params.get("algorithm") === "qs") radios[1].checked = true;
if (params.get("image") === "strebelle") dataset.value = "strebelle";
const clients = configureClients({
  workerUrl,
  algo,
  threads: () => Number(count.value),
  variableType: () => trainingImages[dataset.value].variableType,
});

function render() {
  const example = trainingImages[dataset.value],
    item = saved.get(key());
  const name = names[algo()];
  document.title = "G2S · " + name;
  $("#method-name").textContent = name;
  $("#training-preview").src = example.url;
  $("#training-preview").alt = example.name + " training image";
  $("#training-note").textContent = example.name + " · " + example.variableType;
  $("#run-info").textContent = info(item?.threads ?? Number(count.value));
  $("#time").textContent = item
    ? item.ms < 1000
      ? Math.round(item.ms) + " ms"
      : (item.ms / 1000).toFixed(2) + " s"
    : "—";
  if (item) {
    drawResult(item.data, item.shape);
    $("#result-canvas").setAttribute(
      "aria-label",
      name + " result from " + example.name + ", seed " + item.seed,
    );
    showStatus("Complete", true);
    $("#result-note").textContent =
      "Seed " + item.seed + " · " + fmt.format(item.data.length) + " values traced to the training image";
  } else {
    $("#result-canvas").width = size();
    $("#result-canvas").height = size();
    showStatus("Ready");
    $("#result-note").textContent = "Ready to simulate.";
  }
  warn(item?.warning);
  $("#run span").textContent = item ? "Run again" : "Run simulation";
  clients.refresh();
}
function busy(value) {
  pending = value;
  algorithms.disabled = dataset.disabled = run.disabled = value;
  count.disabled = value || count.options.length === 1;
  run.hidden = value;
  cancel.hidden = !value;
  progress.hidden = !value;
  progress.value = 0;
  $(".screen").classList.toggle("busy", value);
  $(".screen").setAttribute("aria-busy", String(value));
}
function verify(result, training, seed) {
  const sim = result.getArray("simulation"),
    idx = result.getArray("index").data;
  if (sim.data.length !== training.data.length || idx.length !== training.data.length)
    throw Error("Unexpected output dimensions.");
  let signature = 0;
  for (let i = 0; i < idx.length; i++) {
    if (sim.data[i] !== training.data[idx[i]]) throw Error("Cell " + i + " differs from its source value.");
    signature = (Math.imul(signature, 31) + idx[i]) >>> 0;
  }
  const expected = dataset.value === "stone" ? 0xaf0caebe : 0xcc0278bb;
  const differs = algo() === "es" && seed === 1927 && signature !== expected;
  return {
    data: sim.data,
    shape: sim.shape,
    ms: result.durationMs,
    threads: Number(result.metadata.effective_threads),
    seed,
    warning: differs ? "The source indices differ from the native reference on this device." : "",
  };
}
async function compute(training, seed) {
  engine ||= await G2S.create({ workerUrl: workerUrl(), maxThreads: Number(count.value) });
  if (aborted) throw new DOMException("Cancelled", "AbortError");
  const threads = Number(count.value);
  engine.setMaxThreads(threads);
  job = engine.createJob();
  const spec = { shape: training.shape, variableTypes: [trainingImages[dataset.value].variableType] };
  job.loadArray("trainingImage", training.data, spec);
  job.loadArray("destination", new Float32Array(training.data.length).fill(NaN), spec);
  job.configure(
    algo(),
    algo() === "es"
      ? { threads, es: { "-s": String(seed) } }
      : { threads, candidates: 1.2, neighbors: [50], mode: "vector", seed },
  );
  job.onProgress(({ percent }) => {
    progress.value = Number(percent) || 0;
    showStatus("Running " + Math.round(progress.value) + "%");
  });
  return job.run();
}
async function simulate(seed) {
  if (pending) return;
  aborted = false;
  busy(true);
  warn();
  showStatus("Starting…");
  $("#result-note").textContent = "Running " + names[algo()] + " · seed " + seed;
  try {
    const training = await loadTrainingImage(trainingImages[dataset.value]);
    let result;
    try {
      result = await compute(training, seed);
    } catch (e) {
      if (aborted || !threaded || progress.value > 0) throw e;
      console.warn("Threaded worker failed during startup.", e);
      engine?.dispose();
      engine = null;
      threaded = false;
      setupThreads();
      showStatus("Retrying on one thread…");
      result = await compute(training, seed);
    }
    if (aborted) throw new DOMException("Cancelled", "AbortError");
    saved.set(key(), verify(result, training, seed));
    render();
  } catch (e) {
    engine?.dispose();
    engine = null;
    render();
    if (aborted || e.name === "AbortError") {
      showStatus(saved.has(key()) ? "Previous result" : "Cancelled");
      $("#result-note").textContent =
        "Run cancelled. " + (saved.has(key()) ? "Showing the last result." : "");
    } else {
      showStatus("Stopped");
      warn(e.message || "Simulation failed. Please try again.");
    }
  } finally {
    job = null;
    busy(false);
  }
}
function selectExample() {
  // Reload the same example when switching between the two WebAssembly builds.
  const link = $("#thread-mode");
  const target = new URL(location.href);
  if (params.get("single") === "1") {
    target.searchParams.delete("single");
    link.textContent = "Restore automatic thread selection";
  } else {
    target.searchParams.set("single", "1");
  }
  target.searchParams.set("algorithm", algo());
  target.searchParams.set("image", dataset.value);
  link.href = target.href;
  render();
  if (!saved.has(key())) void simulate(1927);
}
run.onclick = () => simulate(randomSeed() & 0x7fffffff);
cancel.onclick = () => {
  aborted = true;
  job?.cancel();
};
algorithms.onchange = dataset.onchange = selectExample;
count.onchange = () => {
  clients.refresh();
  run.querySelector("span").textContent = "Run simulation";
};
busy(false);
selectExample();
