// Each PNG is a tiled stack of horizontal sections in increasing z order.
// The last row may have unused tiles. Decode only when the comparison opens.
async function loadVolume({ shape, slices, continuous }, scalar = false) {
  const [nx, ny, nz] = shape.split(",").map(Number);
  const image = new Image();
  image.src = scalar ? continuous : slices;
  await image.decode();
  const width = image.naturalWidth, height = image.naturalHeight;
  const columns = width / nx;
  if (![nx, ny, nz, columns].every(n => Number.isInteger(n) && n > 0) ||
      Math.ceil(nz / columns) * ny !== height) {
    throw new Error("Slice layout does not match " + shape);
  }

  const buffer = document.createElement("canvas");
  buffer.width = width;
  buffer.height = height;
  const ctx = buffer.getContext("2d");
  ctx.drawImage(image, 0, 0);
  const pixels = ctx.getImageData(0, 0, width, height).data;
  const data = new Uint8Array(nx * ny * nz);
  const roof = scalar ? null : new Uint16Array(nx * ny);
  for (let z = 0; z < nz; z++) {
    const start = Math.floor(z / columns) * ny * width + (z % columns) * nx;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const value = pixels[4 * (start + y * width + x)];
        data[(z * ny + y) * nx + x] = value;
        if (roof && value) roof[y * nx + x] = z;
      }
    }
  }
  return { data, roof, nx, ny, nz };
}

// Use the very same colours for the legend, the training grid and the result.
function makePalette(bar) {
  const stops = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];
  const ctx = bar.getContext("2d");
  const gradient = ctx.createLinearGradient(0, 0, bar.width, 0);
  stops.forEach((color, i) => gradient.addColorStop(i / (stops.length - 1), color));
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, bar.width, 1);
  return ctx.getImageData(0, 0, bar.width, 1).data;
}

// Cast one ray per pixel. Continuous grids show the exposed section at
// its original colour. Only categorical grids have a transparent background facies.
function renderVolume({ data, roof, nx, ny, nz }, rgba, size, azimuth, elevation, fraction, palette) {
  // A shared slider reveals the same relative depth in grids of different sizes.
  const cut = Math.round(fraction * (ny - 1));
  const extent = Math.max(nx, ny, nz);
  const a = azimuth * Math.PI / 180, e = elevation * Math.PI / 180;
  const ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
  const vx = sa * ce, vy = -ca * ce, vz = se;
  const distance = extent * 2.1;
  let left = Infinity, right = -Infinity, top = -Infinity, bottom = Infinity;
  // Fit the visible part of the box to the canvas, including after a cut.
  for (const x of [-nx/2, nx/2]) for (const y of [(cut-ny)/2, (ny-cut)/2]) for (const z of [-nz/2, nz/2]) {
    const k = distance / (distance - x*vx - y*vy - z*vz);
    const u = k*(x*ca + y*sa), v = k*(-x*sa*se + y*ca*se + z*ce);
    left = Math.min(left, u);
    right = Math.max(right, u);
    bottom = Math.min(bottom, v);
    top = Math.max(top, v);
  }
  const scale = Math.max(right-left, top-bottom) * 1.055 / size;
  const u0 = (left+right-size*scale)/2, v0 = (top+bottom+size*scale)/2;
  const ox = nx/2 + vx*distance, oy = (ny+cut)/2 + vy*distance, oz = nz/2 + vz*distance;

  for (let row = 0; row < size; row++) {
    const v = v0 - (row+0.5)*scale;
    for (let col = 0; col < size; col++) {
      const u = u0 + (col+0.5)*scale;
      const dx = (u*ca-v*sa*se)/distance - vx || 1e-10;
      const dy = (u*sa+v*ca*se)/distance - vy || 1e-10;
      const dz = v*ce/distance - vz || 1e-10;
      const sx = dx > 0 ? 1 : -1, sy = dy > 0 ? 1 : -1, sz = dz > 0 ? 1 : -1;
      const tx = ((sx > 0 ? 0 : nx)-ox)/dx;
      const ty = ((sy > 0 ? cut : ny)-oy)/dy;
      const tz = ((sz > 0 ? 0 : nz)-oz)/dz;
      const near = Math.max(tx, ty, tz);
      const far = Math.min(((sx > 0 ? nx : 0)-ox)/dx, ((sy > 0 ? ny : cut)-oy)/dy, ((sz > 0 ? nz : 0)-oz)/dz);
      if (near >= far) continue;
      let t = near + 1e-6;
      let x = Math.floor(ox+dx*t), y = Math.floor(oy+dy*t), z = Math.floor(oz+dz*t);
      let axis = near === tz ? 2 : (near === tx ? 0 : 1);
      if (palette) {
        const color = 4 * data[(z*ny+y)*nx+x];
        const r = 4 * (row*size+col);
        rgba[r] = palette[color];
        rgba[r+1] = palette[color+1];
        rgba[r+2] = palette[color+2];
        rgba[r+3] = 255;
        continue;
      }
      const ix = Math.abs(1/dx), iy = Math.abs(1/dy), iz = Math.abs(1/dz);
      let nextX = (x+(sx > 0 ? 1 : 0)-ox)/dx;
      let nextY = (y+(sy > 0 ? 1 : 0)-oy)/dy;
      let nextZ = (z+(sz > 0 ? 1 : 0)-oz)/dz;
      while (t < far - 1e-7) {
        if (data[(z*ny+y)*nx+x]) {
          // Light exposed tops and shade recessed faces by distance from the cut.
          const shade = axis === 2 ? (sz < 0 ? 0.98 : 0.5) : axis === 1 ? 0.83 : 0.69;
          const depth = (t-near)*160/extent;
          const ambient = z >= roof[y*nx+x] ? 1 : 0.23 + 0.77*Math.exp(-depth/13);
          const light = shade * (1-0.05*(1-z/nz)) * ambient;
          const r = 4*(row*size+col);
          rgba[r] = 19 + 217*light;
          rgba[r+1] = 36 + 207*light;
          rgba[r+2] = 58 + 192*light;
          rgba[r+3] = 255;
          break;
        }
        if (nextX < nextY && nextX < nextZ) { x += sx; t = nextX; nextX += ix; axis = 0; }
        else if (nextY < nextZ) { y += sy; t = nextY; nextY += iy; axis = 1; }
        else { z += sz; t = nextZ; nextZ += iz; axis = 2; }
      }
    }
  }
}

export async function showVolumes(figures, originals, { camera = "32,25", range } = {}) {
  const current = () => figures[0].isConnected && !figures[0].closest("dialog:not([open])");
  if (!current()) return;
  const volumes = await Promise.all(originals.map(image => loadVolume(image.dataset)));
  let continuous, palette, showContinuous = false;
  if (range && current()) {
    try {
      continuous = await Promise.all(originals.map(image => loadVolume(image.dataset, true)));
    } catch (error) {
      console.warn("Showing the categorical variable only.", error);
    }
  }
  if (!current()) return;
  const [initialAzimuth, initialElevation] = camera.split(",").map(Number);
  let azimuth = initialAzimuth, elevation = initialElevation, frame, timeout;
  const tools = document.createElement("div");
  tools.className = "volume-tools";
  tools.innerHTML = '<span>Drag to rotate the view</span><label>Cutaway <input type="range" min="0" max="100" value="0"><output>0%</output></label><button type="button">Flip</button><button type="button">Reset</button>';
  const cut = tools.querySelector("input"), amount = tools.querySelector("output");
  const [flip, reset] = tools.querySelectorAll("button");

  // All canvases share a camera and cut plane. The original images stay in
  // place until every volume has loaded and rendered successfully.
  const views = figures.map((figure, index) => {
    const canvas = document.createElement("canvas");
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", originals[index].alt + ". Drag or use arrow keys to rotate the view.");
    const ctx = canvas.getContext("2d");
    let drag;
    canvas.onpointerdown = event => {
      canvas.setPointerCapture(event.pointerId);
      drag = { x: event.clientX, y: event.clientY, azimuth, elevation };
    };
    canvas.onpointermove = event => {
      if (!drag || !canvas.hasPointerCapture(event.pointerId)) return;
      azimuth = drag.azimuth - (event.clientX - drag.x) * 180 / canvas.clientWidth;
      elevation = drag.elevation + (event.clientY - drag.y) * 120 / canvas.clientHeight;
      update();
    };
    canvas.onlostpointercapture = () => { drag = null; };
    canvas.onkeydown = event => {
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      if (event.key === "ArrowLeft") azimuth -= 10;
      if (event.key === "ArrowRight") azimuth += 10;
      if (event.key === "ArrowUp") elevation += 5;
      if (event.key === "ArrowDown") elevation -= 5;
      update();
    };
    const size = Math.min(960, Math.max(480, Math.round(figure.clientWidth * 2)));
    return { figure, canvas, ctx, size };
  });

  function draw(moving = false) {
    if (!current()) return;
    const grids = showContinuous ? continuous : volumes;
    for (const [index, view] of views.entries()) {
      const size = moving ? 288 : view.size;
      if (view.canvas.width !== size) view.canvas.width = view.canvas.height = size;
      const image = view.ctx.createImageData(size, size);
      renderVolume(grids[index], image.data, size, azimuth, elevation, cut.valueAsNumber / 100,
                   showContinuous ? palette : null);
      view.ctx.putImageData(image, 0, 0);
    }
  }
  function update() {
    elevation = Math.max(-85, Math.min(85, elevation));
    amount.value = cut.value + "%";
    cancelAnimationFrame(frame);
    clearTimeout(timeout);
    frame = requestAnimationFrame(() => draw(true));
    timeout = setTimeout(() => draw(), 140);
  }
  cut.onkeydown = event => event.stopPropagation();
  cut.oninput = update;
  flip.onclick = () => { azimuth += 180; update(); };
  reset.onclick = () => {
    azimuth = initialAzimuth;
    elevation = initialElevation;
    cut.value = 0;
    update();
  };

  if (continuous) {
    const row = document.createElement("div");
    row.className = "volume-variable";
    row.innerHTML = '<div role="group" aria-label="Displayed variable"><button type="button">Continuous</button><button type="button">Categorical</button></div><div class="volume-scale"><canvas width="256" height="1" aria-hidden="true"></canvas></div><span>Showing category 1</span>';
    const [values, categories] = row.querySelectorAll("button");
    const scale = row.querySelector(".volume-scale");
    const [low, high] = range.split(",");
    scale.prepend(low);
    scale.append(high);
    palette = makePalette(scale.querySelector("canvas"));
    function selectVariable(scalar) {
      showContinuous = scalar;
      values.setAttribute("aria-pressed", String(scalar));
      categories.setAttribute("aria-pressed", String(!scalar));
      scale.hidden = !scalar;
      row.querySelector("span").hidden = scalar;
    }
    values.onclick = () => { selectVariable(true); draw(); };
    categories.onclick = () => { selectVariable(false); draw(); };
    selectVariable(true);
    tools.prepend(row);
  }

  draw();
  for (const { figure, canvas } of views) {
    figure.querySelector("img").hidden = true;
    figure.prepend(canvas);
  }
  figures[0].parentElement.after(tools);
}
