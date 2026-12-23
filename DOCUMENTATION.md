# G2S Maintenance Documentation

## QS WebAssembly architecture

The browser target is intentionally a small QS-only layer rather than a second server implementation. `src/qs.cpp` keeps the existing native CLI and adapters; `include/qsCore.hpp` and `src/qsCore.cpp` provide the reusable in-memory request/result entry point; `src/qsWasmBindings.cpp` translates typed JavaScript values into that entry point. `G2S_BROWSER_BUILD` isolates MEMFS cleanup and single-thread FFTW planning changes from native builds.

`browser/src/g2s-api.js` exposes `G2S.create()`, jobs, typed array loading, typed configuration, Promise-based execution, progress callbacks, cancellation, and result access. `browser/src/g2s-worker.js` owns the Emscripten module and all simulation work. Cancellation terminates that worker; a later run creates a clean worker. `browser/src/g2s-bridge.js` keeps the page available between commands and translates interface manifests into the typed API.

The initial supported browser set is current Chrome/Chromium and Firefox. Safari is not a release gate. The Wasm target is CPU-only and excludes ZeroMQ, CUDA, OpenCL, distributed execution, autosave, and server tasking. It emits a single-thread compatibility artifact and a separate OpenMP/pthread artifact because Emscripten cannot provide runtime thread fallback in one binary.

The pthread artifact uses an eight-worker pool and the existing QS path-level OpenMP regions. FFTW planning and execution remain internally single-threaded to avoid nested parallelism. `src/wasmOpenMpMicrotask.cpp` is linked only into this artifact and extends the pinned Emscripten OpenMP dispatcher for QS regions that capture more than its stock 15-argument WebAssembly limit. Native builds do not compile this file.

### Reproducible browser build

The build requires emsdk 6.0.3. `build/wasm-build/Makefile` rejects another `emcc` version. `build/wasm-build/fetch_fftw.sh` downloads FFTW 3.3.11 and verifies SHA-256 `5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1` before building float/static FFTW without Fortran, OpenMP, or FFTW threads. The loopback listener vendors cpp-httplib v0.50.1 under `include_interfaces/third_party/cpp-httplib/` with its MIT license.

Run:

```sh
source /path/to/emsdk/emsdk_env.sh
make -C build wasm
make -C browser/test transport
python3 browser/serve.py
```

`make -C build wasm-single` and `make -C build wasm-threaded` build either artifact independently. `browser/serve.py` supplies `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, and `Cross-Origin-Resource-Policy: same-origin`; the pthread artifact cannot run without a cross-origin-isolated page and `SharedArrayBuffer`.

The Python interface must also be rebuilt and reinstalled from this checkout before using `-sa browser`:

```sh
make -C build python
python3 -m pip install --force-reinstall build/python-build/dist/g2s-*.whl
```

If an example reports that the ordinary G2S server is offline, first confirm that Python is not importing an older wheel.

Then open `/test/smoke.html?threaded=1` from that server to exercise four-thread execution, progress, cancellation, worker recreation, and ten sequential simulations. `browser/dist`, downloaded FFTW sources, intermediate libraries, and native test binaries are generated and ignored.

### JavaScript API

Inputs must be `Float32Array` objects with positive `shape` values and one variable type (`"continuous"` / `0` or `"categorical"` / `1`) per interleaved variable:

```js
const engine = await G2S.create({
  workerUrl: new URL("./g2s-worker.js?threaded=1", import.meta.url),
  maxThreads: 4
});
const job = engine.createJob();
job.loadArray("trainingImage", trainingData, {
  shape: [width, height], variableTypes: ["categorical"]
});
job.loadArray("destination", destinationData, {
  shape: [width, height], variableTypes: ["categorical"]
});
job.configure("qs", { candidates: 2, neighbors: [40], seed: 123, threads: 4 });
job.onProgress(({ percent, message }) => updateProgress(percent, message));
const result = await job.run();
const simulation = result.getArray("simulation").data;
const index = result.getArray("index").data;
```

Calling `job.cancel()` rejects the current Promise with `AbortError`. The engine remains reusable and creates a clean worker for the next run.

Direct consumers that omit `workerUrl` receive the single-thread compatibility worker. The supplied bridge page performs the cross-origin-isolation check and threaded worker selection automatically.

The bridge page chooses `g2s-qs-pthreads.mjs` when `crossOriginIsolated` is true and otherwise uses `g2s-qs.mjs`. Its spinner defaults to four, is bounded by `navigator.hardwareConcurrency` and the eight-worker build pool, and can be changed between jobs. Python/MATLAB `-j` values retain their native interpretation: an integer requests that count, a non-integer scales the browser capacity, and a non-positive value requests the maximum. Results include `requested_threads`, `effective_threads`, and `browser_max_threads`; a clamped request also includes `thread_warning`.

Progress comes from the existing QS simulation reporting callback. The browser shows it immediately and forwards updates to the loopback listener at a throttled rate, so the page and Python/MATLAB observe the same measured simulation progress without flooding HTTP.

### On-demand loopback protocol

`include_interfaces/interfaceTemplate.hpp` branches to `src_interfaces/browserTransport.cpp` only for `-sa browser` (or `web`). Python wheels and MATLAB MEX builds compile this same source. The listener binds only `127.0.0.1`, fails when its port is already occupied, and exists only for the duration of one synchronous command. The preloaded page continues polling after the listener disappears, so later commands require no page reload or click.

The default listener is `http://127.0.0.1:8129`; browser mode accepts any page origin by default and echoes the requesting origin in CORS responses. `-browserOrigin` can restrict an individual command to one exact origin. Each command creates a random session ID and 192-bit nonce. After session discovery, every request must provide protocol version 1, that session ID, and that nonce. The listener answers preflight and Chromium Local Network Access negotiation; the browser requests `targetAddressSpace: "loopback"` where supported and otherwise uses ordinary CORS for Firefox. Known public page origins include `https://www.mgravey.com` and `https://mps-online.mathieu-1cc.workers.dev`.

Protocol v1 uses these endpoints:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/v1/session` | discover protocol, session, nonce, and algorithm |
| `GET` | `/v1/job` | retrieve the typed job manifest |
| `GET` | `/v1/arrays/{id}` | retrieve one float32 input body |
| `GET` | `/v1/control` | heartbeat and cancellation state |
| `POST` | `/v1/progress` | deliver throttled progress |
| `POST` | `/v1/results/{id}` | upload one validated result body |
| `POST` | `/v1/complete` | finish with duration and metadata |
| `POST` | `/v1/error` | finish with a structured browser error |

Array dimensions, variable counts, element counts, encodings, and byte lengths are checked before allocation or conversion. Bodies are canonical cell-major, interleaved-variable, little-endian 32-bit values. Integer result maps retain their `uint32` or `int32` encoding while using the same four-byte transport body. `.bgrid` is not a bridge format because it contains native-width fields.

The default connection and heartbeat timeout is 30 seconds. `-TO` replaces it; `-noTO` cannot disable the finite browser timeout. A missing page, denied local-network request, wrong origin/session/nonce, browser error, or lost heartbeat returns an interface error rather than waiting indefinitely. A running simulation may exceed the timeout as long as the page continues its one-second control heartbeat.

For production HTTPS hosting, include `http://127.0.0.1:8129` in `connect-src` and configure the production host to return the same COOP/COEP headers as `browser/serve.py`. Retest in both Chrome and Firefox because local-network permission policies are browser-controlled and may change. Use `-browserOrigin https://host[:port]` only when an exact-origin restriction is desired; do not broaden the listener bind address.

## Documentation design

The overview and QuickSampling guide pair the 250 × 250 Strebelle training image with a saved browser QS result. The preview uses categorical data, 50 neighbours, `k = 1.2`, seed 1927 and four threads. The Echo Sampling guide shows Stone. Keep each pair at the same scale and grayscale range. Update `docs/_data/simulations.yml` and the images under `docs/assets/images/` together. The saved preview loads immediately. The code opens by default on wide screens. The simulation runs when the visitor opens the demo.

At 1200 px and above the layout uses the same 220 px sidebar on every page, within a frame up to 1430 px wide. Articles are limited to 880 px and prose to 720 px. Pages with `toc: true` use **On this page** for heading links and show a search field for long lists. Below 1200 px the section list becomes a sticky menu. At 950 px and below **Contents** replaces the sidebar. The header switch saves the reader's theme preference.

Use `docs/_includes/selector.html` for language and platform groups. The installation instructions, code samples and browser client share preferences via `docs/assets/js/tabManager.js`. An explicit section link reveals its language and platform. A Python-only example keeps its label and leaves the saved choice intact. The copy icon in the guides and the simulator uses `browser/deploy/copy.js`.

Keep the existing page paths, aliases and section IDs when updating the navigation. The site root redirects to `briefOverview.html`. The simulation lives under `browser/` and loads its WebAssembly only when visited. To check a change, follow the [local preview instructions](README.md#preview-the-documentation). Check both themes, the narrow Contents menu, a code example, and the single-thread and multithreaded demos before publishing.

## Static deployment package

[The static demo](browser/deploy/README.md) runs Echo Sampling and QuickSampling locally on Stone and Strebelle. The optional connection to Python or MATLAB starts when the visitor chooses **Connect**. Browser ES requires a compatible experimental client. The local G2S server supports larger grids and additional options.

The Pages build runs `docs/sync_examples.sh`, which calls `docs/sync_browser.sh`. The latter copies the required assets and extracts the demo body from `browser/deploy/index.html`. The standalone page and the Jekyll layout share `common.css` and `theme.js`. Put site-specific rules in `docs/assets/css/g2s.css` and simulator-specific rules in `browser/deploy/demo.css`.

Static hosts can provide COOP and COEP headers directly. On GitHub Pages, the demo attempts to enable shared memory with a service worker scoped to its own directory. On first use the page may reload once. Without isolation it runs in single-thread mode. Keep the script and Wasm assets under the demo path and allow `http://127.0.0.1:8129` in the demo's `connect-src` for the optional bridge. The documentation keeps analytics off the simulation page.

## Homebrew server formula

Homebrew reads [the separate tap](https://github.com/open-geocomputing/homebrew-brew/blob/master/Formula/g2s.rb). The [local proposal](build/g2s-package/g2s-brew/g2s.rb) pins the commit used by the [1.0.1 Python publication workflow](https://github.com/GAIA-UNIL/G2S/actions/runs/42994593174) because there is no matching server release tag. The optional `--HEAD` source follows `master`, which includes Echo Sampling. Keep the 1.1.0 development snapshot out of the stable channel until release.

The proposal builds the CPU server and uses `build/algosName.config` to install each native worker once, preserving its aliases. CUDA, Intel/MKL, distributed QS and pyDev remain source-build options. The formula uses the launcher from the selected archive, so launcher changes here require a new source revision to reach the tap.

To prepare a candidate, run the following from the repository root with a published Git ref available locally. This example reproduces the first proposal with Echo Sampling.

```sh
build/g2s-package/g2s-brew/make-recipe.sh f679a8ec079f73fac267aae911f150b4b48f1b09
ruby -c build/g2s-package/g2s-brew/out/Formula/g2s.rb
```

The script pins the full commit, checks the archive's version against Git, and hashes that same download. It only writes the ignored `out/Formula/g2s.rb`. Review the diff against the tap's `Formula/g2s.rb`. Test the candidate in a disposable tap with `brew install --build-from-source`, `brew test`, `brew linkage --test` and `brew audit --strict` using its fully qualified name. The proposed test checks the launcher, worker registry and native sampling without starting a server or touching shared job data.

### Hosting Homebrew bottles on GitHub

The proposed migration uses [Homebrew’s tap workflows](https://docs.brew.sh/How-to-Create-and-Maintain-a-Tap) in [open-geocomputing/homebrew-brew](https://github.com/open-geocomputing/homebrew-brew). GitHub Actions builds the precompiled packages (bottles) and publishes them to [GitHub Releases in the tap](https://github.com/open-geocomputing/homebrew-brew/releases) after review. GitHub Pages continues to serve the installation guide.

1. Add the test and manual publish workflows to the tap’s default branch, `master`. Then open a separate pull request for the formula update. Remove the old Linux bottle block when changing the version.
2. Wait for `brew test-bot` to build and test the stable formula on Apple Silicon macOS and x86-64 Linux. Review the pull request and leave it open.
3. Run the tap’s `brew pr-pull` workflow on `master` with the pull request number and the exact reviewed head commit SHA. It publishes the bottles under a versioned release such as `g2s-1.0.1` and pushes the formula with the release URL and checksums. The `--HEAD` build continues to compile from source.
4. On a clean runner for each platform, run `brew install open-geocomputing/brew/g2s` and `brew test open-geocomputing/brew/g2s`. Confirm the install log downloads from the tap’s GitHub release and pours the bottle. A source build can also pass the test.

Retire the custom bottle host after those checks pass. Users with an old tap checkout need to run `brew update` to pick up the new download location. Previously pinned copies of the old formula still reference the old host.

## Generated Python build tree

`build/python-build/preprocess` creates a local packaging mirror by copying the repository `src`, `include`, `src_interfaces`, and `include_interfaces` trees into `build/python-build/`.

Those copied directories are generated build inputs, not source of truth. They are ignored by git and may be deleted at any time. The `preprocess` target removes the generated mirror before copying fresh files so stale local headers or source files are not mixed with current repository code.

When reviewing, debugging, or changing G2S code, use the repository-level source and header trees. Do not treat ignored files under `build/python-build/src`, `build/python-build/include`, `build/python-build/src_interfaces`, `build/python-build/include_interfaces`, or the local `build/python-build/jsoncpp` clone as canonical project source.

The `wheel` target builds directly from this prepared tree with `python -m build --wheel`. This is important on Windows: the separately compiled `build/python-build/libzmq` directory is not copied into an intermediate source distribution, so the direct build can link its import library and bundle its DLL. `setup_Win_compile_all.bat` publishes the absolute dependency location through `G2S_LIBZMQ_ROOT` when it runs in GitHub Actions.

The production wheel matrix covers CPython 3.9–3.14 and free-threaded CPython 3.14t. Linux Python 3.9 runs on Ubuntu 22.04 so `actions/setup-python` can install it; all Linux wheels still compile inside manylinux 2.28. The free-threaded manylinux interpreter lives at `/opt/python/cp314-cp314t/bin/python`. The TestPyPI matrix additionally probes `3.15-dev` with pre-release dependencies and `continue-on-error`; this preview job does not imply production support before Python 3.15 reaches its final release. Apple Silicon jobs force an `arm64` compile and an honest `macosx_11_0_arm64` wheel tag rather than the previous `universal2` tag on an arm64-only extension.

### Python concurrency

Each `g2s.run` call creates an `InterfaceTemplatePython3`, saved interpreter thread state, ZeroMQ context/socket, and input/output maps of its own. `sendMessage` and `receiveMessage` in the shared interface delegate to the binding; Python uses a scoped guard to detach during blocking socket operations. The guard preserves the existing detached polling state and restores attached state after socket exceptions. MATLAB and R retain their existing socket behavior through the default hooks. Python cleanup restores the thread before touching references or returning an exception.

Input objects are retained for the duration of the call, with immutable snapshots of list-valued parameters. The `-dt` normalization owns its temporary arrays and does not steal references from caller containers. Shared NumPy buffers are read without a process-wide lock, so callers must not mutate or resize them while a call uses them.

The single-phase extension initializer declares `Py_MOD_GIL_NOT_USED` on free-threaded builds, and `setup.py` defines `Py_GIL_DISABLED` from `sysconfig` for the Windows compiler. This follows the [CPython extension porting guidance](https://docs.python.org/3.14/howto/free-threading-extensions.html). Free-threaded builds use their own ABI and must be rebuilt separately from regular CPython wheels.

Both publication workflows run `python build/python-build/tests/test_concurrency.py` against the installed wheel before uploading it. Its loopback ROUTER fixture holds replies at status, upload, submission, and download gates until four independent clients arrive. This verifies overlapping requests and correct per-call results without depending on a simulation executable. It also tests worker exceptions and asynchronous/legacy paths, and requires `sys._is_gil_enabled()` to remain false on a free-threaded interpreter without forcing `PYTHON_GIL=0`.

Wheel preprocessing downloads `zmq.h` from libzmq 4.3.5 because pyzmq's installed include directories are not guaranteed to contain the C header. The Windows libzmq configuration supplies CMake's 3.5 compatibility policy floor for CMake 4 runners. Shared headers use portable constants instead of the non-standard `M_PI` macro, which is unavailable in a default MSVC compilation. Package version loading uses `module_from_spec()` plus `exec_module()`, which remains available on Python 3.15.

## Native Echo Sampling

The server names `es`, `ES` and `EchoSampling` select the native `es` executable. Build the server, algorithm and registry from the repository root with `make -C build g2s_server es algoNames`. Restart the server from the updated build. A Python call with an existing G2S client looks like this.

```python
import numpy as np
from g2s import g2s

z, y, x = np.indices((12, 24, 32))
ti = (np.sin(x / 4 + z / 3) + np.cos(y / 3 - z / 4) > 0).astype(np.float32)
di = np.full_like(ti, np.nan)
di[:8, 8, 10] = ti[:8, 8, 10]
result = g2s("-a", "es", "-ti", ti, "-di", di, "-dt", [1],
             "-n", 16, "-M", 8, "-R", 8, "-k", 1.5, "-s", 731, "-j", 4, "-rmax", 6)
simulation, indices = result["simulation"], result["indexmap"]
```

Use one fully informed, finite training image (TI) and one destination image (DI) of the same rank. Each image has one continuous (`-dt [0]`) or categorical (`-dt [1]`) variable. The native image reader supports 1 to 16 spatial axes. The last NumPy axis varies fastest, as in `(y, x)` or `(z, y, x)`. TI and DI sizes may differ along any axis. Finite DI values stay fixed and NaNs request simulation. A simulated cell's `indexmap` entry indexes `ti.ravel()` from zero. Hard and masked cells carry the unsigned sentinel `4294967295`.

This 13D example has two positions along every axis, giving 8,192 cells. The rank comes from the input arrays.

```python
shape = (2,) * 13
ti = np.random.default_rng(42).random(shape, dtype=np.float32)
di = np.full(shape, np.nan, np.float32)
di.flat[0], di.flat[-1] = ti.flat[0], ti.flat[-1]
result = g2s("-a", "es", "-ti", ti, "-di", di, "-dt", [0],
             "-n", 8, "-M", 6, "-R", 2, "-alpha", 1, "-penalty", 0.1,
             "-s", 731, "-j", 4, "-silent")
assert result["simulation"].shape == result["indexmap"].shape == shape
```

| Option | Default | Meaning |
| --- | --- | --- |
| `-n` | 32 | Maximum number of informed neighbors, nearest first |
| `-M` | 8 | Number of ranked TI locations retained per cell |
| `-R` | 8 | Extra random TI proposals per nonempty propagated set |
| `-R-adaptive` | 0 | Up to 32 additional random draws when the best ordinary candidate scores above the threshold |
| `-adaptive-batch` | off | Recheck after each batch of 1 to `-R-adaptive` draws, accounting for observations outside the TI support |
| `-es-device-rng` | off | CUDA only. Generate ordinary proposals and tie salts on the GPU, changing the seeded realization |
| `-storage` | `fast` | [Output compression](#cache-keys-and-output-files) for new results. Choose `fast`, `stored` or `compact` |
| `-adaptive-threshold` | 0 | Finite nonnegative score threshold. Requires a positive `-R-adaptive` |
| `-k` | 1.5 | Select zero-based rank `floor(U * k)` for uniform U in [0, 1), capped at the last available rank |
| `-s`, `-j` | clock seed, 1 worker | Fixed seed for repeatability and G2S worker count. Fractional job values scale the available OpenMP threads |
| `-sp`, `-wPO` | shuffled, off | Optional DI-sized priorities in ascending order, with negative infinity masking unknown cells. The flag enables common dependency ordering |
| `-rmax` or `-ki` | larger of 4 and a quarter of the shortest TI axis, rounded down | Search radius or an odd-sized, same-rank kernel with positive finite weights on active lags |
| `-alpha` | 0 | Multiply weights by `exp(-alpha * distance / farthest_distance)` before normalizing |
| `-penalty` | 0 | Weight of the fraction of neighbors reusing a coherent TI position. Accepts one weight or 64 log-spaced informed-fraction weights |
| `-R-early`, `-early-frac` | same as `-R`, 0 | Override the random proposal count for the initial fraction of the path |
| `-R-val`, `-val-tol` | 0, 0 | Propose additional shifted locations matching a neighbor's value within the tolerance, using nearby sorted values if the interval is empty |
| `-kcoh` | absent | Optional alternative source indices in a float32 array shaped `ti.shape + (K,)`. Use -1 for absent entries. The TI may have at most 2²⁴ cells when using this table |

`src/es.cpp` prepares the path, seeds and offsets. `simulation()` in `include/simulation.hpp` schedules workers, collects earlier informed neighbors, waits for dependencies and writes both outputs. `EchoSamplingModule` in `include/echoSampling.hpp` maintains a list for each cell. It initializes hard-data lists once and requests the empty-neighborhood callback to seed lists even at the first unconditional draw. An earlier cell's list is complete when the driver publishes its value.

ES uses one signed coordinate per spatial axis. The radius is measured in grid cells using Euclidean distance. Each destination cell supplies its origin once to the non-circular `DataImage::indexWithDelta` lookup, which computes flat displacements from the DI dimensions. Candidate shifts and scores use the TI dimensions. At a boundary a rejected lag leaves the output index unchanged.

The simulation path decides which DI cell to fill next. The **neighbour search path** decides which relative positions to probe around that cell. Before calling `simulation()`, [es.cpp](src/es.cpp) calls [buildOffsets()](include/echoOffsets.hpp) once. This setup is part of the G2S computation timer. Hard-data initialization and all workers share the resulting read-only coordinates.

The builder visits nonzero integer offsets in increasing squared distance, breaking ties in native grid order with the first axis varying fastest. It writes one row of coordinates per offset into the same [CompactPath](include/simulationPath.hpp) used by ordinary QS and DS vector searches. At each cell the scheduler skips out-of-bounds offsets and checks which neighbours are informed. It stops at the requested neighbour count or the end of the search.

An explicit kernel replaces the radius. The search stays inside the kernel bounds, skips the centre and accepts only positive finite weights. ES reads the weights directly from the kernel. ES keeps the list size proportional to the DI size. For rank `D` and `N` DI cells, it stores up to `max(2 * D, floor(N / D))` offsets, allowing at least the unit steps along each axis. If more offsets exist, the shared list ends at a complete squared distance. Workers that exhaust the list continue from the first omitted distance with a grid-clipped iterator. This limits storage without limiting the search radius or changing the order.

QS and DS keep their own kernel priorities. In ordinary vector simulations they pack each ordered search path once, preserving equal-priority ties, the centre and the association with DS kernel weights. Circular destination grids (`-csim`), transformed searches, full simulation and augmented dimensions retain the original destination-grid traversal. DS packs the accepted neighbourhood once per sampled site and decodes each candidate centre with the corresponding TI dimensions. Circular training images (`-cti`) keep their original wrapping lookup. Run `make -C test/qs_kernels test` to check order, boundaries and dispatch.

Run `make -C test/echo_sampling check` to compare the two lookups on small grids, including thin dimensions, invalid neighbours and interior cells. The test compares shared and on-demand searches against independent enumeration at ranks 1 through 16. It checks ties at the end of the shared list, empty kernels, asymmetric weights and the full 2D and 3D benchmark path sizes. This test runs without a server.

For each neighbour at offset `h`, ES translates each stored training location `q` to a candidate centre `q − h`. To score a centre `p`, it compares the neighbour with the training value at `p + h`. Propagation and scoring use the same offset. ES rejects local rotation maps (`-rmi`). The `-R` option sets the number of extra random proposals.

ES rejects out-of-bounds proposals on each axis, adds exploration proposals and removes duplicates. It ranks candidates by weighted squared differences or categorical mismatches, plus any coherence penalty. If no propagated centre fits, ES searches the feasible TI centres. If the TI cannot contain the full event, ES keeps the longest nearest-first prefix that fits. CPU candidate lists require approximately `4 * M` bytes per DI cell, in addition to the images and path.

The optional adaptive search uses the best score after the ordinary proposals.
For uniform weights and zero penalty this is the mismatch fraction for categories
or the mean squared error for continuous values. On both backends, any configured weighting
and coherence penalty contribute to the score. For example, `-R-adaptive 16
-adaptive-threshold 0.25` adds 16 draws if **more than** a quarter of equally
weighted categorical neighbors disagree. Duplicate centers occupy only one
rank. Empty events, hard-data initialization and exhaustive fallback skip
the extra search. The report fields `adaptive_events`, `adaptive_draws` and `adaptive_improved`
count triggered cells, extra draws attempted and cells whose best score
strictly decreased. A better best score does not guarantee a better selected
score when `-k` allows selection of another rank.

Adding `-adaptive-batch 4` to that example sets a budget of 16 draws in
batches of four. Before the first batch and after each batch, ES stops
if the best score minus a lower bound is at or below the threshold.
The lower bound sums unavoidable errors in neighbor order. A fixed category
absent from the TI contributes its normalized weight. A continuous value
outside the TI range contributes the weighted squared distance to the
nearest endpoint. Coherence penalties contribute only to the score.
For categorical grids with absent observations, this requires a bit per
DI cell. The last batch can be shorter. Omitting `-adaptive-batch` keeps
the original fixed budget and absolute threshold.

For a fixed build and seed, the usual proposal streams are per cell. Additional
draws use Philox keyed by seed with counters for the cell, proposal, coordinate
and rejection attempt. They leave the default random streams intact. Both
backends resolve equal scores by a seeded permutation of the source index and
then by index. They accumulate continuous distances in neighbor order with
floating-point contraction disabled. Repeatability checks target a fixed
machine and build. C++ distributions can vary between standard libraries.

With a running local server that also has `qs` and `ds`, run `python3 test/echo_sampling/check_es.py -v` and `python3 example/python/es/EchoSampling.py`. Set `G2S_TEST_PORT` to use a custom port. The checks cover 13D propagation along the last G2S axis, agreement between a 13D radius and a matching kernel, fully active 16D grids, vertical propagation, restricted candidate sets, masks, source maps, conditioning, both variable types, worker-count reproducibility, optimized paths and shared-driver regression checks.

### CUDA Echo Sampling

On Linux with NVCC, C++17, OpenMP and a GPU of compute capability 8.0
or newer, run `make -C build es-cuda`. The default CUDA architecture is
`sm_80`. Set `ES_CUDA_ARCH=sm_120` for a native Blackwell build on TW.
Keep `g2s_es_cuda.so` beside `es`. The worker loads it only for CUDA requests.
The C++ install target copies it when present. Rebuild and install both
files together. The ES interface uses `g2s_echo_cuda_v4` and
rejects older plugins.

```python
# ti is a finite 3D float32 array in (z, y, x) order. Use [0] for continuous data.
di = np.full((64, 96, 128), np.nan, np.float32)
di[5, 6, 7] = ti[0, 0, 0]  # Omit this assignment for an unconditional run.
result = g2s("-a", "es", "-ti", ti, "-di", di, "-dt", [1],
             "-s", 731, "-j", 8, "-W_CUDA", 0)
```

Select one visible device by ordinal or full GPU UUID with `-W_CUDA`.
The default is 128 CUDA threads per cell. Use `-es-cuda 32` or
`-es-cuda 128` to choose a block size. Either option enables CUDA, with
visible device zero selected when no device is specified. Omit both
options for the CPU backend. Invalid devices, unsupported configurations
and a missing plugin produce errors.

CUDA supports conditional and unconditional 2D images and 3D volumes with
a random path, `-n` up to 32, `-M 8`, `-R 8` and optional adaptive proposals.
Both backends support `-ki`, `-alpha` and scalar or 64-bin `-penalty`.
Kernel weights use the same normalized neighbor order as CPU. A hard
center has unit weight before normalization. CPU and CUDA implementations
of the exponential can differ slightly at near ties. Custom paths, value
proposals and alternative source tables require CPU. Both backends stop
at the first infeasible lag when the TI is too small for the entire event.

The GPU keeps finite destination values unchanged. A hard cell used by a
simulation starts with its center and up to `n - 1` other fixed neighbors.
The block searches the feasible TI box for its initial list. In this
search and the exhaustive fallback, a lane can stop evaluating a center
as soon as the partial score and tie key cannot beat its eighth candidate.
All remaining terms are nonnegative. Fixed cells read only fixed values
and consume no path draws.
A fully conditioned destination requires no GPU launch.

TI and DI sizes are limited to 2³¹ − 1 and 134,217,727 cells respectively.
The GPU groups cells by their dependencies in the original shuffled path,
with or without `-wPO`. Each group finishes before the next starts. The host
uses `-j` workers for ordinary proposal draws by default. With
`-es-device-rng` CUDA generates those draws in the sampling block using
Philox stream 1. Adaptive draws remain on stream 0. The host still supplies
the path and rank selection draws. GPU generation skips event downloads,
proposal uploads and the grid-sized draw buffer. Expect the same seed to
produce different outputs between modes. Keep the RNG mode fixed for replay.

The GPU reconstructs ordered neighbors from ranks and lags. Reverse
edges in the first 256 lag positions store a one-byte lag index. More
distant edges use a four-byte child index with separate row offsets.
When the extra offsets would outweigh the savings, all edges use direct
indices. `reverse_graph_bytes` includes the edge arrays and any extra row
offsets. Add `base_row_bytes` for the whole reverse graph. The selected
format is logged as `lag8`, `lag8+u32` or `u32`.

A cell needs a candidate slot only if a later
cell uses its list. That slot is reusable after the last reader's level.
The report gives `list_slots`, `list_bytes` (32 bytes per slot) and
`slot_map_bytes` (four bytes per DI cell). A long-lived list can span many
levels. Graph construction and sampling also use full-grid buffers, so
these counters alone do not measure total GPU memory.

With the plugin installed, run the following against a running server.
The checks cover conditioning, thin grids, alternative block sizes, adaptive
thresholds and replay of both output arrays. Set `G2S_TEST_CUDA_DEVICE` to a
GPU UUID to exercise UUID selection. The checks also use visible device zero.
Set `CUDA_VISIBLE_DEVICES` on the server to restrict its visible devices.

```bash
for test in cuda conditioning adaptive determinism edges pruning batches weights device_rng; do
    python3 "test/echo_sampling/check_${test}.py" -v || exit 1
done
```

A separate [Metal compiler check](test/echo_sampling/metal/README.md)
builds a categorical scorer and top-eight reduction without simulating a
grid. ES execution currently supports CPU and CUDA.

## Native Direct Sampling

Native `ds` is implemented by `src/ds.cpp` and `include/directSampling.hpp`. It intentionally reuses the generic `simulation()` / `simulationFull()` orchestration and only opts into additional `SamplingModule` hooks for raw neighbor values, strict informed-neighbor filtering, safe TI-id resolution, per-node sample context, and kernel flat-index mapping. Legacy `ds-l` remains implemented by `src/ds-l.cpp` and should not be changed when working on native DS behavior.

Native DS uses the first configured kernel as its default mismatch kernel and switches to a per-node kernel only when a valid `-kii` map selects one. `-ii` maps are interpreted per simulation cell in both vector and full simulation; multi-channel `-ii` maps may provide per-variable TI selection for full simulation. Candidate patterns that cannot support the full observed data event inside the selected TI are rejected instead of being scored on a partial neighborhood. After simulation, native DS applies a conservative categorical singleton cleanup that preserves conditioning values and only flips one-cell islands fully surrounded by another categorical value.

Native DS visits TI candidates through a deterministic pseudo-random permutation over the allowed flattened TI candidates. The permutation is array-free, bounded by `-f` / `-mer`, and keyed by the global seed, local per-node seed, simulation path order, and variable. Per-node sample context is stored per thread so parallel path workers do not overwrite each other's candidate-order context.

Explicit `-sp` path ordering and `-wPO` dependency ordering use deterministic tie-breakers. This is required for repeated same-seed DS runs because equal path priorities or dependency depths otherwise leave the visit order unspecified, especially when path optimization uses a parallel sort implementation.

When a sampler requests strict informed neighbors, the parallel simulation loop waits until earlier-path neighbor values are written before adding them to the data event. Native DS depends on this behavior for reproducibility under `-j`; otherwise thread timing can decide whether a still-pending neighbor is skipped.

Continuous DS mismatch keeps the generic `pow` path for custom `-cn` / `-cnorm` values, but shortcuts the common `1` and `2` powers with direct absolute-difference and multiplication/square-root operations in the candidate scoring loop.

The native DS examples that load TIFFs start with all-`NaN` destination images of the same shape. The examples with generated inputs use larger destination grids. `DirectSamplingLines` starts with four parallel stripes and an empty destination. `DirectSamplingLayers` fixes the left face of a 3D grid and visits successive slices along x. Both Python and MATLAB use array order `(z, y, x)` in the 3D examples. The four channels of `-rmi` describe a rotation about y.

`DirectSamplingAquifer` adapts [Mariethoz and Kelly (2011), Figure 11b,d](https://doi.org/10.1029/2011WR010412). It uses the six signed dips in panel a at estimated locations. It interpolates their sine and cosine with inverse squared distance weights, then draws a dip at each cell using the grid diagonal for the distance scale in equation 5. The 40³ image contains three beds. The central section at x = 90 repeats the training profile through a height of 120 cells. DS visits the remaining sections outwards in a randomized order within each distance from the centre. This example uses a 5³ kernel, 25 neighbours, a threshold of 0.1 and a scan fraction of 0.0008. It displays the first simulation pass.

QS and native DS share `include/qsTransformUtils.hpp`. They read the simulation grid at transformed offsets and match against the original offsets in the training image. With DS, observations that precede the simulation path must be available to its first node. Run `python3 test/direct_sampling/test_transforms.py` against a running server with the rebuilt `ds` worker to check the first prediction, quarter turns in 2D and 3D, and scaling.

## Cache keys and output files

The shared Python, MATLAB and R clients use the existing server availability check to select a cache key algorithm for the current connection. An internal `SERVER_STATUS` probe with protocol version 2 asks for capabilities. A server with XXH3 support sets bit 16 in its positive reply. Older G2S servers return the ordinary status, which selects SHA-256. The public `-serverStatus` query still uses version 1. No extra round trip is needed.

Both key formats fit the 64-byte identifier field.

| Algorithm | Wire representation |
| --- | --- |
| XXH3-128 | `xxh3_` followed by 32 lowercase hex characters in canonical digest order, then 27 zero bytes |
| SHA-256 | 64 lowercase hex characters |

The hash covers the serialized image including its header, or the exact JSON bytes, before compression. The server validates image structure and recomputes the full key, including padding, before storing an upload. XXH3-128 is a non-cryptographic fingerprint for deduplication in a trusted cache. It provides no authentication or protection against deliberately constructed collisions. The vendored [xxHash 0.8.4 header](include/third_party/xxhash/xxhash.h) includes its BSD-2-Clause license. PicoSHA2 handles SHA-256 compatibility.

The two key formats have separate cache entries. Existing files are left in place until normal expiry. Reusing an identical payload under the same key and encoding refreshes its access time without rewriting it. New payloads are written to temporary files in the cache directory and published only after closing successfully. Concurrent writers can share the winner's file.

The native ES, QS, AS, DS, DS-L, NDS, AutoQS, SNESIM, Echo and pyDev workers accept one `-storage` setting per job for their final results. ES defaults to `fast` on CPU and CUDA. All other workers default to `compact`. For poorly compressible floats, try `"-storage", "stored"` in a Python call when disk space permits larger files.

| `-storage` mode | Simulation and other output gzip level | Index map gzip level | Write buffer per stream |
| --- | --- | --- | --- |
| `fast` | 1 | 0 | 128 KiB |
| `stored` | 0 | 0 | 128 KiB |
| `compact` | zlib default | 1 | zlib default |

Level 0 stores the bytes in a gzip stream with the usual checksum and `.bgrid.gz` suffix. A stored univariate grid takes about four bytes per cell plus headers and framing. A simulation and index map at level 0 take about 8 MB for a million cells. The levels affect only new files. A cache hit or a concurrent writer can supply an identical image stored at another level. The client receives the same uncompressed grid bytes in every mode. Uploads, autosaves and the browser's in-memory files keep their existing settings.

The 2019 transition to numbered outputs left calls that wrote the same image twice. Native results now use `im_1_<job>`, `im_2_<job>` and successive numbers, with the semantic names recorded in job metadata. For QS and ES, the first two are `simulation` and `indexmap`. NDS also returns `narrowness` and `simulation_path`. Explicit native aliases link directly to the stored file. Scripts using the old automatic names must switch to the numbered names. The browser QS adapter reads and removes those same numbered outputs from its private in-memory filesystem.

Run the following checks from the repository root. The hash benchmark uses a 64,000,000-byte buffer, one warm-up and nine timed iterations per algorithm. The integration checks need a rebuilt Python interface and a running local test server with its data directory accessible to the test process. They create small test jobs and cache entries. Set `G2S_TEST_PORT` when the test server uses a port other than 8128.

```sh
make -C test/cache_io benchmark
make -C test/cache_io test
python3 build/python-build/tests/test_concurrency.py
```

### Worker time and completion checks

Measure the full worker runtime from launching `qs` or `es` to process exit. Subtract the worker's reported computation time (`result["time"]`, in seconds) to obtain the time spent outside its algorithm timer. Divide that difference by the full worker runtime to obtain the worker overhead fraction. The worker reads input files, sets up the simulation, writes results and cleans up within this interval. A calculation based on the elapsed Python call also includes client and server communication and queueing.

Native workers report the requested mode as `storage` and a timing for each output, such as `simulation_write_ms` or `indexmap_write_ms`. These cover serialization, hashing, cache lookup, any new file write and close, links and output reporting. `output_write_ms` sums those times. The timings exclude client polling, downloads and any later operating system flush to disk. Use fresh results to compare modes. The worker reports a job error if it cannot write a grid or create a requested link.

```python
compute_ms = 1000 * result["time"]
write_ms = float(result["output_write_ms"])
if compute_ms > 0:
    print(f"Writing results took {write_ms:.2f} ms ({100 * write_ms / compute_ms:.2f}% of simulation time)")
```

The native server waits on its ZeroMQ socket when idle. An incoming request wakes it immediately. A 10 ms timeout lets it check for completed workers and dispatch queued jobs even when clients are silent.

Native clients check completion immediately and target 50 ms between checks, counting the time taken by the previous request. This is a client-side interval. Scheduling and network latency can delay a check. Progress and log requests remain about 600 ms apart during a run. The shared clients also collect the final update when a job finishes. The one-shot `-statusOnly` operation does not wait for completion.

## Server protocol schema and validation

G2S clients and the server communicate over ZeroMQ using one binary request frame. Every request starts with `infoContainer`, defined in `include/protocol.hpp`:

```cpp
struct infoContainer {
    int version;
    taskType task;
};
```

The remaining payload depends on `taskType`. Current task payload shapes are:

| Task | Payload |
| --- | --- |
| `EXIST` | 64-byte content identifier |
| `UPLOAD` | 64-byte content identifier followed by serialized `.bgrid` payload |
| `DOWNLOAD` | 64-byte content identifier |
| `JOB` | job JSON bytes |
| `PROGESSION` | one `jobIdType` |
| `DURATION` | one `jobIdType` |
| `KILL` | one `jobIdType` |
| `UPLOAD_JSON` | 64-byte content identifier followed by JSON bytes |
| `DOWNLOAD_JSON` | 64-byte content identifier |
| `SHUTDOWN` | no payload |
| `SERVER_STATUS` | no payload |
| `JOB_STATUS` | one `jobIdType` |
| `DOWNLOAD_TEXT` | 64-byte content identifier |

Validation must happen before a request payload is cast, copied, deserialized, used as a filename, or passed to task-specific handlers. At minimum, request handling must check:

- the frame is at least `sizeof(infoContainer)`;
- `version` is positive and understood by the receiver;
- `task` is one of the supported enum values;
- fixed-size payloads match exactly;
- variable-size payloads are bounded by explicit limits;
- 64-byte content identifiers contain only the expected safe hash or object-name format for that task;
- job JSON, data payloads, and text payloads are rejected when malformed or oversized;
- invalid requests produce a deterministic error reply.

The server currently performs part of this validation in `src/server.cpp` before dispatch and in data storage helpers. Future protocol changes should move toward one parser/serializer layer that returns typed validated requests, so new task cases do not repeat manual size checks and byte casts.

New or changed task types should include parser tests, including malformed and boundary-size frames. Fuzzing the request parser is the preferred way to cover truncated frames, oversized frames, unknown task ids, invalid content identifiers, and mismatched serialized payload sizes.

## Structured reporting artifacts

The server remains stateless with respect to client delivery state. Interfaces are responsible for remembering what they have already displayed.

Structured per-job reporting now uses sidecar files under `/tmp/G2S/`:

- `/tmp/G2S/logs/<job>.log`: chronological human-readable log
- `/tmp/G2S/warnings/<job>.txt`: warning event stream
- `/tmp/G2S/errors/<job>.txt`: fatal error payload
- `/tmp/G2S/progress/<job>.kv`: current machine-readable progress snapshot
- `/tmp/G2S/meta/<job>.kv`: final key/value summary

The existing `DOWNLOAD_TEXT` task is reused for these artifacts through conventional names:

- `log_<job>`
- `warning_<job>`
- `error_<job>`
- `progress_<job>`
- `meta_<job>`

This keeps the server stateless:

- the server only returns the current contents of the requested artifact;
- the interface keeps local cursors such as `log_offset` and `warning_offset`;
- structured progress is polled as current state, not tailed as an append-only stream.

`progress_<job>` is a line-based key/value file. Typical keys include:

- `status`
- `progress_percent`
- `stage`
- `stage_detail`
- `current_step`
- `total_steps`
- `last_update_unix_ms`

`meta_<job>` is also a line-based key/value file and is intended to be read at the end of the run. Typical keys include:

- `job_id`
- `algorithm`
- `status`
- `start_time_unix_ms`
- `end_time_unix_ms`
- `duration_ms`
- `warning_count`
- algorithm-specific timing keys such as `tree_creation_ms` or `simulation_ms`

Interfaces should prefer the structured `progress` and `meta` files for progress and duration. Plain logs should be treated as human-facing traces, not as the canonical machine-readable status source.

## Stateless interface polling

The reporting path is designed to keep the server stateless. The server does not remember what was already sent to any client or interface. Instead:

- the server exposes the current contents of `log_<job>`, `warning_<job>`, `error_<job>`, `progress_<job>`, and `meta_<job>`
- the interface keeps local per-job cursors for append-only streams such as `log_offset` and `warning_offset`
- each poll requests the current progress snapshot plus any newly appended log/warning bytes
- final metadata is read from `meta_<job>` once the run finishes

This split matters operationally:

- `progress_<job>` is current state, so interfaces overwrite their previous view on each poll
- `log_<job>` and `warning_<job>` are append-only streams, so interfaces display only the new suffix they have not shown yet
- `error_<job>` is a terminal payload, so interfaces can fetch it when job status changes to failure

This keeps delivery-side state out of the server while still allowing live `-showLogs` output in MATLAB, Python, and other bindings.

The human log should still be structured enough to follow setup and outputs without reading raw source. The current convention is:

- `INPUT`: successful data/image loads with resolved shape and encoding
- `PARAM`: effective parameter values after parsing, defaulting, and mode selection
- `OUTPUT`: emitted result artifacts with resolved shape and encoding

These log lines are for operators and debugging only. They should not be parsed as the authoritative machine-readable state channel.

## Interface display behavior

Bindings now separate transport/state from display:

- `-showLogs` enables live display of newly appended `log_<job>` and `warning_<job>` text while the job runs
- `-returnMeta` returns the final parsed `meta_<job>` key/value payload to the caller
- schema named-result output is the default dictionary/struct/list envelope returned instead of the legacy positional tuple/multi-output contract
- `-returnFormat schema` keeps requesting the schema output explicitly for callers that already adopted that spelling
- `-legacy_output` explicitly forces the legacy positional tuple/multi-output contract; if both it and `-returnFormat schema` are supplied, legacy output wins
- Python displays warnings in orange/yellow-ish ANSI text and errors in red before warning/exception propagation
- MATLAB warnings are non-fatal again, while fatal errors still abort the call

The repository includes a small reporting-only utility algorithm, `report_probe`, for exercising this stack without running a full simulation. It is implemented by `src/errorTest.cpp`, registered in `build/algosName.config`, and supports:

- `-mode log`: progress plus plain log lines, then success
- `-mode warning`: progress, plain log lines, one warning event, then success
- `-mode error`: progress, plain log lines, one warning event, a fatal error payload, then nonzero exit

The companion examples `example/python/reporting/reporting_probe.py` and `example/matlab/reporting/reporting_probe.m` are the intended smoke tests for interface-side warning/error/log rendering and the new schema return mode. Their error-path probe intentionally does not catch the fatal interface exception, so the default behavior matches ordinary caller expectations in Python and MATLAB. Users who want to recover from that failure path should add their own `try`/`except` or `try`/`catch` around the probe call.

Schema mode is designed for forward-compatible callers:

- outputs are named semantically when the algorithm publishes `result_output_<n>_name`
- schema mode downloads every available `im_<n>_<job>` artifact into the returned object, independent of the caller's positional output count
- descriptor-less servers keep the historical fallback names `simulation` for output 1 and `indexmap` for output 2
- `artifacts` always contains logical refs for `log`, `warning`, `error`, `progress`, `meta`, and named output artifacts
- top-level reserved interface keys are `time`, `job_id`, `status`, `progress`, `artifacts`, `error`, and `warnings`
- remaining progress/meta key-values are flattened at the top level unless they collide with reserved interface keys

The legacy positional contract can be requested explicitly with `-legacy_output`. Compatibility helpers are available in each binding layer:

- Python: `g2s.schema_to_legacy(result)`
- MATLAB: `g2sSchemaToLegacy(result)`
- R: `g2s_schema_to_legacy(result)`

## Interface output examples

Python now receives a dictionary by default:

```python
result = g2s("-a", "qs", "-ti", ti, "-di", di, "-dt", [0], "-k", 1.2, "-n", 50)
simulation = result["simulation"]
elapsed_seconds = result.get("time")
job_id = result["job_id"]
```

MATLAB now receives a struct by default:

```matlab
result = g2s('-a', 'qs', '-ti', ti, '-di', di, '-dt', [0], '-k', 1.2, '-n', 50);
simulation = result.simulation;
elapsed_seconds = result.time;
job_id = result.job_id;
```

Current examples are grouped by algorithm under `example/python/<algorithm>/` and `example/matlab/<algorithm>/`, including schema-output conversions of the old flat examples. Legacy tuple/multi-output examples are kept under `legacy_example/` and pass `-legacy_output` directly.

Run all current and legacy examples with `python3 example/python/run_all_examples.py` or, from MATLAB, `run('example/matlab/run_all_examples.m')`. Python examples that download public training images or read TIFF training images rely on the package dependency set, including `requests` and `tifffile`; reinstall the local package or install its dependencies before running the smoke script. The reporting probes are expected to fail on their fatal-error branch and are counted separately by both runners.

MATLAB schema examples that read secondary outputs such as `result.indexmap` may use `[result, ~] = g2s(...)`. The schema struct is still the first return value; the ignored second output keeps older mex builds downloading the second image artifact.

The local interface version is still reported by `--version`. Remote/server version checks use the ZeroMQ control task behind `-serverVersion`, which returns the connected server's compiled `VERSION` string and respects normal `-sa` and `-p` connection parameters.

## Algorithm logging conventions

The human-readable log is now expected to show both setup and effective behavior, not just raw argv. In practice this means:

- successful image/grid loads should produce `INPUT` lines with the resolved source name, shape, variable count, encoding, and variable-type summary
- resolved execution settings should produce `PARAM` lines after argument parsing and defaulting
- emitted outputs should produce `OUTPUT` lines with the resolved artifact id and resulting shape

For `-wPO`, the current conventions are:

- `qs` and native `ds`: log `path_optimization=true|false` because the flag is effective in vector simulation
- `snesim`: logs `path_optimization_requested=true|false` so the request is visible in the operator log, even though the current scaffold does not expose the same effective mode as QS

## QS deterministic search-pattern transforms

Native QS accepts deterministic CPU-only local search-pattern transforms:

- `-rmi` supplies rotation per simulated node;
- `-smi` supplies isotropic scale per simulated node.

Transforms map original QS template offsets into simulation-space lookup offsets before candidate matching. The training image is not transformed. QS reads already simulated values at transformed offsets, then passes those values to the existing matcher with the original TI/kernel offsets so kernel weights keep their original flat-index mapping. This preserves vector/full simulation behavior while allowing constant rotations or scales to turn or resize TI structures in the simulation.

Supported geometries are 2D and 3D only. 2D rotation maps use one channel containing radians in the XY plane. 3D rotation maps use four channels containing quaternion values in `(qx, qy, qz, qw)` order; invalid or near-zero node quaternions fall back to identity rotation. Scale maps use one channel; invalid node scale values fall back to identity scale.

The schema Python example `example/python/qs/qs_rotation_equivalence_2d.py` checks the constant-rotation sign convention by comparing `-rmi +pi/2` with clockwise and counter-clockwise rotated training images. The positional-output version remains under `legacy_example/python/qs_rotation_equivalence_2d.py`.

The static package also includes `browser/deploy/_headers`. Keep this file at the deployment root when using Cloudflare Pages; it enables COOP/COEP for the threaded Wasm build.

For Cloudflare Workers Builds, deploy the directory that contains `index.html` and `_headers`, for example `npx wrangler deploy --assets ./public/ --compatibility-date 2026-07-24` when the package is under `public/`. Workers Static Assets parses the `_headers` file inside that asset directory.


## Examples and search metadata

Work in `docs/` using the [preview commands](README.md#preview-the-documentation). The site builds from the same checkout as the example scripts. Keep stable example IDs, page URLs and fragments when renaming a heading.

The catalogue and guides share the same saved comparisons. For a native example, add a `preview` record with site-relative `input` and `result` PNG paths and descriptive `input_label` and `result_label` captions. Use `second` and `second_label` for two training images. The 3D QS example uses `matlab_preview` because its Fold data differ from the Python Damier example. The two browser examples use their existing input and output files.

For an optional third image in the enlarged view, set `baseline` and `baseline_label` on a single-input preview. The parallel lines and flat layers examples use the same seed, data and path in both runs. Omit the line with `-rmi` to reproduce the unrotated images.

The [QS rotation example](example/python/qs/qs_quaternion_rotation_3d.py) starts with three horizontal beds and fixes one vertical column at the corner. The rotation angle varies from −48° to +48° over two cycles along x. The term `0.5 * y` shifts the crests with depth. Set `slope = 0` to align the folds with the y-axis.

The [QS scale example](example/python/qs/qs_scale_3d.py) compares two runs on the same 24³ grid. The training blocks span six cells. With `-smi` set to 0.5 or 2, the saved blocks span three or twelve cells along x, y and z. Each run conditions three 2 × 2 strips along the edges of the first block. The strips extend one block length, fixing 20 cells at half scale and 128 at double scale. The path, seed and periodic training image are shared.

To show all three thumbnails in the guide and catalogue, set `thumbnail_labels: [1×, ½×, 2×]` in the preview. The labels follow the order `input`, `baseline`, `result`. For the scale example, `baseline` holds the half-scale simulation.

For interactive 3D comparisons, add a `volume` block to each relevant `preview` or `matlab_preview`. Give the `input` and `result` sizes in x, y, z order. An optional `camera` pair sets the initial azimuth and elevation in degrees. The baseline uses the result dimensions. The viewer loads the slice files when the comparison opens and keeps the viewing angles and relative cut depth in sync.

Save each binary grid as a NumPy array in z, y, x order. For Fold, take the second variable and reorder the MATLAB axes from y, x, z to z, y, x. Run the packer for every input, reference and output. For example, from the repository root with NumPy and Pillow installed, run

```sh
python3 docs/_scripts/pack_volume.py docs/_scripts/preview-data/aquifer.npy docs/assets/images/simulations/ds-aquifer.png
```

The packer writes `ds-aquifer-slices.png` next to the preview and prints its x, y, z dimensions. Each tile is one horizontal section starting at z = 0. The viewer displays category 1 and leaves category 0 transparent. Shading indicates light and depth.

The [Fold example](example/matlab/qs/3D.m) uses seed 1927 and weights neighbours by `exp(-0.8 × distance)`. It multiplies the categorical weight by 0.025 so that a category change has less influence on matching the continuous field. These settings are specific to this example.

For Fold, also save the first variable from the same run in z, y, x order. Set `continuous_range: [0, 1]` inside the preview's `volume` block and pass `--range 0 1` to the packer for both continuous arrays. This creates `fold-input-continuous-slices.png` and `fold-continuous-slices.png` alongside the categorical files. Both grids use the same 8-bit display scale. Every continuous value, including zero, is opaque. The viewer shows the exposed faces and preserves the camera and cut depth when switching variables. Use the original arrays for numerical work.

Run the matching example before updating a preview. Store temporary arrays in `docs/_scripts/preview-data/` and track the final PNGs under `docs/assets/images/simulations/`. The current native previews use the example's seed where provided and 1927 otherwise. Set the same colour limits for both sides. For a volume use matching camera angles, and for multivariate data identify the displayed band. The pyDev example starts from two observations and has no training image.

1. Add a task to `_data/simulations.yml`. Set the guide filename, heading ID, method, data type, goal and script path. Use `python_only: true` for Python-only examples. **Simulation examples** lists tasks that produce a simulated grid. Mark diagnostics, job handling and calibration with `guide_only: true` to keep them in their guides. The build still checks those scripts.
2. Keep the executable files under `example/python/` and `example/matlab/` at the repository root. Refer to a task by ID with `{% include include_code.md id="gap" %}` in its guide. Run `bash sync_examples.sh` after changing scripts or the demo. Multi-step tutorials and distributed workflows can link directly to their own sections.
3. For a browser example, record the exact input, size, seed, settings, saved output and URL in the same record. Check the input preparation and result in both scripts. Use the actual browser result at its native resolution. Regenerate the tracked 1200 × 630 social images with `ruby _scripts/social.rb` when the examples change. This optional step uses `rsvg-convert` from librsvg.
4. Give each page a distinct title and description. The shared Jekyll layout emits canonical URLs, Open Graph images, the structured data type and a link to `/G2S/llms.txt`. Set `llms: true` on a small selection of tasks to include direct links. The index also lists setup, interface and method guides.
5. The Ruby entry point loads Jekyll with Markdown exports enabled. It removes navigation and controls, keeps all language variants and converts the rendered article to GitHub Flavored Markdown with Pandoc. This handles Liquid includes and preserves code from the actual scripts. The source index works with a plain Jekyll build too, falling back to HTML links when no Markdown export is available.
6. Run `JEKYLL_ENV=production bundle exec ruby _scripts/site.rb build` followed by `bundle exec ruby _scripts/check.rb`. The latter checks local links, fragment IDs, example scripts, metadata, Markdown and the AI index without requesting external URLs. The Pages workflow runs both before uploading. The sitemap lists the canonical HTML pages.

After deployment verify the public pages, the sitemap in Search Console and the served Markdown URLs. Compare search traffic for specific tasks over similar periods. The [llms.txt proposal](https://llmstxt.org/) supports project paths. [Google ignores llms.txt for ranking](https://developers.google.com/search/docs/fundamentals/ai-optimization-guide). Crawler rules belong at the hostname root.

Option B (extensible modules) is the selected favicon. The shared layout links to `docs/assets/icons/favicon.svg`, a 48px PNG, a 16/32/48px ICO, and a 180px Apple touch icon using `relative_url` for the GitHub Pages project path. Original candidates remain in `docs/assets/favicon-options/`. To regenerate raster assets, use `rsvg-convert` at the target PNG dimensions and ImageMagick with `-define icon:auto-resize=48,32,16` for the ICO. Google associates favicons with hostnames, so this GitHub Pages project cannot independently control the search favicon for the shared gaia-unil.github.io hostname.

Website positioning: lead with G2S as an extensible framework connecting interfaces and algorithms through a shared server. Bundled algorithms are implementations available out of the box. Favicon candidates use connections, modules, and framework motifs rather than one algorithm.
