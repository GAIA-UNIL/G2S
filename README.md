# G2S: The GeoStatistical Server

[![License: GPL v3](https://img.shields.io/badge/License-GPL%20v3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
![](https://github.com/GAIA-UNIL/G2S//workflows/C/C++%20CI/badge.svg)
![](https://github.com/GAIA-UNIL/G2S/actions/workflows/pythonPublish.yml/badge.svg)

<!-- Temporary 1.0 migration notice: remove once most users have upgraded (see CHANGES.md). -->
> **G2S 1.0 changes what `g2s` returns.** Calls now return one result object (`result["simulation"]`, `result.simulation`, `result$simulation`) instead of several outputs. Existing scripts can add `-legacy_output` to keep the old behaviour. See the [migration guide](https://gaia-unil.github.io/G2S/migration-1.0.html) ([source](docs/migration-1.0.md)).



## Brief overview

**G2S** is an extensible framework connecting programming interfaces to geostatistical simulation algorithms through a shared server. Bundled algorithms provide ready-to-use examples of this framework; additional algorithms and interfaces can be integrated.

**G2S** is composed of 2 parts:
- the first one is a server that manages computations and can be compiled for each hardware to obtain optimal performance.
- the second part is composed of different interfaces that communicate with the server through ZeroMQ. Interfaces can be added for each software. Similarly, G2S can be extended for any other geostatistical simulation algorithm.

Currently the **G2S** interface is available for *MATLAB* and *Python*. **G2S** is provided with **QS** (QuickSampling), **AS** (Anchor Sampling), native **DS** (Direct Sampling), **ES** (Echo Sampling), and **NDS** (Narrow Distribution Selection).

### QuickSampling on NVIDIA GPUs

Build and deploy **both** the QS executable and the CUDA plugin. Older CUDA plugins can select the least similar categorical neighbourhood, even when the returned value agrees with the index map. Recompute affected categorical and mixed simulations. A CUDA request now fails on a CPU-only build or with an incompatible plugin. See the [score definition, regression tests and RTX measurements](benchmark/qs_cuda/README.md).

With CUDA enabled, QS and AutoQS accept visible zero-based ordinals or full GPU UUIDs after `-W_CUDA`. For example, use `'-W_CUDA', 'GPU-ab112233-4455-6677-8899-aabbccddeeff'` with your own UUID from `nvidia-smi -L`. The prefix is optional and matching ignores case. Repeat a selector for multiple workers on one device. Set `-j` to the total number of workers, including any CPU workers.

Run `make -C test/qs_cuda` without a GPU to check device selection and FFT scores. On a CUDA host, run `make -C test/qs_cuda cuda GPU_UUID="$GPU_UUID"` after building the plugin. The [test instructions](test/qs_cuda/README.md) include native server integration checks.

### Native simulation features

QS uses L2 by default for continuous variables. See [L1 mismatch settings](docs/algorithms/QuickSampling.md#l1-mismatch-for-continuous-variables) for absolute differences and optional CPU refinement. Run `make -C test/qs_l1` to check the implementation against a brute-force search.

Native QS supports deterministic CPU-side search-pattern transforms through `-rmi` rotation maps and `-smi` isotropic scale maps. These maps transform simulation-side neighborhood lookups while leaving the training image unchanged and keeping TI/kernel scoring on the original template offsets. The Python 2D transform examples use 500x500 Strebelle simulations with `-j 1.0001`, stronger transform maps, saved baseline comparison figures, and a constant-rotation diagnostic that compares `-rmi +pi/2` against rotated training images.
Native DS is available as `ds`, `DS`, or `DirectSampling`; the old DS-like implementation remains available as `ds-l`, `dsl`, `DirectSamplingLike`, and `DS-L`. Native DS honors `-ii` TI-selection maps in vector and full simulation, including initial nodes that have no informed neighbors yet. DS candidate scans now use an array-free deterministic pseudo-random permutation keyed by the global seed, local per-node seed, path order, and variable instead of a contiguous wrapped TI segment, path sorting and strict-informed parallel neighbor waits are deterministic for same-seed reproducibility, and the common continuous norms `1` and `2` avoid generic `pow` calls in the hot score loop.
Native **Echo Sampling** (`-a es`, `ES`, or `EchoSampling`) simulates univariate grids with 1 to 16 spatial dimensions, the full rank range of native G2S images. It shares the `simulation.hpp` scheduler with QS and DS. ES, QS and DS share a rank-aware lookup for ordinary vector searches. DS also uses this lookup for non-circular training-image candidates. ES builds a shared nearest-first [neighbour search path](include/echoOffsets.hpp) before simulation. Each worker checks which neighbours are informed at its current cell. Set `-j` for the worker count. Dependency ordering is optional and off by default. See the [3D Python example](example/python/es/EchoSampling.py) and [13D example, ES parameters and tests](DOCUMENTATION.md#native-echo-sampling).

On Linux, `make -C build es-cuda` builds the optional CUDA plugin and worker.
Pass `'-W_CUDA', 0` or a visible GPU UUID to use it. Both CPU and CUDA support
hard conditioning, weighted kernels and coherence penalties in 2D and 3D.
Set `-R-adaptive` to explore extra candidates above a score threshold.
`-adaptive-batch` can stop that search early. The optional CUDA flag
`-es-device-rng` generates proposals directly on the GPU and changes the
seeded realization. All three options are off by default. See the
[CUDA requirements, options and tests](DOCUMENTATION.md#cuda-echo-sampling).

The repository also includes a dedicated **SNESIM** executable for categorical multigrid simulation.
Current interface demos live under `example/<language>/<algorithm>/` and use the schema output interface by default. Legacy positional-output demos were moved to `legacy_example/<language>/` and pass `-legacy_output` directly in each interface call. Native DS examples are under `example/python/ds/` and `example/matlab/ds/`; SNESIM examples are under `example/python/snesim/` and `example/matlab/snesim/`.
Distributed QS interface calls accept native matrix values for JSON-grid parameters such as `-jg`, `-eg`, and `-di_grid_json`; the shared interface layer converts them to JSON before upload and job serialization.
For reporting-path checks, `example/python/reporting/reporting_probe.py` and `example/matlab/reporting/reporting_probe.m` call the server-side `report_probe` utility algorithm and exercise plain logs, warnings, fatal errors, `-showLogs`, and schema-first output through the real interface bindings. Both examples let the fatal error propagate by default so callers only suppress it when they explicitly wrap the call in `try`/`except` or `try`/`catch`.

The native G2S server is currently supported on *UNIX*-based systems, *Linux* and *macOS*. Windows 10+ users can run the server through WSL (Windows Subsystem for Linux), while the Python client interface is also published as a native Windows wheel.

## Running the server on macOS

The [public Homebrew formula](https://github.com/open-geocomputing/homebrew-brew/blob/master/Formula/g2s.rb) still installs **0.98.019**. For the current server, including Echo Sampling, use Homebrew for the dependencies and build from the root of this checkout.

```sh
brew install zeromq cppzmq jsoncpp fftw libomp
make -C build -j4 c++ USE_CURL=no
./build/c++-build/g2s_server -kod
```

Keep the server running while you use a [client interface](docs/installation/interfaces.md). `pip install G2S` installs the Python client only. The server normally clears old job data on startup. `-kod` keeps files younger than the configured age limit (one day by default).

The [server installation guide](docs/installation/server.md) gives exact source revisions for 1.0.1 and the 1.1.0 development snapshot, plus instructions for Linux and WSL. The [proposed Homebrew update](DOCUMENTATION.md#homebrew-server-formula) offers 1.0.1 by default and Echo Sampling via `--HEAD` once the separate tap adopts it. The [distribution plan](DOCUMENTATION.md#hosting-homebrew-bottles-on-github) uses GitHub Releases for prebuilt packages.

## Image caching and output names in G2S 1.1.0

G2S uses the bundled, header-only XXH3-128 implementation for image and JSON cache keys when both peers support it. No xxHash installation is required. Rebuild the server, algorithms and language interface to enable the full change. A new interface falls back to SHA-256 with older servers. Existing SHA-256 objects remain readable and may be uploaded once under their new keys.

Each result is written once. Use the names in `result["artifacts"]` or `im_<position>_<job>` for direct file access. The automatic `<job>`, `id_<job>`, `nw_<job>` and `path_<job>` filenames have been retired. Explicit native output names such as `-o` and `-oi` are links to the same stored object. The `-legacy_output` option still returns positional results.

All native algorithms use `-storage fast|stored|compact` for result files. ES defaults to `fast`. QS, DS and the other native workers default to `compact`. Pass `"-storage", "fast"` in a Python call to use gzip level 1 for images and level 0 for index maps. Choose `stored` for level 0 on every output or `compact` for smaller files. All modes keep the `.bgrid.gz` format and reuse existing cache entries.

Rebuild the workers you use to enable `-storage`. Rebuild and restart `g2s_server` to pick up faster handling of incoming requests.

See [cache format, compatibility and tests](DOCUMENTATION.md#cache-keys-and-output-files).

### Measuring simulation overhead

For QS and ES, **worker time** runs from launching the executable until it exits. Subtract the algorithm time reported by the worker to get its overhead, then divide by worker time for the overhead fraction. This includes setup, input reads, output writes and cleanup. The [standalone QS benchmark](benchmark/qs_benchmark.py) times the executable directly.

Native workers report the selected mode in `result["storage"]` and the time spent writing each result separately. In Python, compare `float(result["output_write_ms"])` with `1000 * result["time"]` to see total write and simulation time in milliseconds.

**Client time** also includes uploads, queueing, waiting for completion and fetching results. The native clients check for completion on a 50 ms interval. Rebuild the client to pick up the shorter interval. Use fresh output seeds and report whether inputs were cached when comparing runs.

## Documentation

Browse the [G2S documentation](https://gaia-unil.github.io/G2S/). The [example catalogue](docs/_data/simulations.yml) connects tasks to the corresponding guides and scripts.
The `docs/algorithms/example/` folder is a generated docs mirror (from `docs/sync_examples.sh`) and is intentionally gitignored.

Documentation and packaging notes should use concise, current wording because they are reused across generated artifacts.

A repository-wide review snapshot is available in `CODE_REVIEW_REPORT.md`.
Maintenance notes for generated build trees and the server protocol schema are available in `DOCUMENTATION.md`.

Internal C++ naming is kept in standard English spelling for shared types and virtual interfaces so generated package mirrors and downstream bindings stay easier to audit.
User-facing messages and build helper output should follow the same spelling conventions.

On Apple Silicon, the internal `fKst` top-k helpers provide ARM NEON float paths for both biggest and smallest candidate scans.

## Local binary data files

`DataImage` `.bgrid` files are an internal, local binary format. They are intended to be written and read by the same G2S build on the same machine/environment, for temporary or local reuse only. They are not a portable exchange format, not a long-term archival format, and are not expected to be transferred between machines, architectures, compiler configurations, or G2S versions.

Because this format uses native in-memory sizes and encodings, compatibility across 32/64-bit systems, endian differences, enum layout changes, or future binary layout changes is intentionally not guaranteed. If `.bgrid` files need to become shareable, durable, or cross-version data, the format should first be replaced or wrapped with an explicit versioned wire format using fixed-width fields, a magic/version header, declared endian policy, payload length validation, and integrity checks.

## Build note

Git ignores the local clFFT cache and installation under `build/clfft/` and compiled test outputs in `test/geostat*/out/`.

`make` in `build/Makefile` looks for `include/zmq.hpp` in the checkout and then in Homebrew's include directory. If neither provides the header, it downloads `zmq.hpp` from `cppzmq` using `curl`, `wget` or Python.

For Python wheels, `zmq.h` must also be available. The packaging Makefile fetches the header from the same pinned libzmq 4.3.5 release used by the Windows build; `setup.py` additionally checks pyzmq and system include paths for source builds outside that helper.
The release workflow targets CPython 3.9 through 3.14, including free-threaded CPython 3.14 (`3.14t`), on Linux, Apple Silicon macOS, and 64-bit Windows. Linux Python 3.9 jobs use Ubuntu 22.04 because newer Ubuntu runner images do not provide that interpreter; the wheels still build inside manylinux 2.28. CPython 3.15 is exercised as a non-blocking preview in the TestPyPI workflow and is not part of the production release matrix until Python 3.15 is final.

Windows wheel builds compile a shared libzmq first, link its MSVC import library explicitly, and bundle the matching DLL inside the `g2s` package. Run `build/python-build/setup_Win_compile_all.bat` before a local Windows wheel build; in GitHub Actions it also exports `G2S_LIBZMQ_ROOT` for PEP 517 build isolation. Shared C++ headers avoid non-standard math macros such as `M_PI`, which MSVC does not expose by default. Windows Python wheels build without zlib linkage, so gzip `.bgrid.gz` helpers are disabled there and plain `.bgrid` payloads remain the supported path.

The macOS jobs currently publish native Apple Silicon wheels tagged `macosx_11_0_arm64`. They must not be relabelled as `universal2` unless both arm64 and x86_64 slices are actually compiled and verified.

Some build and packaging helpers fetch third-party source files from upstream default branches, including `cppzmq`'s `zmq.hpp` and JsonCpp for Python packaging. This is an accepted project tradeoff: if an upstream change breaks the build, the local build scripts or package inputs must be updated at that time. For fully reproducible or audited release builds, use pinned package-manager dependencies or a reviewed local dependency snapshot.

The Python packaging preprocess step creates ignored local copies of repository source and header trees under `build/python-build/`. These generated copies are removed before each preprocess run and should be treated as ephemeral build inputs, not source of truth.

### Concurrent Python calls

Python threads can call `g2s.run` concurrently. Each call owns its connection and sends its own uploads and job to the server; socket I/O and simulation waits release the interpreter thread so other calls can proceed on both regular Python and free-threaded Python 3.14. Install the matching `cp314t` wheel when using `python3.14t`; importing G2S preserves the disabled GIL.

```python
from concurrent.futures import ThreadPoolExecutor
import g2s

def simulate(seed):
    return g2s.run("-a", "qs", "-ti", training_image, "-di", destination,
                   "-dt", [0], "-s", seed, "-silent")

with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(simulate, [10, 20, 30, 40]))
```

Here `training_image` and `destination` are NumPy arrays prepared before starting the pool. Shared input arrays must remain unchanged until the calls finish, and each returned result belongs to its own call. The server controls how many submitted jobs execute at once. The on-demand browser transport still requires a distinct `-browserPort` per simultaneous call.

After installing a locally rebuilt wheel, run `python build/python-build/tests/test_concurrency.py` to check simultaneous uploads, submissions, downloads, asynchronous controls, and worker error handling. The test starts its own loopback ZeroMQ protocol fixture and also verifies that a free-threaded interpreter keeps the GIL disabled.

## Browser simulation and documentation

[Try Echo Sampling and QuickSampling on GitHub Pages](https://mgravey.com/mps.online/thread-test/). The demo runs entirely in your browser. To use the bundled version locally, run `python3 browser/serve.py` from the repository root and open [the demo](http://localhost:8000/deploy/). The same page is part of the Jekyll documentation under **Browser simulation**.

To send an array from Python or MATLAB, expand **Use from Python or MATLAB**, select **Connect** and keep one tab open. Browser-capable clients can run QS. ES requires an experimental client with algorithm negotiation. See the [ES release plan](browser/ES_PLAN.md) for client requirements and validation work.

### Build the QS development page

The browser target runs CPU QS and FFTW entirely in a Web Worker. It shares the QS implementation with the native executable, exposes a typed Promise-based JavaScript API, and adds an on-demand loopback HTTP transport to the shared Python/MATLAB interface. Existing ZeroMQ, native, GPU, R, distributed, and asynchronous behavior remains the default; the browser path is selected explicitly with `-sa browser`.

The build emits both a compatibility single-thread bundle and an OpenMP/pthread bundle with an eight-worker hard pool. QS path-level work can use browser threads; FFTW remains internally single-threaded to avoid nested worker pools. The page selects the pthread bundle only when it is cross-origin isolated and otherwise disables the thread control and uses the compatibility bundle.

Build the browser bundle with the pinned emsdk 6.0.3 toolchain:

```sh
source /path/to/emsdk/emsdk_env.sh
make -C build wasm
python3 browser/serve.py
```

Open `http://localhost:8000/` in Chrome/Chromium or Firefox and keep the page open. `browser/serve.py` supplies the COOP/COEP headers required for `SharedArrayBuffer` on both localhost address families. Stop any older `python -m http.server` process using port 8000 before starting it. A synchronous Python or MATLAB call can then use the normal QS flags plus `-sa browser`. The page polls only while idle; each command owns a temporary listener on `127.0.0.1:8129`, and the listener closes when the command returns.

When testing from a source checkout, rebuild and reinstall the Python wheel after changing the shared interface; an older installed wheel does not know about `-sa browser` and will try the normal ZeroMQ server:

```sh
make -C build python
python3 -m pip install --force-reinstall build/python-build/dist/g2s-*.whl
```

The page has a maximum-thread spinner that defaults to four and never exceeds the browser-reported hardware or the eight-worker Wasm pool. Python and MATLAB continue to request concurrency with the normal `-j` flag. Integer values request that count, non-integers preserve the native proportional behavior, and `-j 0` requests the page maximum. The effective count is the smaller of that request and the page policy; clamping is returned in metadata and displayed as an interface warning. The page also displays the real QS simulation percentage and stage text forwarded to Python/MATLAB.

With the page open, run the larger continuous stone example:

```sh
python3 example/python/qs/browser_unconditional_simulation.py
```

It downloads the public stone training image, requests four threads, runs a 200×200 unconditional QS simulation inside the browser, and displays the training image, simulation, and returned index map. Use `--size 64` for a faster first experiment, `--threads 2` to change the `-j` request, or `--output example/python/qs/browser_unconditional_simulation.png --no-show` to save the figure without opening a window. The example reads the default schema output; a positional-output version is kept under `legacy_example/python/browser_unconditional_simulation.py`.

Browser communication has a finite 30-second connection/heartbeat timeout. `-TO` overrides that communication timeout in milliseconds, but does not limit a simulation that continues to send heartbeats. Browser mode accepts any page origin by default and echoes the requesting origin in CORS responses; use `-browserOrigin` to restrict a command to one exact development or production origin, and `-browserPort` only when changing the loopback port. The supported public pages include `https://www.mgravey.com/mps.online/` (origin `https://www.mgravey.com`) and `https://mps-online.mathieu-1cc.workers.dev/`. A production HTTPS page must include `http://127.0.0.1:8129` in its `connect-src` CSP.

The browser slice is CPU-only. It rejects GPU/OpenCL/CUDA, distributed grids, augmented dimensions, autosave/resume, and asynchronous submit/status/wait operations. Arrays cross the bridge as validated little-endian float32 bodies with JSON metadata; native-width `.bgrid` files are not used as the browser wire format. See `DOCUMENTATION.md` for the API, protocol, build pins, thread policy, and deployment checklist.

### Preview the documentation

Install Ruby, Bundler and [Pandoc](https://pandoc.org/installing.html), then run

```sh
cd docs
bundle install
bash sync_examples.sh
bundle exec ruby _scripts/site.rb serve
```

Open [Simulation examples](http://localhost:4000/G2S/examples.html) and search by task, method or language. Each example pairs its input with a saved simulation. Select the pair to enlarge it, use the arrow keys to browse the filtered results, or select the title for the code. Language and platform preferences carry over across guides.

Try [bending parallel lines in 2D](http://localhost:4000/G2S/algorithms/DirectSampling.html#parallel-lines) or [folding two flat layers in 3D](http://localhost:4000/G2S/algorithms/DirectSampling.html#flat-layers) with Direct Sampling. The Python and MATLAB scripts generate their training images locally. Use a rebuilt native `ds` worker for the corrected rotation and scale matching.

Select the images in any 3D example to explore the training grid and simulation together. Drag a grid or use the arrow keys to move the camera. **Flip** shows the opposite side and **Cutaway** reveals the same relative depth in every grid. In [QS Fold](http://localhost:4000/G2S/algorithms/QuickSampling.html#3d-simulation-matlab-3d), switch between **Continuous** and **Categorical** to compare the same section of both variables. The viewer uses saved data and works without a running G2S server.

Try [folding three beds with a varying rotation](http://localhost:4000/G2S/algorithms/QuickSampling.html#3d-quaternion-rotation-map-3d) or [comparing half-size and double-size checkerboard blocks](http://localhost:4000/G2S/algorithms/QuickSampling.html#3d-scale-map-3d) in QS. Drag any grid to rotate the views together. In the scale example, count the blocks along the same edge of each 24³ grid.

In [Echo Sampling](http://localhost:4000/G2S/algorithms/EchoSampling.html#local-rotation), `-R` sets the number of random candidates. ES does not accept a rotation map (`-rmi`). For spatially varying rotation, try the [QS channel example](http://localhost:4000/G2S/algorithms/QuickSampling.html#2d-rotation-map) or [DS layers with varying dip](http://localhost:4000/G2S/algorithms/DirectSampling.html#flat-layers-3d).

Choose **Run in browser** for [QuickSampling on Strebelle](http://localhost:4000/G2S/algorithms/QuickSampling.html) or [Echo Sampling on Stone](http://localhost:4000/G2S/algorithms/EchoSampling.html). On the simulator, expand **How browser threads work** to try single-thread mode.

The build generates [llms.txt](http://localhost:4000/G2S/llms.txt) and a Markdown version of each guide. To reproduce the Pages checks, run `JEKYLL_ENV=production bundle exec ruby _scripts/site.rb build` and `bundle exec ruby _scripts/check.rb` in `docs/`. See [maintaining the examples and search metadata](DOCUMENTATION.md#examples-and-search-metadata).

The Pages workflow runs the same sync step. Rerun it after changing examples or the demo. Edit [browser/deploy](browser/deploy/README.md) for the standalone app, shared colors and theme switch. Edit [the layout](docs/_layouts/default.html) and [documentation styles](docs/assets/css/g2s.css) for navigation, articles and code samples. The generated copies under `docs/browser/` and `docs/_includes/browser-demo.html` are ignored.

## Server protocol schema

The ZeroMQ server protocol starts each request with `infoContainer` from `include/protocol.hpp`, then appends a task-specific payload. The current schema and validation expectations are documented in `DOCUMENTATION.md`.

## Startup version check

When G2S is built with `WITH_VERSION_CONTROL`, the server checks the configured Git remote at startup and prints a message if a newer version appears to be available. This is an optional convenience feature for trusted local or institutional networks, not a security boundary and not a required startup dependency.

For untrusted, restricted, offline, or privacy-sensitive deployments, build without `WITH_VERSION_CONTROL`. If this check ever needs to run safely across untrusted networks, it should first be made explicitly opt-in at runtime and hardened with HTTPS-only URL validation, timeouts, quiet failure handling, and remote host validation.

## Server job launch policy

By default, the server only launches algorithms whose requested `Algorithm` name resolves through `algosName.config`. Unknown names are rejected instead of falling back to `./<Algorithm>`. Use `--allow-unregistered-algorithms` when starting `g2s_server` to explicitly restore the legacy fallback behavior for local development or custom deployments.

Remote job requests are bounded before launch: job JSON is limited to 1 MiB, algorithm names to 2048 bytes, individual argv entries to 64 KiB, and total argv entries to 4096. Requests exceeding those limits are rejected instead of being truncated.

## Server job control

Server startup validates numeric values for `-p` and `-maxCJ`; missing, malformed, or out-of-range values are rejected before binding the socket.

`KILL` requests now fail with a nonzero reply when the requested job id is unknown, malformed, or no longer tracked by the server.

## Server runtime storage

The server stores runtime data under `/tmp/G2S/` by default. Binary payloads stay in `/tmp/G2S/data`, while per-job reporting is now split into:

- `/tmp/G2S/logs`: chronological human-readable job logs
- `/tmp/G2S/warnings`: warning event streams
- `/tmp/G2S/errors`: fatal error payloads
- `/tmp/G2S/progress`: machine-readable in-progress status snapshots
- `/tmp/G2S/meta`: final key/value summaries read at job completion

These directories are shared by jobs triggered through the server and use `0770` permissions, so operators should run the server with the service user and trusted group that are expected to access the shared job data.

At startup, the server probes these runtime directories with a create/remove write test. If any of `/tmp/G2S/data`, `/tmp/G2S/logs`, `/tmp/G2S/warnings`, `/tmp/G2S/errors`, `/tmp/G2S/progress`, or `/tmp/G2S/meta` is not writable, startup fails with an explicit error on `stderr` instead of continuing until a later upload or report update silently fails.

Progress and final duration no longer have to be inferred from the plain log. Interfaces can poll structured `progress_<job>` and `meta_<job>` text artifacts through the existing text-download protocol, while `-showLogs` can tail `log_<job>` and `warning_<job>` for live display without making the server stateful.

Interfaces now use the schema named-result mode by default. Callers receive one dictionary/struct/list object with stable keys such as `simulation`, `indexmap`, `time`, `job_id`, `status`, `progress`, flattened metadata fields, and an `artifacts` sub-object containing logical refs like `log_<job>` and `im_1_<job>`. Schema mode downloads all available result artifacts into that single object even when the language binding receives only one return value. For compatibility with older servers that do not publish output descriptors, output 1 defaults to `simulation` and output 2 defaults to `indexmap`. The old positional return contract remains available by passing `-legacy_output`; it also takes precedence if other return-format options are present.

Use `--version` to check the local interface build and `-serverVersion` to ask the connected server for its compiled G2S version. `-serverVersion` accepts the normal connection options such as `-sa` and `-p`, for example `g2s("-serverVersion", "-sa", "remote.host")` in Python.

Server-registered algorithms publish schema descriptors for their conventional runtime outputs where applicable: QS, AS, DS, legacy DS-L, NDS, AutoQS, SNESIM, and Echo name their `im_<n>_<job>` artifacts so schema callers can use stable result keys instead of generic positional labels.

Schema examples are organized by algorithm under `example/python/` and `example/matlab/`, including schema-output conversions of the old flat example set. The old positional examples remain available under `legacy_example/` and pass `-legacy_output` directly.
To smoke-test all current and legacy examples, install the Python example dependencies from the local package metadata, then run `python3 example/python/run_all_examples.py` for Python or call `run_all_examples` from MATLAB after adding `example/matlab` to the path. The MATLAB runner executes each script in an isolated workspace, including legacy filenames such as `3D.m`. The reporting probes' fatal paths are counted as expected failures by both runners.
MATLAB schema examples that read secondary outputs may use `[result, ~] = g2s(...)`; the first value is still the schema struct, and the ignored value keeps older mex builds fetching the second image artifact.

The server remains stateless for reporting delivery. It only exposes current artifact contents; each interface keeps its own per-job read cursors such as `log_offset` and `warning_offset` so only newly appended text is displayed on each poll.

Human-readable algorithm logs are also being standardized around explicit sections:

- `INPUT`: each successfully loaded image/grid and its resolved dimensions, variable count, encoding, and variable-type summary
- `PARAM`: effective parameter values actually used after parsing and defaulting, including path-optimization flags when the algorithm accepts them
- `OUTPUT`: each written result artifact and its final dimensions/encoding

That keeps the chronological log useful for operators while the structured sidecars remain the source of truth for progress and final metadata.

For quick end-to-end validation of that path, the built-in `report_probe` algorithm (served by `errorTest`) accepts `-mode log`, `-mode warning`, or `-mode error` and emits the corresponding structured artifacts through the same reporting helpers used by the main algorithms.

The current `-wPO` logging convention is intentionally explicit:

- `qs` and native `ds` log `path_optimization=true|false` because the flag is parsed and used by the vector simulation path logic
- `snesim` logs `path_optimization_requested=true|false` so operators can see the requested CLI flag even though the current scaffold does not expose an effective path-optimization mode in the same way as QS

## Server data protocol hardening

Data request frames are validated before dispatch. Uploads require exactly 64 hex hash characters, download/existence names are limited to safe 64-byte identifiers, job-id operations require exactly one `jobIdType`, and upload/download payloads are bounded.

The server recomputes upload hashes before storing `.bgrid` and JSON payloads. Mismatched names are rejected, `.bgrid` hashes cover the full serialized frame payload, serialized sizes must match the frame payload, and files are published through temporary files so normal uploads do not overwrite existing content-addressed objects.

Stored `.bgrid` payloads are read using the actual file or decompressed byte count. The embedded serialized size must match the bytes read, dimensions and variable counts are bounded, and malformed files are rejected instead of being allocated, sent back to clients, or deserialized from a short reply frame.

## Runtime data transfer limits

`sendData` and `sendJson` currently load the complete response file into memory and send it as one ZeroMQ message. This keeps the existing protocol simple, but large outputs can temporarily increase memory use and response latency. This is an accepted limitation for current workloads; if large simulations make this a practical issue, the protocol should be extended with explicit size limits, chunked transfer, or a zero-copy/memory-mapped path.

## AutoQS calibration noise

AutoQS calibration noise (`-ln`) randomizes neighbor-offset swaps using indexes drawn across the full neighbor vector.
AutoQS calibration intentionally only runs the vector calibration path; full and augmented-dimensional simulation modes are ignored by calibration.

## Reproducibility

Random seeds are intended to make runs reproducible within the same machine, build configuration, G2S version, compiler/runtime environment, thread configuration, and input data. Reproducibility is not guaranteed across different machines, architectures, compiler versions, library versions, G2S versions, or concurrency settings.

The internal `fKst` top-k helpers used by QS/NDS maintain sorted candidate buffers. Scalar and SIMD paths are expected to visit each array value exactly once, and randomized tie handling applies the same threshold inclusivity when equal values are sampled.

## AS mask order (`-mi`)

In Anchor Sampling, candidate mismatch is computed first, `-mi` invalid entries (`NaN`, `inf`, and non-positive values) are excluded before top-`k` ranking, and `-mi` weights are then used for weighted draw within the retained candidates.

## AS continuous norm (`-cnorm` / `-cn`)

Anchor Sampling continuous mismatch now supports configurable Lp norms with the proper root:
`pow(sum(pow(abs(diff), p)), 1/p)` (kernel-weighted internally).
Use one value to apply the same `p` to all continuous variables, or pass one value per continuous variable to configure each independently.

## Python AS example note

`example/python/as/anchor_sampling.py` is a minimal synthetic AS demo using schema output. The richer AS diagnostic is available as `example/python/as/AnchorSamplingSyntheticExperiment.py`, with the positional-output version kept under `legacy_example/python/AnchorSamplingSyntheticExperiment.py`.

Website SEO uses Jekyll SEO Tag and Sitemap. The documentation uses the selected modular framework favicon (option B), with SVG, PNG, ICO, and Apple touch icons in `docs/assets/icons/`. See `DOCUMENTATION.md` for website review notes.
