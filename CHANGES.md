# Changes

## 1.1.0 (unreleased)

- Fixed native Direct Sampling rotation and scale matching in vector and full simulation. The first simulated cell can now use previously skipped conditioning cells. Rebuild `ds` to use these fixes. Seeded results with transforms or conditioning can change.
- Added Python and MATLAB examples that generate parallel lines in 2D and two flat layers in 3D, then simulate bends and folds with Direct Sampling.
- Added a three-layer aquifer example and linked camera and cutaway controls for the training images, simulations and reference runs in all 3D examples. The QS Fold viewer can switch between its continuous and categorical variables.
- The QS rotation example now folds three beds with angles varying from −48° to +48°. The 3D scale example compares a checkerboard with half-size and double-size blocks on equal grids. Updated the Fold and conditioned ES simulations and their saved previews.
- Added header-only XXH3-128 cache keys for image and JSON uploads and native output files. The shared interfaces negotiate SHA-256 compatibility with older servers.
- Added `-storage fast|stored|compact` across native workers, with write timings and failure reporting for result files and links. ES defaults to `fast` (gzip levels 1 and 0 for simulations and index maps). Other workers default to `compact` (default gzip and level 1).
- Wake the idle server on incoming requests and keep the 10 ms timeout for checking worker completion.
- Check completion every 50 ms in native clients while keeping progress and log refreshes at 600 ms and collecting the final update.
- Removed duplicate output writes and the automatic numeric, `id_`, `nw_` and `path_` aliases. Use numbered `im_<position>_<job>` artifacts or explicit CLI aliases. Positional interface returns remain available.
- Added an optional CUDA plugin for conditional and unconditional 2D and 3D Echo Sampling, with visible device selection by ordinal or GPU UUID.
- Reuse CUDA ES candidate storage after the last dependent level and reconstruct ordered neighbors from ranks instead of retaining a dense forward graph. Rebuild the worker and plugin together for the v4 interface.
- Added optional adaptive ES proposals on CPU and CUDA, shared seeded ranking rules and replay tests across worker counts and CUDA block sizes.
- Compressed nearby CUDA ES dependencies and added exact early rejection in hard-data and fallback searches. CUDA ES now accepts kernels, radial weights and coherence penalties.
- Added optional batched ES exploration with a lower bound for observations outside the training support. The optional CUDA proposal generator eliminates two bulk transfers and uses a separate random stream.
- Added a standalone compilation check for a categorical Metal scorer.
- Fixed NDS progress reporting for fewer than 100 cells, initialized the full path and excluded conditioned cells from candidate selection.
- Added native Echo Sampling (`es`) for continuous or categorical grids with 1 to 16 spatial dimensions, with source maps, hard conditioning and the common vector simulation scheduler.
- ES uses all image axes for offsets, hard data, proposals and scoring. ES prepares a shared nD neighbour path before hard-data initialization and uses the same compact traversal as QS and DS. Oversized searches share the nearest offsets and generate more only as needed. The non-wrapping `DataImage::indexWithDelta` overload works at every native rank. Circular searches keep their wrapping behaviour.
- QS and DS use the same lookup for ordinary vector searches while preserving kernel order. DS also reuses each candidate origin during non-circular TI scoring.
- Aligned the vector path optimization prepass with the traversal for externally supplied path ranks. Samplers can now opt into handling empty neighborhoods.

## 2026-12-13

- Fixed native QuickSampling CUDA ranking for categorical, continuous and mixed variables. Rebuild the executable and plugin together. Previous categorical and mixed CUDA simulations may be invalid.
- Fixed stale neighbourhood entries, border and source masks, categorical expansion with missing values, and score comparisons across training images with unequal FFT volumes. These shared fixes can change CPU results in those cases. See the [validation report](benchmark/qs_cuda/README.md).

## 2026-12-11

- CPU QS can now rescore a fixed shortlist or adaptively check the remaining L1 lower bounds before the usual draw. Set `-cn 1 -l1refine 8` or `-cn 1 -l1refine adaptive`. Existing runs retain their original selection method.

## 2026-11-28

- QS: continuous variables can be compared with an L1 (absolute difference) mismatch instead of L2, per continuous variable, with `-cn 1` (or `-cnorm 1`, the flag already used by AS and DS). L1 is computed as a truncated odd-harmonic cosine expansion inside the existing cross-correlation decomposition; `-l1k` sets the number of harmonics (default 3), `-l1w` the weights (`fourier`, default, or `minimax`) and `-l1r` the normalisation range (default: training images and conditioning data). L2 stays the default, with unchanged results. See `docs/algorithms/QuickSampling.md`.
- Documentation: `docs/algorithms/QuickSampling.md` describes the L1 flags, a table of the approximation error and of the cost per number of harmonics, and the consequences of the related changes; `qs/unconditionalSimulationL1` (Python and MATLAB) compares L2, L1 and L1 with explicit settings.
- The legacy `ds-l` accepts the same L1 settings. When every variable uses L1, `-th` is the mean absolute difference as a fraction of the range and is not squared.
- `-l1k` has no upper limit; a warning is recorded above 10 harmonics.
- Command line: a token starting with `-` followed by a digit or a dot is read as a value, not as a flag, for every algorithm (e.g., `-l1r -2.5:4`). No flag name starts with a digit or a dot.
- Fixed: the terms of the mismatch that are the same for every candidate are now listed per neighbor column (one per continuous variable, one per category). A continuous variable placed after a categorical one read the column of a category before; this changes the reported error of such runs, not the L2 results of continuous-only runs.
- Fixed: with several categorical variables, the training-image indicators and `computeMagninals` used the categories of the first categorical variable for all of them.
- The channel conversions (`conversionType`) carry their parameters, and the neighbor conversion is a single function shared by `QuantileSamplingModule` and `ThresholdSamplingModule` (`SamplingModule::convertNeighborhood`). The L1 command-line settings are in `include/l1Options.hpp`. `test/qs_l1` compares the L1 mismatch map with a brute-force computation.

## 2026-11-11

- The MATLAB interface is now built on the C++ MEX / MATLAB Data API (`src_interfaces/matlab_interface_modern.cpp`, R2018a+), ported onto the 1.0 interface template (result struct, `-legacy_output`, `-returnMeta`, job-grid JSON, browser transport). The C API interface (`matlab_interface.cpp`) remains available with `G2S_MATLAB_LEGACY_API=1`.
- New in the C++ MEX interface: MATLAB `string` arguments (`"-a","qs"`) are accepted, text is converted as UTF-8, `-dt` accepts any numeric class, errors are raised with the `g2s:error` identifier without format-string interpretation (`g2s:interrupted` after Ctrl+C), and the per-call overhead is lower.
- Fixed two defects of the earlier C++ MEX prototype: integer outputs (TI index maps) were returned as zeros, and cell-array parameters such as `-n {20 10}` were sent empty.
- Ctrl+C handling no longer depends on MATLAB calls succeeding: the job is always killed on the server, including when the interrupt arrives while progress is printed.
- jsoncpp 1.9.6 (amalgamated) and cppzmq 4.10.0 are vendored in `include_interfaces/third_party` and compiled into the MEX file; the shipped `example/matlab/g2s.mexmaca64` no longer depends on Homebrew's `libjsoncpp` dylib, which made it fail to load after a Homebrew update.
- `CompileG2S.m` works with R2025a and current Xcode: the C API build drops the C++ MEX export list (`LINKEXPORTCPP=`) that the current Apple linker rejects, and `-ld_classic` is no longer used. On macOS only Apple Silicon with Homebrew (`/opt/homebrew`) is supported explicitly; the separate Intel (`maci64`) build path was removed. Corrected the MATLAB build folder name in the installation docs and listed the ZeroMQ/libsodium requirement.

## 2026-11-10

- Bumped the project and Python package version to `1.0.1`.
- Pinned Linux Python 3.9 publication jobs to Ubuntu 22.04 while retaining the manylinux 2.28 wheel build.
- Added CPython 3.14t wheels on Linux, Apple Silicon macOS, and Windows, with the free-threaded Windows build macro and an explicit native-module declaration that importing G2S does not require the GIL.
- Released the Python interpreter thread around all ZeroMQ sends and receives, preserving per-call connections and allowing concurrent uploads, job submissions, and downloads. Made thread-state restoration exception-safe, retained input references for each call, fixed `-dt` reference ownership and temporary array/frame leaks, and preserved detached polling after warnings.
- Added installed-wheel regression coverage using a concurrent loopback protocol fixture, including request gates, result isolation, asynchronous controls, legacy results, worker errors, and the disabled-GIL import check.
- Added `docs/migration-1.0.md`, a guide for updating scripts to the G2S 1.0 result object (named fields, `-legacy_output`, asynchronous calls, `-returnMeta`, per-algorithm field names), linked from the interface page and the docs navigation.
- Added a 1.0 migration notice to the docs home page (`docs/briefOverview.md`) and to `README.md`. **These two notices are temporary**: remove them once most users have moved to 1.0 (for example at the next minor release). The links from `docs/usingTheInterfaces.md` and the navigation entry are permanent.
- Merged `master` into `new-interfaces`: browser runs (`-sa browser`) now return the same result object as server runs, and the browser Python example uses it (positional copy in `legacy_example/python/`).

## 2026-07-24

- Bumped the package version to 0.99.3 for the repaired Python wheel publication pipeline.
- Fixed native Windows Python wheel packaging by building wheels directly from the prepared package tree, resolving the compiled libzmq tree through an absolute build-isolation path, explicitly linking its MSVC import library, bundling the matching DLL in the wheel, and replacing the MSVC-incompatible `M_PI` macro in the shared Gaussian-kernel code.
- Removed the Windows workflow's unnecessary MSBuild setup action and Unix-style top-level Make probing; the libzmq helper now uses CMake's portable build command and the wheel step invokes the Python sub-Makefile directly.
- Updated Python publication workflows to Node 24-based `actions/checkout@v6` and `actions/setup-python@v6`, eliminating the attached Node 20 action warnings.
- Added production CPython 3.14 wheels on Linux, Apple Silicon macOS, and Windows, plus non-blocking `3.15-dev` preview builds in the TestPyPI workflow.
- Corrected Apple Silicon wheel metadata from `universal2` to `macosx_11_0_arm64`, matching the extension's actual compiled architecture.
- Disabled the deprecated NumPy C API in the Python interface build and removed redundant Windows preprocessor definitions.
- Restored the pinned libzmq `zmq.h` packaging input required on Linux and macOS, added the CMake 4 compatibility policy needed to configure libzmq 4.3.5 on Windows runners, and replaced the removed `load_module()` API so Python 3.15 can read package metadata.

## 2026-07-23

- Added a documented 200×200 Python stone example for exercising the on-demand browser QS bridge, including configurable size, seed, timeout, interactive plotting, and optional figure export.
- Added a separate eight-worker OpenMP/pthread QS WebAssembly artifact while retaining the single-thread compatibility artifact; FFTW remains internally single-threaded.
- Preserved normal `-j` semantics across Python/MATLAB and JavaScript, added a browser-owned maximum-thread spinner defaulting to four, and report requested/effective limits and clamping warnings in result metadata.
- Added live browser progress and stage display driven by the existing QS reporting callback, plus a local COOP/COEP development server and threaded smoke coverage for cancellation and ten sequential runs.
- Documented the required Python wheel rebuild/reinstall step and made the browser example report the imported G2S location, preventing an older wheel from being mistaken for a browser-bridge failure.
- Added a copy-ready `browser/deploy/` static site with the supplied QS Lottie progress animation, local Lottie runtime, browser-only demo simulation, bundled Wasm assets, and deployment instructions.
- Clarified that the browser package is an experimental try-before-installing preview; the local G2S server remains the recommended high-performance path and is expected to be 5–10× faster for current workloads.
- Hardened the preview bridge against transient heartbeat failures, serialized progress uploads, and prevented duplicate preview tabs from claiming the same interface session.
- Made the local development server serve both IPv4 and IPv6 localhost addresses so generic HTTP servers cannot silently remove the required isolation headers.
- Added Cloudflare Pages `_headers` configuration to the browser deployment package for cross-origin-isolated WebAssembly threads.
- Replaced the synthetic browser demo with selectable Stone and Strebelle training images, randomized seeds, and simulations matching each source image's original dimensions.
- Documented direct Git deployment through Cloudflare Workers Builds using a static asset directory.
- Made browser transport origin handling permissive by default for hosted preview pages while retaining `-browserOrigin` as an exact-origin restriction.
- Added a contextual link from compatibility mode to the Cloudflare-hosted multithreaded browser preview.

## 2026-07-18

- Removed the obsolete Emscripten build target, WebSocket bridge, browser-only server and tasking branches, interface shims, and stale online-demo link. Native C++, Intel, MATLAB, Python, and R paths remain unchanged.
- Added a replacement QS-only browser architecture that compiles the reusable CPU QS path and float FFTW to WebAssembly, executes jobs in a Web Worker, and exposes a typed Promise-based JavaScript API with progress, cancellation, result retrieval, and worker recreation.
- Added one shared Python/MATLAB `-sa browser` transport using a pinned vendored cpp-httplib listener bound to `127.0.0.1`, exact-origin CORS, per-command nonce/session authentication, Local Network Access response headers, validated JSON/float32 protocol messages, a 30-second default connection/heartbeat timeout, and immediate port-conflict errors.
- Added pinned emsdk 6.0.3 and checksum-pinned FFTW 3.3.11 browser build flow, Chrome/Chromium and Firefox smoke fixtures, and native transport tests covering timeout, authentication, binary results, and port conflicts. Generated Wasm, FFTW, and test artifacts remain ignored.

## 2026-05-12

- Removed the short-lived SNESIM path-optimization CLI support, logging, and documentation. SNESIM now always uses the default per-level execution order built by its multigrid planner.

## 2026-05-16

- Bumped the project version to `1.0.0`.
- Added a remote server-version control request exposed through `-serverVersion`, so interfaces can compare their local `--version` with the connected server build.
- Made schema-first interface output the default across Python, MATLAB, and R. Schema mode returns one named result object with semantic output keys, top-level status/time/progress/job fields, flattened metadata, and logical artifact refs under `artifacts`.
- Added `-legacy_output` as an explicit cross-interface compatibility flag. It restores the old positional output contract and takes precedence over `-returnFormat schema`.
- Added algorithm-published output descriptors (`result_output_<n>_name` / `result_output_<n>_artifact`) for the current multi-output producers so schema mode can name outputs without hardcoding per-algorithm rules in the bindings.
- Added compatibility helpers to translate schema results back to the legacy positional contract in Python (`schema_to_legacy`), MATLAB (`g2sSchemaToLegacy`), and R (`g2s_schema_to_legacy`).
- Audited server-registered algorithms for schema-output metadata and added missing descriptors/report registration for native DS, legacy DS-L, and Echo.
- Moved old flat Python/MATLAB examples to `legacy_example/`, added `-legacy_output` directly to their interface calls, and added new schema-output examples under `example/<language>/<algorithm>/`.
- Converted the full old flat Python/MATLAB example set into grouped schema-output examples for the website-facing `example/` tree.
- Added Python and MATLAB run-all smoke scripts for current and legacy examples, with the reporting probes' intentional fatal paths counted as expected failures.
- Fixed schema result key generation so semantic output names such as `simulation` remain available as top-level schema fields, and isolated MATLAB smoke runs so examples cannot leak variables into each other or fail on legacy names such as `3D.m`.
- Fixed schema-mode downloads so a single returned schema object still receives all image outputs, including secondary outputs such as `indexmap`; positional output-count limits now apply only to `-legacy_output`.
- Added descriptor-less schema fallback naming for older servers: output 1 is `simulation` and output 2 is `indexmap` unless server-published descriptors override those names.
- Updated MATLAB schema examples that read `indexmap` to request an ignored second MATLAB output, keeping them compatible with older mex builds that still use the left-hand-side count as a result download hint.
- Declared `requests` and `tifffile` as Python interface dependencies for examples that download/read public training images, and fixed the legacy Python reporting probe to accept the scalar job id returned by `-submitOnly`.
- Added native CPU Direct Sampling as `ds`, `DS`, and `DirectSampling`, with legacy `ds-l` aliases preserved on the old implementation. Native DS reuses the shared simulation path, vector/full modes, per-node control maps, interface upload plumbing, and OpenMP path scheduling while providing DS-specific sequential TI scanning, threshold acceptance, kernel-weighted mixed mismatch, safe `-ii` handling, and stochastic local rotation/scale transforms.
- Fixed shared interface matrix serialization so native matrices passed to distributed QS JSON parameters are converted before job serialization, any remaining matrix-valued parameter is uploaded as a binary payload before the job JSON is built, residual serialization errors include the offending flag name, MATLAB scalar numeric parameters such as `-k`, `-n`, and `-j` are no longer mistaken for uploadable matrices, and fallback upload checks no longer cast already-normalized string values as native matrices.
- Changed native DS candidate scanning from a random-start contiguous TI segment to an array-free deterministic pseudo-random permutation keyed by global seed, local per-node seed, path order, and variable, and made the DS sample context thread-local for parallel runs.
- Fixed native DS reproducibility for repeated same-seed runs by adding deterministic tie-breakers to explicit simulation-path sorting and `-wPO` dependency sorting.
- Fixed the shared parallel simulation neighbor wait logic for strict-informed samplers such as native DS so a worker waits for earlier-path neighbors instead of dropping still-pending `NaN` values based on thread timing.
- Short-circuited native DS continuous mismatch scoring for `-cn` / `-cnorm` values `1` and `2` so the common norm powers avoid generic `pow` calls in the candidate loop.
- Fixed native DS edge cases where no-neighbor nodes ignored `-ii` TI-selection maps, full simulation indexed cell-level `-ii` maps by full variable slot, multi-kernel runs without `-kii` lost the default kernel weights, TI-border candidates could be accepted from partial data-event support, and categorical outputs could retain isolated one-cell islands.
- Added native DS support for the QS-style `-wPO` path-optimization flag in vector simulation, with explicit `path_optimization=true|false` reporting.
- Updated the native DS Python examples to be fully unconditional, to size destination images from the loaded training image instead of using sparse point conditioning on fixed 180x180 grids, and to pass `-j 1.00001`.
- Added matching MATLAB native DS examples for continuous stone, categorical Strebelle, transform-controlled DS, and full mixed multivariate DS.
- Added deterministic CPU-side QuickSampling search-pattern transforms through `-rmi` rotation maps and `-smi` isotropic scale maps. QS now transforms local neighborhood offsets before matching while leaving the training image unchanged, with support for 2D radians and 3D quaternions.
- Adjusted QS transform matching so transformed offsets are used for simulation-side neighbor lookup while TI scoring keeps the original template/kernel offsets, allowing constant rotations to produce visibly rotated structures.
- Expanded the 2D QS transform Python examples to 500x500 Strebelle simulations with same-seed baseline comparisons, stronger transform maps, `-j 1.0001` parallel execution, and saved comparison figures.
- Added a 2D constant-rotation diagnostic example comparing `-rmi +pi/2` with clockwise and counter-clockwise rotated training images.
- Hardened Python interface handling for `-rmi`/`-smi` so transform-map arrays are forced through the normal ZeroMQ upload path for local and remote servers, and added interface/server/QS validation to reject empty transform-map values.
- Reworked `errorTest` into a reusable `report_probe` utility algorithm that emits structured logs, warnings, progress, metadata, and fatal errors through the current reporting helpers instead of writing only the legacy ad hoc error file path.
- Added Python and MATLAB reporting-probe examples that exercise `-showLogs`, warning propagation, fatal error propagation, and `-returnMeta` through the real interface bindings.
- Made the Python reporting-probe example accept interface builds that return extra trailing values beyond elapsed time and metadata, avoiding fixed-length tuple unpack failures during smoke tests.
- Changed the Python and MATLAB reporting-probe examples so the fatal probe now propagates the native interface exception by default instead of catching it inside the demo script.

## 2026-05-10

- Split server-side reporting into `/tmp/G2S/logs`, `/tmp/G2S/warnings`, `/tmp/G2S/errors`, `/tmp/G2S/progress`, and `/tmp/G2S/meta`, while keeping the server stateless and reusing the existing text-download protocol through conventional artifact names such as `progress_<job>` and `meta_<job>`.
- Added a shared reporting helper for server-launched jobs so the main algorithms can publish structured progress, final timings, warnings, and generic failure metadata alongside the human-readable log.
- Changed status polling to prefer structured progress and metadata files over regex scraping from the plain log, with log parsing kept only as a backward-compatible fallback.
- Updated the Python interface to print warnings in orange and errors in red, keep fatal errors as exceptions, support live log/warning streaming with `-showLogs`, and optionally return final key/value metadata with `-returnMeta`.
- Updated the MATLAB interface so warnings are non-fatal again, warnings use MATLAB's warning channel, fatal errors still abort the call, and `-returnMeta` can return the final key/value summary as a struct.
- Added the same metadata-return and live-log plumbing in the shared interface template and the R binding so the C++ interface layer stays consistent across bindings.
- Updated the main algorithm entrypoints to emit explicit `INPUT`, `PARAM`, and `OUTPUT` log lines so successful image loads, effective parameter values, resumed backups, and written result artifacts are visible in the chronological log instead of only appearing implicitly in raw argv or failure messages.
- Updated `qs` and `snesim` logging for `-wPO`: QS now reports the effective `path_optimization` value in its `PARAM` block, and SNESIM records when `-wPO` was requested instead of letting the flag fall through as an ignored argument.
- Expanded `README.md` and `DOCUMENTATION.md` to describe the stateless cursor-based polling model, `-showLogs` / `-returnMeta`, and the operator-facing meaning of `-wPO` log entries in QS and SNESIM.
- Expanded the MATLAB SNESIM example to use the public Strebelle training image more robustly, with a fallback download path for MATLAB releases that cannot `imread()` HTTP URLs directly, plus elapsed-time reporting.
- Corrected the MATLAB SNESIM example to follow the categorical MATLAB test pattern more closely by casting the Strebelle TIFF and destination grid to `single`, using a normal `-j 0.5` thread setting, and rendering categorical outputs with `imagesc`.
- Updated the SNESIM algorithm page and top-level README to point to the MATLAB/Python Strebelle examples explicitly.
- Fixed the SNESIM `simulation()` call to match the current callback-aware signature, preserving explicit `posteriorPath` tracking and progress callbacks when path optimization is disabled or enabled.


## 2026-05-01

- Added explicit `/tmp/G2S/data` and `/tmp/G2S/logs` writability diagnostics: server startup now probes both runtime directories, upload failures log the failing operation, and payload publication errors print the target path instead of failing silently.
- Added ARM NEON `float` fast paths for `fKst::findKSmallest` so Apple Silicon has smallest-side SIMD parity with `findKBiggest`.
- Hardened `fKst` top-k helpers (`fKb.hpp` / `fKs.hpp`) against `k == 1` boundary reads, fixed SIMD scans so every array value is visited exactly once, and kept randomized SIMD tie handling consistent with scalar threshold comparisons.
- Standardized typo-like internal names across C++ interfaces and examples, including conversion types, frequency memory-address types, cross-measurement helpers, and stale misspelled example filenames.
- Fixed obvious spelling mistakes in comments, status messages, and build helper output.
- Kept gzip-only `DataImage` helpers out of Windows Python extension builds, matching the existing no-zlib wheel configuration.
- Made the Python build preprocess step remove ignored generated source/header mirrors before copying fresh repository trees.
- Documented `build/python-build` generated trees as ephemeral packaging inputs and added server protocol schema/validation notes.
- Documented `.bgrid` / `DataImage` serialization as an internal local-only binary format, not a portable exchange or archival format.
- Clarified the `.gitignore` `*.bgrid` rule to reflect that generated local binary data files should not be tracked.
- Documented the `WITH_VERSION_CONTROL` startup version check as a trusted-network convenience feature and noted that untrusted deployments should build without it or harden it first.
- Clarified `.gitignore` local configuration entries.
- Documented unpinned third-party build downloads as an accepted project tradeoff for current build workflows.
- Restricted `DataImage::write` logical filenames to letters, digits, `_`, `.`, and `-` before creating `/tmp/G2S/data` symlinks.
- Clamped invalid or negative `-maxCJ` values to `1` and fixed the queue limit check to stop at the configured maximum.
- Fixed quantile and CPU-thread accelerator seed conversion to avoid `UINT_MAX` float rounding warnings.
- Documented full-payload `sendData` / `sendJson` transfers as an accepted current workload limitation.
- Documented seeded-run reproducibility as scoped to the same machine, version, build/runtime environment, and thread configuration.
- Recomputed server-side hashes for `.bgrid` and JSON uploads, moved `.bgrid` hashes to the full serialized payload, rejected mismatches, and switched data writes to temporary-file publication so ordinary uploads cannot overwrite existing content-addressed payloads.
- Hardened server startup parsing for `-p` and `-maxCJ` so missing, malformed, or out-of-range values fail cleanly.
- Made unsupported AutoQS full and augmented-dimensional simulation enum cases explicit no-ops during calibration to avoid compiler switch warnings.
- Restricted server job execution to algorithm names registered in `algosName.config` by default.
- Added the `--allow-unregistered-algorithms` server flag for deployments that intentionally need the legacy `./<Algorithm>` fallback.
- Hardened server `KILL` handling so unknown or malformed job ids are rejected instead of risking invalid queue access or process-group signalling.
- Replaced fixed-size stack buffers in remote job argv construction with owned strings and explicit request, algorithm, argument, and argv-count limits.
- Hardened data upload/download handling: request frames now validate hash and job-id lengths, `.bgrid` files must match their actual payload size, serialized dimensions/data sizes are bounded, and truncated or malformed files are rejected before server send or client deserialization.
- Changed server-created `/tmp/G2S` runtime directories from world-writable `0777` to shared service owner/group `0770` permissions.
- Fixed AutoQS calibration noise so random neighbor-offset swaps can select indexes across the full neighbor vector.

## 2026-04-30

- Added `CODE_REVIEW_REPORT.md`, a repository-wide code review covering correctness, data integrity, security, performance, tests, dead code, and maintainability risks.

## 2026-04-27

- Applied small code-quality cleanup: fixed obvious typos, one direct measurement syntax issue, and refreshed maintenance notes.

## 2026-04-19

- Fixed `build/Makefile` `zmq.hpp` bootstrap to work reliably in CI:
  - resolved `include/zmq.hpp` from the Makefile location (independent of current working directory),
  - removed compile-probe-based detection for `zmq.hpp`,
  - added downloader fallback order: `curl`, then `wget`, then `python`,
  - clarified failure message (`curl/wget/python` or manual `include/zmq.hpp`).
- Updated docs and ignore rules for `zmq.hpp` auto-download temp file handling.
