# Browser QS improvements and Echo Sampling release plan

The first ES release should support the page, Python and MATLAB together. Keep the existing synchronous `-sa browser` workflow. The [original public page](https://mgravey.com/mps.online/) runs QS. The [isolated GitHub Pages test](https://mgravey.com/mps.online/thread-test/) and the documentation demo now include both algorithms. On Chromium the test ran both on Stone with four threads after one service worker reload. The single-thread fallback also completed a Strebelle run. The same browser package is in [deploy/](deploy/README.md).

The experimental Python client and standalone MATLAB Data API adapter returned matching conditioned grids for both algorithms. Running the MEX inside MATLAB still needs verification with a working license server. The published test does not update installed clients.

## Proposed client calls

These examples describe the target for a **new Python wheel, new MATLAB MEX and compatible page**. Open the page once and leave it open while making calls. The client creates a short-lived loopback listener. The page fetches the arrays, runs the selected algorithm in a worker and sends the results back. No native G2S computation server is needed.

For a continuous training image `ti` and destination `di` with unknown cells marked by NaNs, Python would use

```python
from g2s import g2s

result = g2s("-sa", "browser", "-a", "es", "-ti", ti, "-di", di,
             "-dt", [0], "-s", 1927, "-j", 4)
simulation = result["simulation"]
indexmap = result["indexmap"]
```

The equivalent MATLAB call would be

```matlab
result = g2s('-sa', 'browser', '-a', 'es', '-ti', ti, '-di', di, ...
             '-dt', 0, '-s', 1927, '-j', 4);
simulation = result.simulation;
indexmap = result.indexmap;
```

Keep `-a qs` and existing QS options working. Accept `es` and `EchoSampling`. Return a float32 simulation, a zero-based uint32 source index map, time, status, progress, the actual algorithm and thread counts. Preserve each client's array orientation. ES uses `uint32` maximum (4294967295) at fixed observations. Mask those cells before indexing. For a single 2D variable in MATLAB, use `flat = ti.'` and `flat(double(indexmap(mask)) + 1)` to read source values in G2S order.

## What was measured

Experiments used an Apple M1 Pro and source revision `f679a8e`. Timings are local observations. Other builds were running during some tests. The QS and ES parameter sets differ and the timings do not establish equal simulation quality.

| Stone 200 × 200, four threads | Time |
|---|---:|
| Deployed QS, Chromium | 9.0 s |
| Rebuilt QS after build fixes, Chromium | 7.0 s |
| QS with mimalloc, Chromium | 5.3–5.6 s |
| QS with SIMD alone, Chromium | 11.1–11.5 s |
| QS with SIMD and mimalloc, Chromium | 3.8–4.2 s |
| Native QS | 3.1 s |
| Standalone ES with mimalloc, Chromium | 0.19 s |
| Standalone ES with mimalloc, WebKit | 0.21 s |

QS used `-k 1.2 -n 50` and ES used its defaults. The ES timings measure the threaded kernel experiment. Client startup, page polling and transfers can dominate a short ES job. A separate 2000 × 2000 QS transfer experiment took 22 ms with bulk copies and 2.4 s with per-element copying.

### Client checks

- The current QS client ran non-square, conditional, categorical, 3D and legacy-output jobs from Python in Chromium. It recovered after cancellation. Loopback also worked in WebKit with a locally served page.
- A separate single-thread ES prototype ran through the same browser tab as QS. Python submitted Stone 200 × 200 and Strebelle 250 × 250 with and without two fixed observations. All 205,000 ES indices matched the native C++ reference built from the same kernel with seed 1927. The test also checked the returned values, fixed cells, sentinel, status and progress. The prototype rejected an unsupported ES option and accepted the next job.
- The MATLAB R2025a MEX compiled. A standalone C++ test using MATLAB's Data API, the G2S array conversions, schema and browser transport matched Python for both 7 × 13 result grids for each algorithm. The test replaced the MATLAB UI and interrupt hooks. A license server connection failure prevented executing the MEX inside MATLAB. An actual MATLAB run remains a release requirement.

## Recommended sequence

1. **Make QS builds reproducible.** Isolate FFTW's C configure flags from the outer C++ build and compute the linear offset as `std::ptrdiff_t` for 32-bit Wasm in [l1Refinement.hpp](../include/l1Refinement.hpp). Build both bundles from an empty cache in CI. Generate the deployment folder from the tested code, including the worker, page and matching Wasm files. Compare the deployed version identifier with the build.
2. **Protect correctness before changing performance.** The current JS bridge silently drops some flags, including `-cn 1`, and the page can supply seed zero when the caller omits the seed. Pass supported arguments through the native parser, reject unsupported ones by name, and preserve the distinction between an explicit zero and an omitted seed. Return actionable input errors.
3. **Make each client call finite and unambiguous.** Update [the shared interface](../include_interfaces/interfaceTemplate.hpp), [transport](../src_interfaces/browserTransport.cpp) and [page bridge](src/g2s-bridge.js) together. Keep protocol v1 for QS and require an ES capability in v2 before a page can claim ES. Older pages can ignore the algorithm and run QS. Require agreement between requested, claimed and returned algorithms, and allow only one claimant. Polling a session must never extend the initial claim deadline. Enforce `-TO`, report an upgrade or refresh hint, support cancellation and discard failed workers. Use a short discovery interval while waiting for a job and back off while idle. Keep a loopback-only listener, nonce and explicit origin. Align any custom port with the page endpoint and CSP.
4. **Speed up QS.** Replace per-element JS reads and writes in [the bindings](../src/qsWasmBindings.cpp) with bulk typed-array copies. Copy outputs before freeing native storage. Test FFTW generic SIMD128 with mimalloc together, retaining a compatible fallback. SIMD can change FFT rounding and selected neighbours. Validate numerical quality and conditioning across builds before shipping.
5. **Add a separate ES module.** Split the CPU kernel in [es.cpp](../src/es.cpp) from CLI parsing, job management and file publication. Pass arrays in memory, reuse progress and cancellation, and load ES only when selected. ES needs no FFTW. Start with one training image, one destination, variable types, fixed observations, 2D and 3D, single and threaded execution. Validate memory before allocation. Include the kernel and path options when supported. Explicitly reject GPU, unsupported penalty models and other unsupported options. Do not copy the prototype's in-memory file staging into the release.
6. **Release the three surfaces together.** Provide a QS/ES selector, an indication of the active client and device limits, and working examples for both languages. Offer local page hosting for environments where a remote page cannot reach loopback. WebKit blocked the hosted HTTPS-to-HTTP loopback test. Verify real Safari and Firefox before advertising them. Test the Chrome local-network permission flow. Keep the native server available for large grids and unsupported features.

## Release tests

Run the following checks on the page, the packaged Python wheel and the compiled MATLAB MEX.

- Check rectangular 2D and 3D, categorical and continuous data, conditioning, dtypes, dimensions, metadata, explicit and omitted seeds, missing arguments and unsupported flags. Compare fixed-seed ES source indices at one, four and eight threads against a reference with a matching standard library.
- Exercise stale pages, two tabs, timeouts before and after the claim, progress, cancel, memory failure and the next valid job. A stale page must never report success for the wrong algorithm.
- Measure cold load, page discovery, transfer, compute and time until results reach the caller separately. Retest on a phone and a low-memory device. One threaded Chromium smoke test timed out under load before four successful reruns.
