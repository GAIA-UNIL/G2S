# Native QuickSampling on NVIDIA GPUs

13 December 2026 · TW · RTX PRO 6000 Blackwell Server Edition

**Recompute categorical and mixed simulations made with the affected plugin.** A plausible value at the reported TI index does not establish that the surrounding pattern matched. Rebuild QS, AutoQS and the plugin together. A CUDA request now fails if a CPU-only executable or an incompatible plugin is used.

[Tests and build instructions](../../test/qs_cuda/README.md) · [Per-call measurements and hashes](runs.csv)

## Why categorical QS inverted the classes

Write $x$ for a TI value at a candidate's neighbour, $y$ for its conditioning value and $w$ for the kernel weight. Sums run over informed offset–variable pairs. For a complete TI, [the coefficient matrices](../../include/DataImage.hpp) give the following real score after restoring the continuous constant.

$$
S = \sum_{\rm cat} w[x=y] - \sum_{\rm cont} w(x-y)^2.
$$

One-hot indicators contribute a positive dot product. The continuous terms from correlation are $-wx^2+2wxy$. The term $\delta_0=-\sum_{\rm cont}wy^2$ depends only on the event. An unscaled inverse FFT from a grid of volume $N$ returns $R=N(S-\delta_0)$. Within one TI the ordering of $R$ is exactly the ordering of $S$ in real arithmetic. Shifting every categorical match count by minus its total weight would give negative mismatches and would preserve this ordering.

[CPU QS](../../include/quantileSamplingModule.hpp) seeks the largest score. The old CUDA path enabled `_trueMismatch`, restored $R/N+\delta_0$, and chose the smallest magnitude with [cuBLAS Isamin](https://docs.nvidia.com/cuda/cublas/index.html#cublasi-t-amin). With four unit-weight binary observations, a perfect categorical match scores 4 and its opposite 0. A continuous match scores 0 and its opposite −4. The same absolute minimum therefore picked opposite patterns only in the categorical case. Mixed scores can lie on either side of zero. Index conversion alone could never account for those opposite rankings.

## Selection and normalization

- **Complete TIs** use raw $R$ on both devices. Only retained scores need division by their own $N$ before a multi-TI merge. The shared constant cancels. The explicit mismatch mode remains available for diagnostics. A constant added to the wrong expanded column previously affected mixed diagnostics.
- **Missing data** change the overlap per candidate. For each jointly observed pair accumulate weighted categorical mismatches or squared differences into $D$ and weights into $W$. The existing QS cross-measurement rule maximizes $-|D|/W^4$. Both FFT maps carry $N$. The [shared calculation](../../include/qsScore.hpp) divides both maps by $N$ first and forms the fourth power in double precision. This removes a spurious $N^{-3}$ across TIs and prevents overflow in $(NW)^4$. Invalid centres, nonfinite results and unresolved overlap are excluded. For nonnegative weights the cutoff is the larger of half the smallest positive active weight and $16\epsilon_{\rm float}\sum |w|$. The latter may discard tiny overlaps with extremely disparate weights. This is a numerical guard, not a new statistical weighting model.
- **Categorical groups** use their own alphabets. Unknown observations stay unknown through indicator expansion. A categorical group contributes its weight to overlap once, regardless of its alphabet size. Kernels and constant terms use the corresponding expanded columns.
- **Geometry** uses the actual TI period for circular transforms. A wrapped event that visits the same cell more than once adds the weighted powers. Bounded TIs keep FFT padding and exclude borders, padding and events that cannot fit. The flipped CUDA border kernel had the wrong axis check. Source masks undo reversal and event translation independently on each axis. Point and radius exclusions run on the device. Only the current event length is copied and scattered when reusing buffers.
- **Selection** uses [a shared signed comparator](../../include/qsCudaSelection.hpp) and [two CUB block reductions](../../src/NvidiaGPUAcceleratorDevice.cu). Each disjoint partition retains its best two or four entries. An entry below the local cutoff cannot be in the global top batch. A final block merges the lists, stores zero-based winners and sets just those cells to negative infinity for subsequent batches. No index can win twice. Scratch and pinned result buffers are reused. There is one result transfer and one stream wait per lookup. The former one-based `Isamin` and `copyAndRemove` path is gone.
- **Validity and ties** exclude NaN and both infinities on CUDA. Exact finite ties use a permutation of the candidate index keyed by the event seed. No tolerance changes the ranking of unequal scores. CPU retains its established tie sampler. QS draws fractional ranks from the usable part of the list. When exhausted, the plugin returns `(-∞, UINT_MAX)` entries. An empty distribution stays empty. Vector and full QS report failure if a required pattern has no source, releasing dependent workers. The marginal sampler for events without conditioning remains separate.

### Review and alternatives

Independent reviews by Claude Opus 5.5, Gemini 4 Neon and GPT-6.3 Astra were exchanged and challenged before implementation. They agreed on the signed maximum, explicit validity, neighbourhood reuse, cross normalization and reproducible tie handling. The reviewers differed on batch width, overlap tolerance and changing the CPU tie sampler. Two and four entries cover common QS settings without large per-thread lists. CPU tie handling was retained to limit changes to existing simulations. No claim is made that this batch width is optimal on every GPU.

| Approach | Decision |
|---|---|
| Shift positive similarities to negative mismatches | Equivalent for complete data in exact arithmetic. Magnitude selection still misorders positive roundoff and negative residuals. |
| Transform the map for cuBLAS | Needs another full pass or additional fusion. `Isamax` would favour large errors and masked infinities. Both absolute extrema lose sign. |
| Repeat a device-wide signed ArgMax | Could work with a validity and tie comparator. Repeats the map read and exclusion work for every rank. |
| Batched CUB BlockReduce | Chosen. Two launches per batch, no host wait between ranks, one map read for the usual $k=1.5$. Larger $k$ costs $\lceil k/4\rceil$ scans. No cuBLAS dependency. |
| Fuse normalization and geometric masks into selection | Could save bandwidth on incomplete TIs. Deferred to keep indexing and mask rules independently testable and to avoid repeating those computations for larger $k$. |

## Validation protocol

The EchoSampling archive contains 51 original calls. I checked the records and hashes separately, then reproduced the failure on TW using the unmodified binaries from `439ed3449bca7f75307ace79ccbc8bf72818acc1` before editing the algorithm. The working checkout was `fc2a79ba1b8bdd3723cd2421904dbc8b9711d326`. Its scoring code still used the same selector. GPU UUID support from `d4bad776` was present on another local branch and was incorporated into this checkout.

Each fresh call ran a private native server with a read-only TI directory, a private network and temporary directory, and a cooperative lock for the RTX. Only the device node corresponding to `GPU-33fb1f18-5e00-a018-72c3-a79b18009ece` at `0000:C8:00.0` was exposed alongside the NVIDIA control and UVM nodes. UUID, bus, minor 0 and CUDA ordinal 0 were checked. The H200 was excluded. The original build used ordinal 0 inside that isolation. The corrected jobs used one explicit UUID per CUDA worker. The machine had an EPYC 9755, CUDA 13.4, driver 595.112.07 and an `sm_120` build.

Monitoring checked the native QS PID, its plugin and cuFFT mappings, its presence during simulation and positive per-process SM utilization. The original binary also used cuBLAS. Resident processes, including vLLM engines, could remain idle. Timing exclusions cover sampled foreign GPU work, changes to other resident processes, monitor gaps of 100 ms or more and more than 20 other busy CPU cores on average. Monitoring cannot rule out bursts below the sampling resolution. Excluded runs remain in the data. A clean interval describes resource isolation only. The original categorical simulations are invalid regardless of timing status.

The input images were the full Strebelle 250 × 250, fold 180 × 150 × 120 and Stone 200 × 200 TIs. Binary probes withheld every tenth cell along each axis of a 960² two-slab destination and every sixth cell of a 96³ destination. Stone used a tiled continuous image with 256 distinct intensities. Checks cover every informed destination value, returned index bounds, the value at the indexed TI cell and each of its four or six face neighbours. The first two binary probes used one CUDA worker, 32 neighbours, $k=1.5$, seed 20261212 and `-wPO`. Stone used $k=1$.

| Probe | Original CUDA correct centres | Corrected CUDA correct centres | Corrected source faces |
|---|---:|---:|---:|
| Strebelle categorical | 0 / 9,216 | 9,216 / 9,216 | 36,864 / 36,864 |
| Fold categorical | 0 / 4,096 | 4,096 / 4,096 | 24,576 / 24,576 |
| Strebelle continuous | 9,216 / 9,216 | 9,216 / 9,216 | 36,864 / 36,864 |
| Fold continuous | 4,096 / 4,096 | 4,096 / 4,096 | 24,576 / 24,576 |
| Stone continuous | 10,000 / 10,000 | 10,000 / 10,000 | 40,000 / 40,000 |

The original continuous controls are from the preserved EchoSampling suite. In the new original-code categorical runs `old2` and `old3`, all 61,440 source faces were wrong. The corrected two-CPU plus two-CUDA Strebelle run also passed all 9,216 centres and 36,864 faces. Fixed binary continuous controls are `numgap2` and `numgap3`.

The final source matched all 16 modified native files and makefiles on TW by SHA-256. The final-build `signed2` and `signed3` runs reproduced both the simulation and index-map hashes of the clean `g2f` and `g3f` calls. Other processes appeared during both final runs, so neither timing is used. Of 62 new server calls, 39 passed the timing checks and 23 were excluded. These counts exclude standalone score tests and build checks.

The [synthetic server tests](../../test/qs_cuda/gaps.py) also restored every gap and every conditioned value. The six extended CUDA cases had 14,400 gaps each. They included three nonconsecutive classes, two categorical alphabets with a continuous channel, missing TI cells, unequal TIs, a 101 × 137 circular TI, `-nV` and spatially varying neighbourhood and rank maps. They exercised $n=8,12,16,24,32$ and $k=1,1.5,2,2.5,3,3.5,4$. CPU controls passed all eight synthetic cases. The CSV omits face counts for these cases because their tests use assertions for all informed source faces.

### Independent score checks

[The C++ tests](../../test/qs_cuda/scores.cpp) calculate scores by enumerating the spatial neighbours at every candidate in a 17 × 7 TI. They check FFT-space round trips, score and support maps before selection, and the direct score at each of seven distinct returned positions against the sorted spatial reference. This allows different ordering within an exact tie. Shrinking each event from five offsets to three and then two exercises reuse on the same worker. In complete-data diagnostics the constant is explicitly restored. The production raw-score setting is also exercised by a 3-cell TI competing with a 1,024-cell TI, including CPU/CUDA pairings and a top 32.

The remaining checks include a synthetic signed map with NaN, both infinities, exact ties, exhaustion and repeated seeds, a zero-support and denominator-overflow check, wraparound aliases, radius masking, and an event too wide for a bounded TI. The NVIDIA plugin passed Compute Sanitizer memcheck with zero reported errors. Local direct-score tests passed AddressSanitizer and UndefinedBehaviorSanitizer. All 90 existing 1D, 2D and 3D sampling comparisons matched. The related native AS, DS, DS-L, NDS and AutoQS targets built. These builds do not constitute end-to-end testing of those algorithms.

On the final plugin, all 18 event and geometry combinations passed on CPU and CUDA. These include unknown categorical observations, separate missingness per TI channel and unequal kernel weights with a continuous target. The worst absolute error against direct spatial summation was **7.63 × 10⁻⁶** in score units. No rank error exceeded the test tolerance. Three extended Compute Sanitizer runs returned program status 0 and zero memory errors. Their monitoring wrappers rejected the intervals because other GPU processes changed. The raw logs retain these failures separately from the numerical results.

## Spatial statistics

The table uses seed 20261212. The reference CPU used 128 workers. The RTX used eight workers in 2D and three in 3D. For each axis and lag $h$, $\gamma(h)=\tfrac12\operatorname{mean}((Z(x+h)-Z(x))^2)$. Agreement at lag 1 for binary images is $1-2\gamma(1)$. TV is half the sum of absolute differences between the eight binary triple frequencies at offsets $(0,h,2h)$ in simulation and TI. Axis-specific metrics are averaged with equal weights. Lower TV means closer multipoint frequencies. The CSV includes all three lags.

| Image or run | Class 1 | Agreement | γ(1) | γ(3) | γ(6) | TV(1) |
|---|---:|---:|---:|---:|---:|---:|
| Strebelle TI | 26.74% | 95.39% | .0231 | .0681 | .1345 | 0 |
| CPU 768² | 28.04% | 94.96% | .0252 | .0710 | .1371 | .0154 |
| Original CUDA 768² | 49.50% | 44.43% | .2779 | .2523 | .2508 | .7200 |
| Corrected CUDA 768² | 28.36% | 94.83% | .0259 | .0725 | .1397 | .0199 |
| Fold TI | 38.32% | 93.84% | .0308 | .0920 | .1765 | 0 |
| CPU 28³ | 40.46% | 93.69% | .0316 | .0917 | .1729 | .0441 |
| Original CUDA 28³ | 50.71% | 44.68% | .2766 | .2460 | .2485 | .6855 |
| Corrected CUDA 28³ | 29.73% | 94.91% | .0255 | .0726 | .1398 | .1017 |
| Corrected CUDA 48³ | 36.40% | 93.69% | .0316 | .0933 | .1820 | .0401 |

The original 768² repeat `old768` yielded 49.47%, while `oldstat2` yielded 49.50%. The latter has the full spatial measurements. The corrected 28³ proportions were 29.73%, 34.51% and 33.16% for seeds 20261212–20261214. All three are below the fold TI proportion. The larger 48³ example is closer. These short pilots show restoration of spatial continuity and a major reduction of triple-frequency error. They do not establish equality of the CPU and CUDA distributions or rule out residual facies bias. cuFFT and FFTW round differently, and the backends resolve exact ties differently. Single-precision FFTs may still lose distinctions for very large continuous offsets or nearly equal scores.

## Timings

Paired pilots use seed 20261212. Native seconds are the G2S `result["time"]` simulation timer, cross-checked against the worker's `duration_ms`. Wall seconds cover the complete client call, including transfer and retrieval. Each cell below gives native / wall seconds. These are individual clean calls, without averaging contaminated repetitions. Original categorical times measure the cost of the faulty code only.

| Grid, type | CPU 128 | Original CUDA | Corrected CUDA | Native time reduction |
|---|---:|---:|---:|---:|
| 768² categorical | 2.822 / 4.423 | 9.387 / 10.448 | 7.072 / 8.037 | 24.7% |
| 28³ categorical | 47.920 / 49.305 | 3.504 / 4.542 | 3.165 / 4.554 | 9.7% |
| 768² continuous on binary TI | — | 9.467 / 10.453 | 6.828 / 8.034 | 27.9% |
| 28³ continuous on binary TI | — | 3.506 / 4.542 | 3.141 / 4.553 | 10.4% |
| 48³ categorical | — | — | 14.951 / 16.010 | — |
| 48³ continuous on binary TI | — | — | 14.775 / 16.008 | — |

These timings use `ref2`, `ref3`, `oldstat2`, `oldstat3`, `oldnum2`, `oldnum3`, `c2a`, `c3a`, `n2a`, `n3a`, `c48a` and `n48a`. The three clean 28³ categorical runs across seeds took 3.074–3.223 native seconds, median 3.165. The shorter native timer in 28³ did not translate to a shorter client call. The benchmarks compare complete builds. They do not isolate kernel-level speedup.

The clean corrected timings are from `fix2`. The final `signed` build adds the compatibility check and moves the finite check inside the shared candidate insertion code. Sustained activity from other jobs prevented clean final-build timing repeats. No timing improvement is claimed specifically for that last refactor.

At constant throughput, `7.072 × (4000/768)²` gives **192 s** for 4,000² categorical and `14.951 × (256/48)³` gives **37.8 min** for 256³ categorical. The corresponding continuous projections are **185 s** and **37.4 min**. These projections exclude client overhead. The large grids were not run. Throughput depends on TI size, kernel, rank and available GPU resources. Circular prime-length transforms can cost more than padded ones.

## Reproducing the audit

Run [the test targets](../../test/qs_cuda/README.md) to check a new build. The separate TW validation directory is `$HOME/EchoSampling-ml-tw/run-20261212/qs-fix-D0R8FPgz`. It contains per-call results, hashes, monitoring samples, executable snapshots, launch scripts and individual logs. The original `qs_rtx` workspace was left intact. With a copy of the new raw records, regenerate the table from the repository root.

```sh
python3 benchmark/qs_cuda/audit.py /path/to/qs-fix-D0R8FPgz/runs > /tmp/qs-runs.csv
cmp benchmark/qs_cuda/runs.csv /tmp/qs-runs.csv
```

`timing` marks the checks described above. `sm` is the peak sampled utilization of the QS process in percent. `foreign` counts positive samples for other processes. `mean` is the array mean, interpretable as a proportion only for binary data. `dt` is 1 for categorical and 0 for continuous on the original fixtures. Named entries refer to the synthetic cases. The varying case overrides `n` and `k` via maps. `qs` and `plugin` contain the SHA-256 of each binary present in the workspace. CPU calls did not load the plugin.

The build column separates the unchanged baseline (`original`), the initial signed reduction (`fix1`), the version with oversized-period folding and empty-set failure propagation (`fix2`), and the version that also verifies the plugin interface and shares its comparator with CPU-only CI (`signed`). The same-seed repeats `cat2a` and `cat2r`, and `cat3a` and `cat3r`, had identical simulation and index-map hashes. `c2a` and `c3a` also reproduced those hashes. Reproducibility was checked for these configurations only.
