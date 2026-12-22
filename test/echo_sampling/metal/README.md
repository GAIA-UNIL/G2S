# Metal feasibility check for categorical Echo Sampling

This standalone prototype compiles the unweighted, zero-penalty categorical
scorer and top-eight reduction for 2D and 3D events. It exposes no G2S worker
option. The checker uses the macOS runtime shader compiler and requires
access to a Metal device. Run from this directory on a Mac with Xcode tools.

```sh
out=$(mktemp -d)
xcrun clang++ -std=c++17 -Wall -Wextra -Werror -fobjc-arc \
    -framework Foundation -framework Metal compile.mm -o "$out/check"
"$out/check"
```

The check builds a compute pipeline and verifies the threadgroup limits.
It creates no command queue, dispatches no work and verifies no numerical
outputs. A successful build establishes compiler compatibility only.

## Buffer contract

Use one 1D group of 64 threads per event. Buffer slots in `top8.metal` use
the declarations in `EchoMetalABI.h`. Offsets into arrays count elements.

| Slot | Buffer | Contents |
| --- | --- | --- |
| 0 | `EsBatch` | Counts of events, candidate indices, observations and training cells |
| 1 | `EsEvent[]` | Slices into buffers 2 and 4, plus the native per-event tie salt |
| 2 | `EsObservation[]` | Signed x-fastest training-image offset and observed category |
| 3 | `unsigned[]` | Training categories, up to 2³¹ − 1 cells |
| 4 | `unsigned[]` | Zero-based candidate centers, with optional duplicates and missing indices |
| 5 | `EsResult[]` | Eight distinct ranked indices per event, padded with `0xffffffff` |

Encode finite float32 labels consistently in both buffers using their bits
with both signs of zero mapped to zero. Reserve the missing sentinel for
indices. The producer must check each candidate against the feasible box
on every axis before flattening. A flat bounds check alone cannot catch
row or slice wraparound. Each event has 1–32 neighbors and at most 296
proposals, including up to 32 extra draws. The shader removes all copies
of each winning center. Ties use the same seeded permutation and source
index ordering as native ES.

## Remaining integration

A full backend needs path preparation, conditioning, candidate propagation,
exhaustive fallback, adaptive decisions, selection and output publication.
Keep state on the device and issue one serial dispatch per dependency level.
Check both outputs against native categorical ES on a Metal host, including
duplicate centers across lanes, ties, empty lists and thin volumes. Continuous
and weighted scoring need separate precision validation because the existing
CPU and CUDA paths accumulate in double precision and Metal lacks native
FP64. An AMD HIP port could use the same flat buffers and reduction order
with block barriers, avoiding any assumption about wavefront width. Neither
a HIP build nor a Metal simulation is part of this check.
