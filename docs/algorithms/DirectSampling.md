---
title: "Direct Sampling (DS) for continuous and categorical data"
description: "Bend parallel lines in 2D and fold two flat layers in 3D with Direct Sampling. Try Python and MATLAB examples for continuous, categorical and mixed data."
author:
  - Mathieu Gravey
date: 2026-05-16
toc: true
redirect_from:
  - /ds
last_modified_at: 2026-12-23
---

# Direct Sampling (DS) {#direct-sampling-ds}

Native Direct Sampling is available as `ds`, `DS`, or `DirectSampling`. It is a CPU-only implementation integrated with the modern G2S simulation foundation used by QS and AS: random or explicit simulation paths, vector and full simulation, per-node control maps, interface upload plumbing, informed-neighbor filtering, kernel handling, and OpenMP path-level parallelism.

The old DS-like implementation remains available as `ds-l`, `dsl`, `DirectSamplingLike`, and `DS-L`. Those names continue to resolve to the legacy executable and are intentionally separate from native `ds`.

The legacy `ds-l` computes its mismatch with the same cross-correlations as QS and accepts the same L1 settings (`-cn` / `-cnorm` with the values 1 or 2, `-l1k`, `-l1w`, `-l1r`, see [QuickSampling](QuickSampling.md#l1-mismatch-for-continuous-variables)). When every variable uses L1, `-th` is the mean absolute difference as a fraction of the normalisation range, and is not squared; with L2 or a mix of variables `-th` keeps its former meaning.

## Continuous simulation
{% include include_code.md id="ds_continuous" %}

## Parameters

Usage: `result = g2s(flag1, value1, flag2, value2, ...)`

Schema outputs include `result["simulation"]` / `result.simulation`, `result["indexmap"]` / `result.indexmap`, `result["time"]` / `result.time`, `result["progress"]` / `result.progress`, and `result["job_id"]` / `result.job_id`.

| Flag | Description | Mandatory |
| ---- | ----------- | --------- |
| `-a` | Use `ds`, `DS`, or `DirectSampling`. | &#x2714; |
| `-ti` | Training image. Multiple TIs are supported. | &#x2714; |
| `-di` | Destination image. `NaN` values are simulated; finite values are conditioning data unless `--forceSimulation` is set. | &#x2714; |
| `-dt` | Data type per variable: `0` continuous, `1` categorical. | &#x2714; |
| `-th` | Acceptance threshold. DS accepts the first scanned candidate at or below this mismatch. | &#x2714; |
| `-f` / `-mer` | Maximum exploration ratio. TI candidates are visited without replacement through a deterministic pseudo-random permutation. | &#x2714; |
| `-n` | Number of informed neighbors to use, scalar or per-variable. | &#x2714; unless `-ni` is provided |
| `-ki` | Optional kernel image. Kernel weights are honored using the true kernel flat index after neighborhood sorting. | |
| `-sp` | Optional simulation path. Equal path priorities are resolved by index for reproducible ordering. Default is a random path. | |
| `-j` | Number of OpenMP path-level workers. | |
| `-s` | Global seed. DS candidate permutations and stochastic transforms use stateless hash-based draws from this seed. | |
| `-ii` | Optional per-node TI-id map. Invalid values (`NaN`, non-finite, negative, non-integer, or out-of-range) mean unrestricted TI selection. | |
| `-ni` | Optional per-node neighbor-count map. | |
| `-kii` | Optional per-node kernel-index map. | |
| `-kvi` | Optional per-node exploration-ratio map. | |
| `-cti` | Treat each TI as circular during TI-side lookup. | |
| `-csim` | Treat the simulation domain as circular for neighbor lookup. | |
| `-wPO` | Enable vector simulation path optimization. Equal dependency depths are resolved by path index for same-seed reproducibility. This mirrors the QS flag and is ignored by full simulation. | |
| `-fs` | Full simulation: one path entry per variable. | |
| `--forceSimulation` | Simulate finite destination values too. | |
| `-cn` / `-cnorm` | Continuous rooted Lp mismatch norm. Provide one strictly positive value for all continuous variables or one per continuous variable. Default is `2`. | |

## Transforms

DS rotates and scales the sampling neighborhood at each node. It compares the values found there with the original pattern in the training image. Try [parallel lines in 2D](#parallel-lines) or [two flat layers in 3D](#flat-layers).

| Flag | Description |
| ---- | ----------- |
| `-rmi` | Rotation-center map. In 2D it has one angle channel in radians. In 3D it has four quaternion channels `(qx,qy,qz,qw)`. |
| `-rti` | Rotation-tolerance map with the same channel count as `-rmi`. Values are finite and non-negative. |
| `-smi` | Isotropic scale-center map, one strictly positive finite channel. |
| `-sti` | Isotropic scale tolerance, one finite non-negative channel. It is a half-width in log-scale space. |

At each node, DS samples uniformly within the specified tolerances. Zero tolerance gives a fixed transform. DS scales each offset, rotates it, then rounds to the nearest grid cell. [Try rotation and scaling on Stone](#local-rotation-and-scale-transforms).

With positive tolerance, DS rounds sampled 2D angles to the nearest degree and log-scales to the nearest `0.05` before computing and caching offsets. In 3D, DS normalizes quaternions and uses the identity rotation for invalid or near-zero quaternions.

## Mismatch

Categorical mismatch is a normalized weighted mismatch count. Continuous mismatch is a kernel-weighted rooted Lp mismatch using `-cn` / `-cnorm`. The common continuous powers `1` and `2` use direct arithmetic instead of generic `pow` calls. Mixed-variable DS uses a normalized sum across active variables and ignores non-finite neighbor or TI values without consuming support.

For each simulated node, candidate order is a deterministic pseudo-random permutation over the flattened allowed TI cells. The permutation is keyed by the global seed, local per-node seed, simulation path order, and variable, so a fixed explicit path remains reproducible while changing `-s` changes the TI visit order. In parallel runs, DS waits for earlier-path strict-informed neighbors before scoring candidates, so thread timing does not change the data event.

## Simulation examples {#examples}

The first two examples generate simple training images in code, following the idea in Figures 4 and 11 of [Mariethoz and Kelly (2011)](https://doi.org/10.1029/2011WR010412). **Enlarge either pair** to compare simulations with and without rotation using the same seed. Use the native `ds` worker built from the same source as these examples.

### Bend parallel lines in 2D {#parallel-lines}
{% include include_code.md id="ds_lines" %}

### Fold two flat layers in 3D {#flat-layers}
{% include include_code.md id="ds_layers" %}

### Fold a 3D aquifer from three layers {#folded-aquifer}

This example adapts [Figure 11b and 11d of Mariethoz and Kelly (2011)](https://doi.org/10.1029/2011WR010412). The six dip angles come from panel a. We estimated their positions and repeated the training profile on the middle section to guide the simulation outwards.

{% include include_code.md id="ds_aquifer" %}

### Categorical simulation
{% include include_code.md id="ds_categories" %}

### Local rotation and scale transforms
{% include include_code.md id="ds_transforms" %}

### Mixed multivariate simulation
{% include include_code.md id="ds_mixed" %}
