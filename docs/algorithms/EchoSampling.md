---
title: "Echo Sampling (ES) with continuous and categorical data"
description: "Run Echo Sampling on Stone in the browser, then condition a 3D volume with Python and check how each simulated value relates to the training image."
toc: true
permalink: /algorithms/EchoSampling.html
image:
  path: /assets/social/es.png
  alt: Stone training grid and Echo Sampling result
last_modified_at: 2026-12-23
---

# Echo Sampling (ES)

{% include include_code.md id="es" %}

Echo Sampling builds a short list of training locations for each cell. It shifts matches from nearby informed cells to the new location and adds random candidates. It scores those candidates against the known neighbourhood and samples a match from the ranked list.

[Try categorical Strebelle]({{ '/browser/' | relative_url }}?image=strebelle) or switch to QuickSampling to compare the same training image. The examples use different algorithm settings, so timing alone cannot tell you which result better fits your application.

## Browser demo

The browser accepts one two-dimensional training image and one destination grid, each with a single variable and up to 1,048,576 cells. The first example uses seed 1927. **Run again** chooses a new seed. When you switch between algorithms or images, the page keeps the last result for each combination.

The **Use from Python or MATLAB** section contains an optional connection and code for both languages. Browser ES requires an experimental client that understands ES. A released browser-capable client can still run QS. The code examples on this page use a G2S server with the ES worker installed.

## Inputs and outputs

Use a fully informed training image (`-ti`) and a destination (`-di`) with the same number of spatial dimensions. The native server accepts one variable and supports up to 16 spatial dimensions. Finite destination cells stay fixed. Mark unknown cells with `NaN`.

| Option | Default | Effect |
| --- | --- | --- |
| `-dt` | Set explicitly | Select continuous (0) or categorical (1) values. |
| `-n` | 32 | Limit the number of informed neighbours. |
| `-rmax` | `max(4, floor(L/4))` | Search radius in cells. `L` is the shortest training axis. The 3D example uses 6. |
| `-M` | 8 | Set how many ranked locations to retain at each cell. |
| `-R` | 8 | Set how many random training locations to add when propagation finds candidates. |
| `-k` | 1.5 | Control the choice of rank. A value of 1 takes the best match. |
| `-s` | Clock | Fix a seed for repeatability on the same build. |
| `-j` | 1 | Request a thread count. |

The result contains the `simulation` and a zero-based `indexmap`. Fixed cells use the unsigned 32-bit maximum, 4294967295. Exclude them before looking up training values. When indexing a MATLAB array, account for the zero-based indices and G2S dimension order.

## Condition a 3D volume {#native-python-example}

{% include include_code.md id="volume" %}

See the [native ES reference](https://github.com/GAIA-UNIL/G2S/blob/master/DOCUMENTATION.md#native-echo-sampling) for search kernels, paths, adaptive proposals and CUDA options.

## Does ES support local rotation? {#local-rotation}

No. **Dragging the 3D view moves the camera.** ES keeps the same neighbour offsets in the simulation and the training image. It rejects the rotation map option `-rmi`. The `-R` option controls random candidates.

Suppose the cell immediately to the right of the target matches training location `(10, 8)`. ES proposes `(9, 8)` for the target, one cell to the left. When scoring this candidate, it checks the right neighbour at `(10, 8)`. A local rotation would have to change the offset in both steps.

To vary orientation across a grid, try [QS with a 2D rotation map]({{ '/algorithms/QuickSampling.html' | relative_url }}#2d-rotation-map) or [DS with varying dip in 3D]({{ '/algorithms/DirectSampling.html' | relative_url }}#flat-layers).
