---
title: "Geostatistical simulation with G2S"
description: "Simulate spatial patterns from training images. Try QuickSampling or Echo Sampling in a browser, or connect Python, MATLAB or R to a G2S server."
overview: true
author:
  - Mathieu Gravey
date: 2023-03-13
toc-depth: 2
permalink: /briefOverview.html
redirect_from:
  - /
last_modified_at: 2026-12-23
---

[Browse simulation examples]({{ '/examples.html' | relative_url }}) for gap filling, downscaling, 3D grids and more.

## Run G2S from your code

1. [Install the server and an interface]({{ '/installation.html' | relative_url }}).
2. [Start the server]({{ '/runTheServer.html' | relative_url }}) on your computer or a remote machine.
3. [Choose an interface]({{ '/usingTheInterfaces.html' | relative_url }}) and send your first simulation.

<!-- Temporary 1.0 migration notice: remove once most users have upgraded (see CHANGES.md). -->
> **G2S 1.0 changes what `g2s` returns.** Calls now return one result object (`result["simulation"]`, `result.simulation`, `result$simulation`) instead of several outputs. Existing scripts can add `-legacy_output` to keep the old behaviour. See [Migrating to G2S 1.0]({{ site.baseurl }}/migration-1.0.html).

## Choose an algorithm

Each multiple-point statistics method uses an example, called a *training image*, to simulate new patterns. [Try ES and QS on the same image]({{ '/browser/' | relative_url }}) to see how their results differ.

- **[Echo Sampling (ES)]({{ '/algorithms/EchoSampling.html' | relative_url }})** uses the matches found for neighbouring cells to propose new locations in a training image.
- **[QuickSampling (QS)]({{ '/algorithms/QuickSampling.html' | relative_url }})** can fill gaps, downscale a grid or simulate continuous and categorical variables together. Read the [QuickSampling paper](https://gmd.copernicus.org/articles/13/2611/2020/).
- **[Anchor Sampling (AS)]({{ '/algorithms/AnchorSampling.html' | relative_url }})** compares the same location across a stack of aligned images.
- **[Narrow Distribution Selection (NDS)]({{ '/algorithms/NarrowDistributionSelection.html' | relative_url }})** uses an external variable, such as a grayscale image, to guide the [colorization of remote sensing images](https://doi.org/10.1016/j.isprsjprs.2018.11.003).

[Explore all algorithms]({{ '/algorithms.html' | relative_url }}) or follow the [hands-on MPS course](https://github.com/GAIA-UNIL/Short-course-MPS) with slides, a notebook and a recorded tutorial.
