---
title: "Choose a geostatistical simulation algorithm"
description: "Compare the uses of QuickSampling, Echo Sampling, Direct Sampling, Anchor Sampling and other methods available in G2S."
author:
  - Mathieu Gravey
date: 2023-03-13
toc-depth: 2
last_modified_at: 2026-12-23
---


# Algorithms

[Try ES and QS in your browser]({{ site.baseurl }}/browser/) on a continuous or categorical training image. You can also [browse simulation examples by task]({{ '/examples.html' | relative_url }}).

- **[Echo Sampling (ES)]({{ site.baseurl }}/algorithms/EchoSampling.html)** shifts matches from nearby cells and checks additional random locations. See [how ES uses neighbour offsets]({{ site.baseurl }}/algorithms/EchoSampling.html#local-rotation).
- **[QuickSampling (QS)]({{ site.baseurl }}/algorithms/QuickSampling.html)** *(aka. Quantile Sampling)* is a general-purpose pixel-based MPS algorithm that is designed to be robust, efficient, and run in constant time. QS was designed to adapt to your problem; it can be used to do (un)conditional simulation, gap filling, or even downscaling, using continuous or categorical variables or a combination of both. The code was developed without restrictions regarding the dimensionality of the data *(e.g. 1D, 2D, 3D, nD)*.
- **[Anchor Sampling (AS)]({{ site.baseurl }}/algorithms/AnchorSampling.html)** is a location-anchored variant of QS for aligned training-image stacks. It preserves the same path-based simulation philosophy and neighborhood matching logic, but the admissible sampled center value is restricted to the same spatial coordinate across the TI stack. Pronounce it like the French *as* 🂡, or letter by letter as **A, S**.
- **[Direct Sampling (DS)]({{ site.baseurl }}/algorithms/DirectSampling.html)** is a native CPU implementation of the Direct Sampling algorithm. It reuses the modern G2S simulation path and neighborhood infrastructure while using DS-style sequential TI scanning, threshold acceptance, best-so-far fallback, and optional local rotation/scale transforms on search-pattern offsets.
- **[Narrow Distribution Selection (NDS)]({{ site.baseurl }}/algorithms/NarrowDistributionSelection.html)** is an algorithm specifically targeted to simulate spectrally enhanced remote-sensed imagery. It requires an external variable *(for example, a grayscale image)* to control the simulation *(of colors)*.
- **[SNESIM]({{ site.baseurl }}/algorithms/SNESIM.html)** is a categorical search-tree-based MPS algorithm with a dedicated multigrid workflow.
- **[AutoQS]({{ site.baseurl }}/algorithms/AutoQS.html)** is a calibration workflow used to explore QuickSampling settings.
- **[pyDev]({{ site.baseurl }}/algorithms/PyDev.html)** lets you prototype a sequential simulation in Python: G2S handles the path, the neighbour search and the threads, and a Python class predicts each node. It is an optional build target that embeds Python 3.14 or later. See the [pyDev tutorial]({{ site.baseurl }}/algorithms/PyDevTutorial.html) for a first example.

To prescribe local orientation, try [QS with a rotation map]({{ site.baseurl }}/algorithms/QuickSampling.html#2d-rotation-map) or [DS with varying dip]({{ site.baseurl }}/algorithms/DirectSampling.html#flat-layers). To compare two variables in one simulation, open the [interactive QS Fold example]({{ site.baseurl }}/algorithms/QuickSampling.html#3d-simulation-matlab-3d).

The framework can be easily extended to handle most codes that use gridded data. Currently, any compiled code or Python code can be handled.
