---
title: "QuickSampling (QS) for multiple-point simulation"
description: "Simulate a channel network from Strebelle, then explore conditioning, gap filling, downscaling and 3D simulation with Python and MATLAB examples."
author:
  - Mathieu Gravey
date: 2023-03-13
toc: true
redirect_from:
  - /qs
image:
  path: /assets/social/qs.png
  alt: Strebelle training grid and QuickSampling result
last_modified_at: 2026-12-23
---

# QuickSampling (QS) {#quicksampling-qs}

{% include include_code.md id="qs" %}

For related workflows, see [QS Calibration]({{ site.baseurl }}/algorithms/QSCalibration.html), [Distributed QuickSampling]({{ site.baseurl }}/algorithms/DistributedQuickSampling.html) and [Anchor Sampling]({{ site.baseurl }}/algorithms/AnchorSampling.html).

## Parameters for QS

Pass flag and value pairs to `g2s`. For continuous variables, see [L1 and L2 mismatch settings](#l1-mismatch-for-continuous-variables). The [result object]({{ '/usingTheInterfaces.html' | relative_url }}#interface-output-syntax) contains the simulation, index map, time, progress and job ID.

| Flag | Description | Required |
| ---- | ----------- | :------: |
| `-ti` | Training images (one or more images). If multivariate, the last dimension should be the same size as the number of variables, and should also match the size of the array given for the parameter dt. NaN values in the training image will be ignored. Unlike other MPS-algorithms, if there are multiple variables they will not be automatically normalized to be in the same range. | &#x2714; |
| `-di` | Destination image (one image, aka simulation grid). The size of di will be the size of the simulation grid. di can be identical as ti for gap-filing. NaN values will be simulated. Non-NaN values will be considered as conditioning data. | &#x2714; |
| `-dt` | Data type. 0 &rarr; continuous and 1 &rarr; categorical. <red>This is where the number of variables is defined.</red> Provide a list containing zeros or ones representing the data type of each variable. | &#x2714; |
| `-k` | Number of best candidates to consider &#x2208; [1 &infin;]. | &#x2714; |
| `-n` | N closest neighbors to consider. If multiple variables: use a single N value if identical for all variables or use an array of N values if each variable has a different N. | &#x2714; |
| `-ki` | Image of the weighting kernel. Although the use of a kernel is optional, it is highly recommended to specify one. The size of the kernel is also the size of the search neighborhood. The weights in the kernel can be used to normalize the variables. If multiple variables: use a single kernel value if identical for all variables or if each variable has a different kernel, stack all kernels along the last dimension. The number of kernels should then match the size of the array given for the parameter dt. Possibility to use different kernels for different parts of the simulation with the "-kii" parameter explained below. | |
| `-j` | To run in parallel (default is single core). To use as follows '-j', N1, N2, N3 (all three are optional but N3 needs N2, which in turn needs N1). Use integer values to specify a number of threads (or logical cores). Use decimal values &isin;]0,1[ to indicate fraction of the maximum number of available logical cores (e.g., 0.5=50% of all available logical cores). N1 threads used to parallelize the path (path-level) Default: the maximum number of threads available. N2 threads used to parallelize over training images (if many TIs are available, each is scanned on a different core). Default: 1. N3 threads used to parallelize FFTs (node-level). Default: 1. N1 and N2 are recommended over N3. N1 is usually more efficient than N2, but requires more memory. | |
| `-sp` | Simulation path, array of the size of the simulation grid containing values that specify the simulation path (from low to high). Default is a random path. Equal values are accepted but will always be ordered in the same way (i.e. not random). -&infin; values are not simulated. In case of multiple variables, a vector simulation is default (same path for all variables) and the simulation path should be one dimension less than the number of variables. If you prefer a full simulation, provide an array containing the path for each variable and use the "-fs" flag below. | |
| `-s` | Random seed value. | |
| `-W_GPU` | Use integrated GPU if available. | |
| `-W_CUDA` | Select visible CUDA devices by zero-based index or full GPU UUID from `nvidia-smi -L`. You can mix both forms, e.g. <code>'-W_CUDA',0,'GPU-ab112233-4455-6677-8899-aabbccddeeff'</code>. | |
{:.parameter-table}

### Advanced parameters

| Flag | Description | Required |
| ---- | ----------- | :------: |
| `-ii` | Array that specifies for each pixel which training image to sample from. Default: all training images are searched for the best match. | |
| `-kii` | Array that specifies for each pixel which kernel to use. Useful if you want different weight fields when simulating different parts of the di, or if you want certain covariables to only influence parts of your di (e.g. you want a surface variable to only influence the simulation of the top subsurface layer). Usage: provide a list of full kernels in -ki, and only a single image for -kii to specify which full kernel to use at which pixel.  | |
| `-ni` | Array that specifies for each pixel which the number of neighbors. | |
| `-kvi` | Array that specifies for each pixel which the number of best candidates to consider. | |
| `-rmi` | Rotation map input for deterministic local search-pattern transforms. In 2D, provide one channel containing an angle in radians applied in the XY plane. In 3D, provide four channels containing a quaternion `(qx, qy, qz, qw)`. | |
| `-smi` | Scale map input for deterministic local search-pattern transforms. Provide one channel containing a strictly positive isotropic scale. Invalid per-node values are treated as identity scale. | |
| `-far` | Fast and risky &#x1f604;, like -ii but with a random input (experimental). | |
| `-cti` | With this flag QS will treat the training image(s) as periodic (aka circular or cyclic) over each dimension. | |
| `-csim` | With this flag QS will make sure to create a periodic (aka circular or cyclic) simulation over each dimension. | |
| `-adsim` | Augmented dimensionality simulation: allows for 3D simulation using 2D training image, only for categories (Coming maybe some day!). | |
| `-fs` | Full simulation: follows a different simulation path for each variable (as opposed to vector simulation, where the same simulation path is used for all variables). | |
| `-f` | f=1/k equivalent to f of DS with a threshold to 0. | |
| `-nV` | No Verbatim, i.e. prohibits neighbors in the training image to be neighbors in the simulation. (experimental). | |
| `--forceSimulation` | Restimulate a value even if already existing. | |
{:.parameter-table}

### L1 mismatch for continuous variables

QS uses squared differences (L2) by default. Choose `-cn 1` for absolute differences (L1), which give outliers less influence. [Compare L1 and L2 on Stone](#unconditional-simulation-with-the-l1-mismatch).
{: #how-it-works}

| Flag | Default | Effect |
| ---- | ------- | ------ |
| `-cn` / `-cnorm` | `2` | Select `1` for L1 or `2` for L2. |
| `-l1k` | `3` | <span id="approximation-error-and-cost">Set the number of harmonics (integer ≥ 1). More harmonics improve the L1 approximation at greater cost.</span> |
| `-l1w` | `minimax` | Choose `minimax` or `fourier` weights. |
| `-l1r` | `auto` | Use the range of the training and conditioning data or set `min:max`. |
| `-l1refine` | `off` | Rescore candidates with direct L1 on the CPU. Set a positive shortlist size or use `adaptive`. |
{: #parameters}

The first four flags accept one value for all continuous variables or one per continuous variable in `-dt` order. Skip categorical variables.
{: #consequences-to-keep-in-mind}

Refinement applies to the whole simulation. It requires L1 for all variables, complete non-circular training images and finite non-negative weights. It does not support `-adsim`.
{: #refining-candidates-with-direct-l1}

### Deterministic transformed search patterns

QS rotates and scales the search pattern at each node and keeps it fixed throughout the candidate scan. For random variation around the mapped angles and scales, see [Direct Sampling transforms]({{ '/algorithms/DirectSampling.html' | relative_url }}#transforms).

Transforms are deterministic and are associated with each simulated node through optional maps:

- `-rmi` controls local rotation.
- `-smi` controls local isotropic scaling.

For every original sorted QS search-pattern offset, QS builds a simulation-space lookup offset by applying:

1. isotropic scale,
2. rotation,
3. nearest-neighbor integer rounding.

QS reads already simulated values at the transformed offsets, then scores TI candidates with the original sorted offsets and original kernel flat-index mapping. The training image is not transformed. This maps the TI template geometry into simulation coordinates, so a constant `+pi/2` map produces structures comparable to a 90-degree rotated TI. The original QS neighbor order is preserved after transformation; neighbors are not re-ranked. Duplicate transformed simulation offsets are allowed.

Rotation maps are supported only for 2D and 3D simulations. In 2D, `-rmi` has one channel containing an angle in radians applied in the XY plane. In 3D, `-rmi` has four channels containing `(qx, qy, qz, qw)`; quaternions are normalized per node, while invalid or near-zero quaternions use identity rotation. Scale maps have one channel and use strictly positive finite values; invalid per-node scale values use identity scale.

This feature is CPU-only and is compatible with vector simulation and full simulation (`-fs`). It is not used with augmented-dimensional QS (`-adsim`) or GPU execution flags.



## Simulation examples {#examples}

Start with an empty grid, condition a simulation on observations or change the scale and orientation of the simulated patterns. The scripts use a local or remote G2S server. The [Google Colab notebook](https://github.com/GAIA-UNIL/Short-course-MPS/blob/main/MPS_SC_with_QS_Online.ipynb) includes automatic installation and more simulations.

### Unconditional simulation
{% include include_code.md id="unconditional" %}

### Unconditional simulation with the L1 mismatch
{% include include_code.md id="l1" %}

### Conditional simulation
{% include include_code.md id="conditional" %}

### Simulation with multiple Training Images
{% include include_code.md id="multiple" %}

### Multivariate simulation
{% include include_code.md id="multivariate" %}

### Gap filling
{% include include_code.md id="gap" %}

### Downscaling
{% include include_code.md id="downscale" %}

<h3 id="3d-simulation">3D simulation with Damier and Fold</h3>

{% include include_code.md id="three_d" %}

### 2D rotation map
{% include include_code.md id="rotate" %}

### 2D scale map
{% include include_code.md id="scale" %}

### 3D quaternion rotation map
{% include include_code.md id="quaternion" %}

### 3D scale map
{% include include_code.md id="scale_3d" %}

### 2D scale and rotation maps
{% include include_code.md id="scale_rotate" %}

## Diagnostics and job handling

### 2D constant rotation equivalence check
This diagnostic compares a constant `+pi/2` rotation map with simulations using clockwise and counter-clockwise rotated training images. Exact pixel equality is not expected because the TI candidate order changes when the TI array is rotated, but structures should visibly turn and the closer comparison identifies the effective rotation sign convention.

{% include include_code.md id="rotation_check" %}

### Asynchronous mode
{% include include_code.md id="async" %}

### Minimal schema output
{% include include_code.md id="fields" %}

The `example/python/qs/` and `example/matlab/qs/` folders also include scripts for calibration maps, auto-save and pixel-address index decoding. Older scripts in `legacy_example/` use `-legacy_output` for positional results.

## Publication

*Gravey, M., & Mariethoz, G. (2020). QuickSampling v1.0: a robust and simplified pixel-based multiple-point simulation approach. Geoscientific Model Development, 13(6), 2611–2630. https://doi.org/10.5194/gmd-13-2611-2020*

## Benchmarking

This code CAN be used for benchmarking (and I invite you to do so 😉), the code needs to run natively on macOS or on Linux using the Intel Compiler with MKL library. The version needs to be reported, and the time needs to be the time reported by the algorithm (that is the true execution time without taking into account interfaces overhead).

When benchmarking, the code should NOT be used inside a Virtual Machine or through WSL on Windows 10+.

## Advanced

This page provides some additional information on how to do common tasks. It also serves as personal note to myself 😁

### Multiple realization

A question that is frequently asked is how to do multiple realizations. Currently there are three different ways to do it, each one of them has pros and cons.

#### The lazy solution

The simplest solution is to do a for-loop over the realizations. However, in each step the algorithm needs to wait for the data to load, and this creates an overhead

```python
sims1=numpy.empty((250,250,numberOfSimulation));
for i in range(numberOfSimulation):
  result=g2s('-sa',computationServer,'-a','qs','-ti',ti,'-di',numpy.zeros((250,250))*numpy.nan,'-dt',numpy.ones((1,)),'-k',1.2,'-n',50,'-j',0.5,'-s',100+i);
  sims1[:,:,i]=result["simulation"];
```

#### For-loop without overhead

By using the G2S submission queue, it's possible to remove most of the overhead. This is the most versatile solution and it is recommended over the first solution, especially in case the computations are run on another machine. Furthermore, in this solution the parameters can be changed for each realization.

```python
ids=numpy.empty((numberOfSimulation,), dtype='long');
for i in range(numberOfSimulation):
  submitted=g2s('-sa',computationServer,'-a','qs','-ti',ti,'-di',numpy.zeros((250,250))*numpy.nan,'-dt',numpy.ones((1,)),'-k',1.2,'-n',50,'-j',0.5,'-s',100+i,'-submitOnly');
  ids[i]=submitted["job_id"];

sims2=numpy.empty((250,250,numberOfSimulation));
for i in range(numberOfSimulation):
  result=g2s('-sa',computationServer,'-waitAndDownload',ids[i]);
  sims2[:,:,i]=result["simulation"];
```

#### Overdimensioning of the destination image

This is the third solution to get multiple simulations at once. Although this solution looks easier, it has more limitations (e.g., being limited same size, same parameters, etc.), and therefore it is ⚠️ **not guaranteed** to stay functional in the future. This last solution should only be considered in case of extremely parallelized simulations (number of threads >50) and/or extremely small simulations (less than 1e4 pixels per simulation)

```python
result=g2s('-sa',computationServer,'-a','qs','-ti',ti,'-di',numpy.zeros((numberOfSimulation,250,250))*numpy.nan,'-dt',numpy.ones((1,)),'-k',1.2,'-n',50,'-j',0.5);
sims3=result["simulation"];
```

### How to do a simulation by segment

Although QS tends to reduce issues related to non-stationarity, it won't remove them completely. Therefore in cases with high non-stationarity, the challenge is to respect each zone separately. Here we assume that we have different training images for each specific zone.

#### Using a secondary variable

The first solution for doing a simulation by segment is to add a secondary variable with the information of non-stationarity. In this case the setting of the algorithm has to be identical for both training images.

```matlab
ti1=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/bangladesh.tiff');
ti2=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/strebelle.tiff');

dt=[0];
N=300;

ti1_bis=cat(3,ti1,zeros(size(ti1)));
ti2_bis=cat(3,ti2,ones(size(ti2)));

localKernel=cat(3,kernel,padarray(15,25*[1,1]));
% localKernel=cat(3,kernel,kernel);

result = g2s('-a','qs','-ti',ti1_bis,ti2_bis,'-di',cat(3,nan(size(tiSelection)),tiSelection),'-dt',[0,1],'-n',50,'-k',1.5,'-j',0.5,'-ki',localKernel);
sim = result.simulation;
imshow(medfilt2(sim(:,:,1)))
drawnow;
pause(5)
```

#### Using training image indices
The second solution for doing a simulation by segment is to use a training image index map. This requires that each training image represents a stationary subdomain. Also in this case the setting of the algorithm needs to be identical between training images.

```matlab

ti1=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/bangladesh.tiff');
ti2=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/strebelle.tiff');

dt=[0];
N=300;

result = g2s('-a','qs','-ti',ti1,ti2,'-di',nan(size(tiSelection)),'-dt',dt,'-n',50,'-k',1.5,'-j',0.5,'-ki',kernel,'-ii',tiSelection);
sim = result.simulation;
imshow(medfilt2(sim))
pause(5)
```

#### The optimal solution

Using the `-ni` and `-kii` ...
TODO!!

#### Simulating each subdomain sequentially
The last solution for doing a simulation by segment is to do simulations per subdomain. This allows for changing the settings between each subdomain. However each subdomain is simulated sequentially and therefore can be at the origin of some artifacts, regarding the order of simulations.

```matlab
ti1=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/bangladesh.tiff');
ti2=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/strebelle.tiff');

dt=[0];
N=300;

path=reshape(randperm(numel(tiSelection)),size(tiSelection));
p1=path;
p1(tiSelection==0)=-inf;
p2=path;
p2(tiSelection==1)=-inf;
result = g2s('-a','qs','-ti',ti1,'-di',nan(size(tiSelection)),'-dt',dt,'-n',50,'-k',1.5,'-j',0.5,'-ki',kernel,'-sp',p1);
sim = result.simulation;
result = g2s('-a','qs','-ti',ti2,'-di',sim,'-dt',dt,'-n',50,'-k',1.5,'-j',0.5,'-ki',kernel,'-sp',p2);
sim = result.simulation;
imshow(medfilt2(sim))
pause(5)
```
