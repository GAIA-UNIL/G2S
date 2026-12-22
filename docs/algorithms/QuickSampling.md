---
title: QuickSampling
author:
  - Mathieu Gravey
date: 2023-03-13
toc: true
redirect_from:
  - /qs
---

# QuickSampling QS

For a lighter parameter-tuning workflow, see [QS Calibration]({{ site.baseurl }}/algorithms/QSCalibration.html).

For cluster-oriented and multi-job distributed execution, see [Distributed QuickSampling]({{ site.baseurl }}/algorithms/DistributedQuickSampling.html).

For the aligned-stack, location-anchored variant of this workflow, see [Anchor Sampling]({{ site.baseurl }}/algorithms/AnchorSampling.html).

## Parameters for QS

Usage: `result = g2s(flag1, value1, flag2, value2, ...)`
Schema outputs: `result["simulation"]` / `result.simulation`, `result["indexmap"]` / `result.indexmap`, `result["time"]` / `result.time`, `result["progress"]` / `result.progress`, and `result["job_id"]` / `result.job_id`.

| Flag | Description | Mandatory |
| ---- | ----------- | --------- |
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

### Advanced parameters

| Flag | Description | Mandatory |
| ---- | ----------- | --------- |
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
| `-cn` / `-cnorm` | Mismatch used for continuous variables, with the same flag as AS and DS: 2 &rarr; squared difference, L2 (default); 1 &rarr; absolute difference, L1, computed as a truncated cosine expansion (see [L1 mismatch](#l1-mismatch-for-continuous-variables)). One value for all continuous variables or one value per continuous variable (e.g., <code>'-cn',2,1</code>). QS accepts only 1 and 2. | |
| `-l1k` | Number of harmonics K &ge; 1 of the L1 expansion, default 3. See [L1 mismatch](#l1-mismatch-for-continuous-variables) for the accuracy and the cost. One value or one per continuous variable. | |
| `-l1w` | Weights of the harmonics of the L1 expansion: `minimax` (default) or `fourier`. One value or one per continuous variable. | |
| `-l1r` | Range `min:max` that the L1 expansion maps to [0, 1], or `auto` (default). One value or one per continuous variable. | |
| `-l1refine` | Optional [direct L1 rescoring](#refining-candidates-with-direct-l1) in CPU QS. Accepts `off` (default), a positive integer or `adaptive`. | |

### L1 mismatch for continuous variables

By default QS compares continuous values with the squared difference (L2). With `-cn 1` a continuous variable is compared with the absolute difference (L1), which penalizes large differences less and is therefore less sensitive to outliers. L2 stays the default and its results are unchanged.

#### Parameters

| Flag | Values | Default | Effect |
| ---- | ------ | ------- | ------ |
| `-cn` / `-cnorm` | `1` or `2` | `2` | Selects L1 or L2. Same flag as AS and DS, but QS accepts only 1 and 2. |
| `-l1k` | integer K &ge; 1 | `3` | Number of harmonics: accuracy against cost, see the table below. No upper limit; a warning is recorded above 10. |
| `-l1w` | `minimax`, `fourier` | `minimax` | Weights of the harmonics. Both never exceed the true L1 and are exact for identical values. `minimax` is fitted to L1 and selects candidates closer to those of the exact L1; `fourier` uses the series coefficients and needs no fit. |
| `-l1r` | `auto`, `min:max` | `auto` | Range mapped to [0, 1]. `auto` takes the minimum and maximum over the training images and the conditioning data. Both bounds can be negative (`-2.5:4`). |

Each flag takes one value for all continuous variables, or one value per continuous variable in the order of `-dt`. Categorical variables are skipped and take no value: with `-dt 1,0,0`, `'-cn',2,1` sets L2 for the second variable and L1 for the third.

#### How it works

QS needs a mismatch that can be written as a sum of cross-correlations. For L2 this is exact (T&sup2;, &minus;2TS, S&sup2;). For L1, values are first mapped to [0, 1] with the range given by `-l1r`, so that a difference d lies in [&minus;1, 1], where

|d| = (4/&pi;&sup2;) &sum;<sub>m&ge;0</sub> (1 &minus; cos((2m+1)&pi;d)) / (2m+1)&sup2;

and each cosine separates into cos(k&pi;T)cos(k&pi;S) + sin(k&pi;T)sin(k&pi;S). QS keeps the first K harmonics (`-l1k`), which adds a cosine and a sine channel per harmonic to the same decomposition as L2 and the categorical variables. Kernel weights, missing values in the training image, multiple training images and multivariate simulations therefore work as with L2.

#### Refining candidates with direct L1

The single `-l1refine` setting applies to the whole query. It leaves the sampling parameter `-k` unchanged. With `-k 1.2`, for example, QS can draw either of the first two ranked candidates.

- `-cn 1` or `-cn 1 -l1refine off` keeps the original cosine ranking.
- `-cn 1 -l1k 2 -l1refine 8` computes four FFT channels per variable and evaluates the eight leading positions per eligible training image by direct weighted absolute differences. It can miss a better position outside this shortlist. The width increases to at least the local rounded-up k.
- `-cn 1 -l1refine adaptive` starts with eight positions per image, again keeping at least the rounded-up k. QS then checks every other position where the lower bound could beat or tie the current last retained score. As better positions enter the selection, that threshold decreases. In the worst case every valid position needs checking.

Both modes use the original training-image offsets and kernel, skip missing query values, respect candidate exclusions, and clamp both values to the range used by the expansion. Output values remain unchanged by clamping. Ties in direct scores use seeded tie-breaking. Use complete non-circular training images, continuous L1 variables only and finite non-negative weights on included lags. GPU and augmented-dimension searches are unsupported.

Adaptive pruning is exact in real arithmetic for valid lower bounds. The implementation compensates for possible overshoot between fit points using a curvature bound and adds a safety margin for single-precision FFT roundoff. This margin is empirical. For an exhaustive cross-check on a small image, set the shortlist width at least as large as the padded FFT grid.

Run `make -C test/qs_l1` for comparisons with brute force and `make -C test/qs_l1 replay` for the CPU query driver. Its input format is described in `test/qs_l1/replay.cpp`. After building QS, run `python3 test/qs_l1/check_cli.py` with NumPy installed to compare adaptive and exhaustive simulations and index maps in 2D and 3D.

#### Approximation error and cost

The truncation is an approximation of L1. The errors below are for one pair of values, as a fraction of the range. The cost is for one continuous variable.

| K | `fourier` max error | `fourier` RMS error | `minimax` max error | `minimax` RMS error | FFT channels | Simulation time vs L2 |
| -: | -: | -: | -: | -: | -: | -: |
| L2 | exact | exact | exact | exact | 2 | &times;1 |
| 1 | 0.189 | 0.101 | 0.121 | 0.074 | 2 | &times;1.0 |
| 2 | 0.099 | 0.052 | 0.055 | 0.033 | 4 | &times;1.5 |
| 3 (default) | 0.067 | 0.034 | 0.035 | 0.021 | 6 | &times;2.0 |
| 5 | 0.040 | 0.021 | 0.020 | 0.012 | 10 | &times;3.0 |
| 10 | 0.020 | 0.010 | 0.009 | 0.006 | 20 | &times;5.3 |

- The maximum error is over all differences in [&minus;1, 1], the RMS error is for differences uniformly spread over that interval.
- FFT channels is the number of forward FFTs per simulated node, and also the number of transformed copies of each training image kept in memory. The time does not grow as fast as the channel count because the inverse FFT and the candidate selection are shared.
- The times were measured on one configuration (stone training image 200&times;200, simulation 500&times;500, `-k 1.2 -n 50`, 6 threads, Apple M1 Pro). Expect the ratios to vary with the image sizes and the hardware.
- With `fourier` weights the maximum error is only reached for values at opposite ends of the range. Near zero the truncated expansion is quadratic: it behaves like L2 for differences smaller than about 1/(4K) of the range, and like L1 beyond.
- The `minimax` weights are those with the smallest maximum error when the constant of the expansion is 1/2; the constant is then lowered so that identical values have a mismatch of exactly zero, which doubles that maximum error (the values of the table) without changing the ranking of the candidates on a complete training image.

#### Consequences to keep in mind

- **A realization differs from the L2 one.** With the same seed, L1 and L2 select different candidates. The statistics stay close; individual pixels do not.
- **Units.** The L1 mismatch is in the units of the variable, as |T &minus; S|, where L2 is in squared units. In a multivariate simulation that mixes L1 and L2 variables, the kernel weights therefore balance the variables differently than with L2 everywhere: rescale the kernels or the variables accordingly.
- **Range.** With `auto`, nothing lies outside the range, because simulated values are copies of training values. With an explicit range, values outside it are clamped for the comparison only (the simulated values are not modified). Keep the range as tight as the data: a range much wider than the data wastes harmonics, since the errors of the table are fractions of the range.
- **Same mismatch across runs.** With `auto`, each run computes the range from its own inputs. When several runs must share exactly the same mismatch (e.g., distributed QS), set the range explicitly.
- **Memory.** Each L1 variable keeps 2K transformed copies of each training image instead of 2.
- **Log.** The settings used are written to the job log for each L1 variable (`variable 0 : L1 mismatch, 3 harmonic(s), minimax weights, range [0, 255]`).

#### Related changes

- **Negative values on the command line.** For every algorithm, a token that starts with `-` followed by a digit or a dot is read as a value of the previous flag, not as a new flag (`-l1r -2.5:4`, `-5`, `-.5`). No flag name starts with a digit or a dot.
- **Reported error with categorical variables.** The part of the mismatch that is the same for every candidate is now read from the right column when a continuous variable follows a categorical one. This changes the reported error of such runs, not which candidate is selected when the training image is complete. Continuous-only L2 runs are unchanged.
- **Several categorical variables.** Each categorical variable now uses its own list of categories when the training image is prepared; before, the list of the first categorical variable was used for all of them.
- **Legacy `ds-l`.** It accepts the same four flags. When every variable uses L1, `-th` is the mean absolute difference as a fraction of the range and is not squared; see [DirectSampling](DirectSampling.md).

### Deterministic transformed search patterns

Native QS can locally transform the search pattern before the candidate search begins. This changes the neighborhood geometry used for matching, but it never transforms the training image itself. The transformed offsets are fixed for the simulated node and reused during the full training-image candidate scan.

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



## Examples
Below are schema-output QS examples. For these examples the G2S server should be installed and running, either on your own machine or remotely. A Google Colab notebook with more examples and an automatic installation of G2S can be found [here](https://github.com/GAIA-UNIL/Short-course-MPS/blob/main/MPS_SC_with_QS_Online.ipynb).

Current examples are grouped under `example/python/qs/` and `example/matlab/qs/`, including schema-output conversions of the old flat examples and transform diagnostics. Older positional-output versions remain under `legacy_example/` and pass `-legacy_output` directly.

### Unconditional simulation
{% include include_code.md examplePath="qs/unconditionalSimulation" %}

### Unconditional simulation with the L1 mismatch
The same simulation with L2, with L1 and its default settings, and with L1 and explicit settings.
{% include include_code.md examplePath="qs/unconditionalSimulationL1" %}

### Conditional simulation
{% include include_code.md examplePath="qs/conditionalSimulation" %}

### Simulation with multiple Training Images
{% include include_code.md examplePath="qs/Multiple_TI" %}

### Multivariate simulation
{% include include_code.md examplePath="qs/multivariateSimulation" %}

### Gap filling
{% include include_code.md examplePath="qs/gapFilling" %}

### Downscaling
{% include include_code.md examplePath="qs/downscaling" %}

### 3D simulation
{% include include_code.md examplePath="qs/3D" %}

### 2D rotation map
This example runs a 500x500 Strebelle simulation with `-j 1.0001`, uploads the transform map through the Python interface, compares the transformed result to a same-seed baseline, and saves a local comparison figure.

{% include include_code.md examplePath="qs/qs_rotation_2d" pythonOnly=true %}

### 2D constant rotation equivalence check
This diagnostic compares a constant `+pi/2` rotation map with simulations using clockwise and counter-clockwise rotated training images. Exact pixel equality is not expected because the TI candidate order changes when the TI array is rotated, but structures should visibly turn and the closer comparison identifies the effective rotation sign convention.

{% include include_code.md examplePath="qs/qs_rotation_equivalence_2d" pythonOnly=true %}

### 2D scale map
This example runs a 500x500 Strebelle simulation with `-j 1.0001`, uploads the transform map through the Python interface, compares the transformed result to a same-seed baseline, and saves a local comparison figure.

{% include include_code.md examplePath="qs/qs_scale_2d" pythonOnly=true %}

### 3D quaternion rotation map
{% include include_code.md examplePath="qs/qs_quaternion_rotation_3d" pythonOnly=true %}

### 2D scale and rotation maps
This example runs a 500x500 Strebelle simulation with `-j 1.0001`, uploads the transform maps through the Python interface, compares the transformed result to a same-seed baseline, and saves a local comparison figure.

{% include include_code.md examplePath="qs/qs_scale_rotation_2d" pythonOnly=true %}

### Asynchronous mode 
{% include include_code.md examplePath="qs/async_status" %}

### Minimal schema output
This minimal example shows the fields returned by the schema output (`simulation`, `indexmap`, `job_id`, `time`).

{% include include_code.md examplePath="qs/unconditional" %}

The same folder also contains examples for calibration maps, auto-save, and pixel-address index decoding.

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
ds=numpy.empty((numberOfSimulation,), dtype='long');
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

```python
ti1=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/bangladesh.tiff');
ti2=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/strebelle.tiff');

dt=[0];
N=300;

ti1_bis=cat(3,ti1,zeros(size(ti1)));
ti2_bis=cat(3,ti2,ones(size(ti2)));

localKernel=cat(3,kernel,padarray(15,25*[1,1]));
% localKernel=cat(3,kernel,kernel);

sim=g2s('-a','qs','-ti',ti1_bis,ti2_bis,'-di',cat(3,nan(size(tiSelection)),tiSelection),'-dt',[0,1],'-n',50,'-k',1.5,'-j',0.5,'-ki',localKernel);
imshow(medfilt2(sim(:,:,1)))
drawnow;
pause(5)
```

#### Using training image indices
The second solution for doing a simulation by segment is to use a training image index map. This requires that each training image represents a stationary subdomain. Also in this case the setting of the algorithm needs to be identical between training images.

```python

ti1=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/bangladesh.tiff');
ti2=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/strebelle.tiff');

dt=[0];
N=300;

sim=g2s('-a','qs','-ti',ti1,ti2,'-di',nan(size(tiSelection)),'-dt',dt,'-n',50,'-k',1.5,'-j',0.5,'-ki',kernel,'-ii',tiSelection);
imshow(medfilt2(sim))
pause(5)
```

#### The optimal solution

Using the `-ni` and `-kii` ...
TODO!!

#### Simulating each subdomain sequentially
The last solution for doing a simulation by segment is to do simulations per subdomain. This allows for changing the settings between each subdomain. However each subdomain is simulated sequentially and therefore can be at the origin of some artifacts, regarding the order of simulations.

```python
ti1=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/bangladesh.tiff');
ti2=imread('https://raw.githubusercontent.com/GAIA-UNIL/TrainingImagesTIFF/master/strebelle.tiff');

dt=[0];
N=300;

path=reshape(randperm(numel(tiSelection)),size(tiSelection));
p1=path;
p1(tiSelection==0)=-inf;
p2=path;
p2(tiSelection==1)=-inf;
sim=g2s('-a','qs','-ti',ti1,'-di',nan(size(tiSelection)),'-dt',dt,'-n',50,'-k',1.5,'-j',0.5,'-ki',kernel,'-sp',p1);
sim=g2s('-a','qs','-ti',ti2,'-di',sim,'-dt',dt,'-n',50,'-k',1.5,'-j',0.5,'-ki',kernel,'-sp',p2);
imshow(medfilt2(sim))
pause(5)
```
