---
title: "Install the Python, MATLAB and R interfaces"
description: "Install the G2S Python package, build the MATLAB MEX interface or prepare the R package. Check that the selected interface loads."
author:
  - Mathieu Gravey
date: 2023-03-13
toc-depth: 3
last_modified_at: 2026-12-23
---

# Installation of interfaces

{% include selector.html kind="language" %}

<div class="langcontent interface python">

### Python

#### Automatic installation

```bash
pip install G2S
```

#### Manual compilation

1. If needed Python and build dependencies: `sudo apt install python3-distutils python3-dev python3-numpy -y`
2. (A C++ compiler with c++17 is required)
3. Go to `build/python-build`
4. Install the Python build/runtime dependencies: `python3 -m pip install -U build numpy pyzmq requests tifffile`
5. Run `python3 setup.py install --user`

#### Check proper interface installation

```python
from g2s import g2s
g2s('--version')
```
</div>

<div class="langcontent interface matlab">

### MATLAB
{% include selector.html kind="platform" %}

<div class="langcontent os linux">

#### Installation on Ubuntu

Use a C++17 compiler and install the ZeroMQ and libsodium development libraries.

```bash
sudo apt install libzmq3-dev libsodium-dev
```

Open MATLAB (R2018a or later), go to `build/matlab-build`, run `CompileG2S` and add the compiled file to your MATLAB path.
</div>

<div class="langcontent os macOS">

#### Installation on macOS

Supported and tested on Apple Silicon (arm64) with Homebrew. Intel Macs are not supported explicitly.

Install the Xcode command line tools, then install ZeroMQ and libsodium with Homebrew.

```bash
brew install zeromq libsodium
```

Open MATLAB (R2018a or later), go to `build/matlab-build`, run `CompileG2S` and add the compiled file to your MATLAB path.
</div>

<div class="langcontent os Windows">

#### Installation on Windows 10

##### Download precompiled interfaces

1. Download [here](https://github.com/GAIA-UNIL/G2S-compiled-interfaces/raw/master/latest/MATLAB/Windows/G2S-latest.win-amd64-matlab.zip).
2. Unzip and add the folder to MATLAB path.

##### Manual compilation

1. (A C++ compiler with c++17 is required)
2. Open MATLAB (R2018a or later)
3. Install a compiler with c++17, available [here (2017 or later)](https://visualstudio.microsoft.com/en/downloads)
4. Go to `build/matlab-build`
5. Run `CompileG2S`
6. Add compiled file in the MATLAB path
</div>


##### Notes

- jsoncpp and cppzmq are bundled in `include_interfaces/third_party` and compiled into the MEX file, so no jsoncpp library needs to be installed.
- `CompileG2S` builds the C++ MEX API interface. To build the older C API interface instead, set the environment variable `G2S_MATLAB_LEGACY_API=1` before running `CompileG2S` (for example `setenv('G2S_MATLAB_LEGACY_API','1')`).

##### Check proper interface installation

```matlab
g2s('--version')
```

</div>

<div class="langcontent interface R">

## R {#R-lang}

The [R package build](https://github.com/GAIA-UNIL/G2S/blob/master/build/rpkg-build/makefile) uses R, Rcpp, a C++17 compiler and ZeroMQ. It fetches additional sources with Git and curl and uses Python 3 to prepare jsoncpp.

From the root of a G2S checkout, the build target prepares the package and calls `R CMD INSTALL`.

```bash
make -C build/rpkg-build build
```

In R, load the package and check the interface version.

```r
library(G2S)
g2s("--version")
```

</div>
