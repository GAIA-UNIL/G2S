---
title: Installation of the server
author:
  - Mathieu Gravey
date: 2023-03-13
toc-depth: 3
---


## Installation of the server {#installServer}
<!--Tab Buttons-->
<div class="tab">
  <button class="tablinks" onclick="openTab(event, 'linux','os')">
    <img src="{{ site.baseurl }}/assets/images/linux.png" alt="Linux">
  </button>
  <button class="tablinks" onclick="openTab(event, 'macOS','os')">
    <img src="{{ site.baseurl }}/assets/images/apple.png" alt="macOS">
  </button>
  <button class="tablinks" onclick="openTab(event, 'Windows','os')">
    <img src="{{ site.baseurl }}/assets/images/Windows.png" alt="Windows">
  </button>
  <a href="cluster.html">
    <button class="tablinks">
      <img src="{{ site.baseurl }}/assets/images/cloudGear.svg" alt="cluster">
    </button>
  </a>
</div>

<div class="langcontent os linux">

### Installation of the server on Ubuntu

1. Install linuxbrew `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`
2. Run `brew install open-geocomputing/brew/g2s`
3. Use the `g2s` command 

</div>

<div class="langcontent os macOS">

### Installation of the server on macOS

1. Install homebrew if not already done `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`
2. Run `brew install open-geocomputing/brew/g2s`
3. Use the `g2s` command 

</div>

<div class="langcontent os Windows">

### Installation of the server on Windows 10

1. Check that the latest updates of Windows are installed
2. Install WSL following [these instructions](https://docs.microsoft.com/en-us/windows/wsl/install-win10), and select a Linux distribution (we recommend choosing Ubuntu for beginners).
3. Install linuxbrew `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`
4. Run `brew install open-geocomputing/brew/g2s`
5. Use the `g2s` command 
</div>


<div class="langcontent os linux">

### Installation of the server manually from source on Ubuntu

#### Automatic with GCC on Ubuntu

1. First clone the code from this GitHub: `git clone https://github.com/GAIA-UNIL/G2S.git`
2. Then run `build/c++-build/install_needs_W_VM.sh`

#### Manual (including Intel C++ Compiler)

1. First clone the code from this GitHub: `git clone https://github.com/GAIA-UNIL/G2S.git`
2. Basics for compiling are needed (e.g. on Ubuntu: build-essential).
3. The following packages are required: ZMQ, JsonnCpp and zlib for G2S; fftw3 for QS and NDS (single precision) and for fftma/spectral (double precision; libfftw3-dev provides both).
4. To install them on Ubuntu: `sudo apt install build-essential libzmq3-dev libjsoncpp-dev zlib1g-dev libfftw3-dev libcurl4-openssl-dev -y` (libcurl4-openssl-dev is optional).
5. The C++ extension for ZMQ is required too, and can be installed via: `wget "https://raw.githubusercontent.com/zeromq/cppzmq/master/zmq.hpp" -O ./include/zmq.hpp`
6. Go to the build subfolder.
   Optional, recommended for QS and NDS speed: run `make fftw-simd` first. It builds a SIMD-optimized single-precision FFTW (NEON on ARM, SSE2/AVX/AVX2 on x86-64) that the following `make` links in place of the system FFTW (fftma/spectral still use the system double-precision FFTW).
7. Run: `make -j`, if the Intel C++ compiler is installed, the adapted version will be compiled too. The Intel compiler can be downloaded freely in many cases: [here](https://software.intel.com/en-us/qualify-for-free-software).
   To manually select between GCC or Intel compiler use `make c++ -j` or `make intel -j`, respectively.
8. Run: `make install`

#### Optional: GPU back ends of the Gaussian algorithms

`tb`, `fftma`/`spectral` and `kriging` accept `-W_GPU` (OpenCL) and `-W_CUDA` (see their pages for what runs on the device and when it pays off). The OpenCL back end needs OpenCL and clFFT at build time; most systems no longer package clFFT, so in the `build` folder run `make clfft` before `make`: it downloads clFFT 2.12.2 (checksum verified), builds it as a static library with cmake, and installs it only under `build/clfft/install` (ignored by git), which `make` then uses and enables OpenCL (`WITH_OPENCL`). It needs cmake and the OpenCL headers and library (on Ubuntu: `sudo apt install cmake ocl-icd-opencl-dev opencl-headers`, plus the OpenCL driver of the GPU). Without it, the executables are built without OpenCL and `-W_GPU` runs on the CPU with a message in the log. On an Apple M1 Pro the GPU is roughly at par with the CPU (see the [turning bands]({{ site.baseurl }}/algorithms/TurningBands.html#gpu) page), so this is optional.

When the build finds `nvcc`, it builds `g2s_cuda.so` beside the executables. `make install` copies the library with them. The Gaussian algorithms load it at run time with `-W_CUDA`. The CUDA tests passed on Linux x86-64 with CUDA 13.4 on both the NVIDIA H200 NVL and RTX PRO 6000 Blackwell Server Edition.

When supported by `nvcc`, the build uses `-arch=all-major` to include machine code for the major GPU generations. This avoids relying on the driver's ability to compile newer PTX on those GPUs. To build only for the GPUs visible on the build machine, run `make -C build c++ G2S_CUDA_ARCH=native` from the repository root. Older compilers without `all-major` use their default target unless you set `G2S_CUDA_ARCH`.

From the repository root, run `make -C test/geostat_gpu cuda` to compare CUDA device 0 with the CPU reference. The test fails if the library or device is unavailable. Please report results on the [issue tracker](https://github.com/GAIA-UNIL/G2S/issues).

#### Optional: pyDev (Python prototyping)

The [pyDev]({{ site.baseurl }}/algorithms/PyDev.html) algorithm, which runs simulation algorithms written in Python, is an optional component. Install Python 3.14 or later with numpy (`python3.14t` recommended), then in the `build` folder run `make pydev` before `make install`.

</div>

<div class="langcontent os macOS">

### Installation of the server manually from source on macOS

#### using Homebrew (now recommended)

1. First clone the code from this GitHub: `git clone https://github.com/GAIA-UNIL/G2S.git`
2. Install the package manager [Homebrew](https://brew.sh/) (if not already done)
3. The following packages are required: ZMQ, JsonnCpp and zlib for G2S. fftw3 for QS and NDS (single precision) and for fftma/spectral (double precision; Homebrew's fftw provides both).
4. To install them with Homebrew: `brew install fftw zmq jsoncpp cppzmq curl` Note: curl is optional.
5. Go to the `build` subfolder.
   Optional, recommended for QS and NDS speed: run `make fftw-simd` first. It builds a SIMD-optimized single-precision FFTW (NEON on ARM, SSE2/AVX/AVX2 on x86-64) that the following `make` links in place of the system FFTW (fftma/spectral still use the system double-precision FFTW). Homebrew's FFTW has no NEON kernels on Apple silicon, so this makes QS about 1.5× faster there.
6. Run: `make -j`, if the Intel C++ compiler is installed the adapted version will be compiled too. The Intel compiler can be downloaded freely in many cases: [here](https://software.intel.com/en-us/qualify-for-free-software). Obviously, Intel compiler is only for Intel CPUs 😁. To manually select between GCC or Intel compiler use `make c++ -j` or `make intel -j`, respectively.
7. Run: `make install`

#### Optional: GPU back ends of the Gaussian algorithms

`tb`, `fftma`/`spectral` and `kriging` accept `-W_GPU` (OpenCL) and `-W_CUDA` (see their pages for what runs on the device and when it pays off). The OpenCL back end needs OpenCL and clFFT at build time; most systems no longer package clFFT, so in the `build` folder run `make clfft` before `make`: it downloads clFFT 2.12.2 (checksum verified), builds it as a static library with cmake, and installs it only under `build/clfft/install` (ignored by git), which `make` then uses and enables OpenCL (`WITH_OPENCL`). It needs cmake and the OpenCL headers and library (on macOS the OpenCL framework is part of the system: `brew install cmake` is enough). Without it, the executables are built without OpenCL and `-W_GPU` runs on the CPU with a message in the log. On an Apple M1 Pro the GPU is roughly at par with the CPU (see the [turning bands]({{ site.baseurl }}/algorithms/TurningBands.html#gpu) page), so this is optional.

From the repository root, run `make -C test/geostat_gpu` to check CPU fallback and compare the available OpenCL device with the CPU reference.

#### Optional: pyDev (Python prototyping)

The [pyDev]({{ site.baseurl }}/algorithms/PyDev.html) algorithm, which runs simulation algorithms written in Python, is an optional component that is not included in the Homebrew package. To add it to a source installation, install Python 3.14 or later with numpy (`python3.14t` recommended), then in the `build` folder run `make pydev` before `make install`.

#### using MacPort (now deprecated)

1. First clone the code from this GitHub: `git clone https://github.com/GAIA-UNIL/G2S.git`
2. Install the package manager [MacPort](https://www.macports.org/install.php) (if not already done)
3. The following packages are required: ZMQ, JsonnCpp and zlib for G2S. fftw3 for QS and NDS (single precision) and for fftma/spectral (double precision; Homebrew's fftw provides both).
4. To install them with macPort: `sudo port install zmq-devel jsoncpp-devel zlib cppzmq-devel fftw-3 fftw-3-single curl` Note: curl is optional.
5. Go to the `build` subfolder.
6. Run: `make -j`, if the Intel C++ compiler is installed the adapted version will be compiled too. The Intel compiler can be downloaded freely in many cases: [here](https://software.intel.com/en-us/qualify-for-free-software). 
To manually select between GCC or Intel compiler use `make c++ -j` or `make intel -j`, respectively.
7. Run: `make install`

</div>

<div class="langcontent os Windows">

### Installation of the server manually from source on Windows 10

1. Check that the latest updates of Windows are installed
2. Install WSL following [these instructions](https://docs.microsoft.com/en-us/windows/wsl/install-win10), and select a Linux distribution (we recommend choosing Ubuntu for beginners).
3. Clone the code from this GitHub repository: https://github.com/GAIA-UNIL/G2S.git (or download and unzip the zip-file on the top right of this page).
4. In Windows, go to the directory `build/c++-build` and run/double-click `install.bat`.

</div>
