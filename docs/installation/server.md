---
title: Installation of the server
author:
  - Mathieu Gravey
date: 2023-03-13
toc-depth: 3
---


## Installation of the server {#installServer}

**For current algorithms, build from source.** The command `brew install open-geocomputing/brew/g2s` selects the [public tap](https://github.com/open-geocomputing/homebrew-brew/blob/master/Formula/g2s.rb). Its 0.98.019 server predates the 1.x interfaces, native Direct Sampling, Anchor Sampling, SNESIM and Echo Sampling. It has no `--HEAD` option. Installing the [Python client](interfaces.html) separately does not upgrade the server.

<!--Tab Buttons-->
<div class="tab">
  <button class="tablinks linux" onclick="openTab(event, 'linux','os')">
    <img src="{{ site.baseurl }}/assets/images/linux.png" alt="Linux">
  </button>
  <button class="tablinks macOS" onclick="openTab(event, 'macOS','os')">
    <img src="{{ site.baseurl }}/assets/images/apple.png" alt="macOS">
  </button>
  <button class="tablinks Windows" onclick="openTab(event, 'Windows','os')">
    <img src="{{ site.baseurl }}/assets/images/Windows.png" alt="Windows">
  </button>
  <a href="cluster.html">
    <button class="tablinks">
      <img src="{{ site.baseurl }}/assets/images/cloudGear.svg" alt="cluster">
    </button>
  </a>
</div>

<div class="langcontent os linux Windows">

### Build on Ubuntu or Windows with WSL

On Windows, install [WSL with Ubuntu](https://learn.microsoft.com/windows/wsl/install) and run these commands in the WSL terminal.

```sh
sudo apt update
sudo apt install git build-essential libzmq3-dev libjsoncpp-dev zlib1g-dev libfftw3-dev curl
git clone https://github.com/GAIA-UNIL/G2S.git
cd G2S
make -C build -j4 c++ USE_CURL=no
./build/c++-build/g2s_server -kod
```

The build uses `curl` to fetch the C++ header for ZeroMQ if needed. You can run `make -C build fftw-simd` before compiling for SIMD-optimized FFTW. If you have the Intel C++ compiler and MKL, use `make -C build -j4 intel` and run `./build/intel-build/g2s_server -kod`.

To install the launcher and workers under your home directory, run `make -C build install INSTALL_DIR="$HOME/.local" USE_CURL=no` and add `$HOME/.local/bin` to your `PATH`. For [pyDev]({{ site.baseurl }}/algorithms/PyDev.html), install Python 3.14 or later with NumPy and run `make -C build pydev` before installing.

</div>

<div class="langcontent os macOS">

### Build on macOS with Homebrew dependencies

Install the Xcode Command Line Tools (`xcode-select --install`) and [Homebrew](https://brew.sh/) if needed. macOS provides zlib. The following commands build the **1.1.0 development snapshot with Echo Sampling** in a new directory without replacing an existing G2S installation.

```sh
brew install zeromq cppzmq jsoncpp fftw libomp
git clone https://github.com/GAIA-UNIL/G2S.git
cd G2S
git checkout --detach f679a8ec079f73fac267aae911f150b4b48f1b09
cp "$(brew --prefix cppzmq)/include/zmq.hpp" include/zmq.hpp
make -C build -j4 c++ USE_CURL=no
./build/c++-build/g2s_server -kod
```

For the source used to publish the **1.0.1 Python client**, substitute `06f8c83e49bf23034e666d93025a7f4b984afe3b` in the checkout step. That build does not include Echo Sampling. To follow the current development branch, omit the checkout step. Copying the header prevents older builds from downloading another copy of cppzmq during compilation.

The server runs in the foreground on port 8128. Use one server at a time because instances share [temporary job data]({{ site.baseurl }}/runTheServer.html). To check the running server from Python, use `from g2s import g2s; print(g2s('-serverVersion'))`.

For an optional SIMD-optimized FFTW build, run `make -C build fftw-simd` before compiling the development snapshot. To install the launcher under your home directory after compiling, run `make -C build install INSTALL_DIR="$HOME/.local" USE_CURL=no` and add `$HOME/.local/bin` to your `PATH`.

#### Optional: pyDev (Python prototyping)

To include [pyDev]({{ site.baseurl }}/algorithms/PyDev.html) in a source installation, install Python 3.14 or later with NumPy (`python3.14t` recommended), then run `make -C build pydev` before installing. The Homebrew package excludes pyDev.

#### using MacPort (now deprecated)

1. First clone the code from this GitHub: `git clone https://github.com/GAIA-UNIL/G2S.git`
2. Install the package manager [MacPort](https://www.macports.org/install.php) (if not already done)
3. The following packages are required: ZMQ, JsonnCpp and zlib for G2S. fftw3 for QS and NDS.
4. To install them with macPort: `sudo port install zmq-devel jsoncpp-devel zlib cppzmq-devel fftw-3 fftw-3-single curl` Note: curl is optional.
5. Go to the `build` subfolder.
6. Run: `make -j`, if the Intel C++ compiler is installed the adapted version will be compiled too. The Intel compiler can be downloaded freely in many cases: [here](https://software.intel.com/en-us/qualify-for-free-software). 
To manually select between GCC or Intel compiler use `make c++ -j` or `make intel -j`, respectively.
7. Run: `make install`

</div>
