# QuickSampling regression tests

From the repository root, run `make -C test/qs_cuda` with C++17 and single-precision FFTW installed. The default target exercises the CPU implementation, the signed CUDA comparator and list merge, UUID selection and rejection of an incompatible mock plugin. The C++ CI workflow runs this target even on hosts without a GPU.

For NVIDIA tests, choose an available GPU by full UUID and use a private native server whose working directory contains the freshly built plugin. The following example targets Blackwell. Adjust the architecture for other devices.

```sh
export GPU_UUID=GPU-ab112233-4455-6677-8899-aabbccddeeff  # replace with your UUID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
make -C build NVFLAGS="-std=c++17 -arch=sm_120 -O3" qs auto_qs g2s_cuda.so
make -C test/qs_cuda cuda GPU_UUID="$GPU_UUID"
```

The CUDA target loads the real plugin by UUID and fails if it cannot load it. `scores.cpp` uses a direct spatial sum on a 17 × 7 TI with two distinct categorical alphabets and one continuous variable. It checks inverse indexing, score and support maps, top seven source positions, shrinking events, periodic boundaries, masks, ties and exhaustion. Weighted cases include different missing cells per variable, missing categorical observations and a continuous target. An unequal-size two-TI case checks the top 32, including CPU/CUDA combinations. The numerical tolerance applies to the oracle comparison only. Selection compares actual scores exactly.

With a CUDA-enabled G2S server already running, the Python client and NumPy installed, run the end-to-end checks below. Set the port to match the private server. The server process must see the selected GPU. Verify the worker on the device when testing older builds that could silently fall back to CPU.

```sh
python3 test/qs_cuda/gaps.py --uuid "$GPU_UUID" --port 8128
```

These synthetic fixtures use nonconsecutive categorical labels and require exact restoration of the destination, including conditioning data. Each returned source centre and its informed face neighbours must match the withheld pattern. The larger [TW validation](../../benchmark/qs_cuda/README.md) uses the original Strebelle, fold and Stone training data.
