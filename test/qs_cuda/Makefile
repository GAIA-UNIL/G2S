.PHONY: test
test: out/g2s_cuda.so out/legacy/g2s_cuda.so out/selection
	cd out && ./selection
	cd out/legacy && ../selection legacy

out/g2s_cuda.so: mock.cpp
	mkdir -p out
	$(CXX) -std=c++17 -shared -fPIC $< -o $@

out/legacy/g2s_cuda.so: mock.cpp
	mkdir -p out/legacy
	$(CXX) -std=c++17 -DLEGACY_PLUGIN -shared -fPIC $< -o $@

out/selection: selection.cpp ../../include/qsCuda.hpp ../../include/qsCudaSelection.hpp
	mkdir -p out
	$(CXX) -std=c++17 -I../../include $< -ldl -o $@

# Run the direct spatial oracle without CUDA on CI. The cuda target must find the real plugin.
test: scores
.PHONY: scores cuda
scores: out/scores
	./out/scores

ifeq ($(shell uname),Darwin)
CPPFLAGS += -I$(shell brew --prefix fftw)/include -Wno-vla-extension
LDFLAGS += -L$(shell brew --prefix fftw)/lib
else
LDFLAGS += -Wl,--export-dynamic -fopenmp
endif

sources := scores.cpp ../../src/CPUThreadDevice.cpp ../../src/sharedMemoryManager.cpp ../../src/AcceleratorDevice.cpp
out/scores: $(sources) $(wildcard ../../include/*.hpp)
	mkdir -p out
	$(CXX) -std=c++17 -O2 -I../../include $(CPPFLAGS) $(sources) $(LDFLAGS) -lfftw3f_threads -lfftw3f -ldl -o $@

cuda: out/scores
	test -n "$(GPU_UUID)"
	cd ../../build/c++-build && ../../test/qs_cuda/out/scores "$(GPU_UUID)"
