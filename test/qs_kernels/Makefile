REPO_ROOT := $(abspath ../..)
CXX ?= c++
SIMD_FLAGS ?=
OUT := $(CURDIR)/out/qs_kernels_test

.PHONY: all test clean

all: test

test: $(OUT) check_neighbors
	$(OUT)
	./check_neighbors

check_neighbors: check_neighbors.cpp ../../include/compactNeighbors.hpp ../../include/simulationPath.hpp ../../include/radiusPath.hpp ../../include/DataImage.hpp ../../include/qsTransformUtils.hpp
	$(CXX) -std=c++17 -O2 -UNDEBUG -I$(REPO_ROOT)/include $< -o $@

$(OUT): qs_kernels_test.cpp $(REPO_ROOT)/include/complexMulti.hpp $(REPO_ROOT)/include/fKb.hpp
	@mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 $(SIMD_FLAGS) -I$(REPO_ROOT)/include $< -o $@

clean:
	$(RM) check_neighbors
	rm -rf $(CURDIR)/out
