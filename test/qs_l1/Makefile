REPO_ROOT := $(abspath ../..)
CXX ?= c++
OUT := $(CURDIR)/out/qs_l1_test
SRCS := $(REPO_ROOT)/src/DataImage.cpp $(REPO_ROOT)/src/sharedMemoryManager.cpp $(REPO_ROOT)/src/CPUThreadDevice.cpp $(REPO_ROOT)/src/AcceleratorDevice.cpp

BREW_PREFIX := $(shell brew --prefix 2>/dev/null)
ifneq ($(BREW_PREFIX),)
	OMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null)
	EXTRA_INC := -I$(BREW_PREFIX)/include -I$(OMP_PREFIX)/include
	EXTRA_LIB := -L$(BREW_PREFIX)/lib -L$(OMP_PREFIX)/lib
endif
ifeq ($(shell uname -s),Darwin)
	OMP_FLAGS ?= -Xpreprocessor -fopenmp
	OMP_LIBS ?= -lomp
else
	OMP_FLAGS ?= -fopenmp
	OMP_LIBS ?=
endif

.PHONY: all test replay clean

all: test

test: $(OUT)
	$(OUT)

replay: $(CURDIR)/out/replay

$(CURDIR)/out/replay: replay.cpp
$(OUT): qs_l1_test.cpp
$(OUT) $(CURDIR)/out/replay: $(SRCS) $(wildcard $(REPO_ROOT)/include/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -Wno-deprecated -Wno-vla-extension $(OMP_FLAGS) -DG2S_PATH_INDEX_TYPE=unsigned -I$(REPO_ROOT)/include $(EXTRA_INC) $(filter %.cpp,$^) -o $@ $(EXTRA_LIB) -lfftw3f_threads -lfftw3f -lz -lpthread $(OMP_LIBS)

clean:
	rm -rf $(CURDIR)/out
