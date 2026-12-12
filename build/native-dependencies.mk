# The C++ and Intel builds share the GPU sources and feature switches.
# Recompile affected objects when a back end appears or disappears, e.g.
# after "make clfft" in a tree that already contains CPU-only objects.
.PHONY: check-gpu-config
.gpu-config: check-gpu-config
	@printf '%s\n' '$(OPENCL_INC)' '$(OPENCL_LIB)' '$(WITH_CUDA) $(if $(WITH_CUDA),$(NVCC) $(NVFLAGS))' > $@.$$$$ && \
		if cmp -s $@.$$$$ $@; then rm -f $@.$$$$; else mv -f $@.$$$$ $@; fi

OpenCLGPUDevice.o geostatOpenCL.o qs.o auto_qs.o nds.o ds-l.o dsk.o test.o: .gpu-config
NvidiaGPUAcceleratorDevice.o geostatCuda.o: .gpu-config

# Scan with the same defines as the compiler, including the OpenCL kernels.
# The extension modules and pyDev use separate build flags.
NATIVE_SOURCES := $(filter-out %/pyDev.cpp %/g2sRExtension.cpp %/g2smodule.cpp %/g2s.cpp,$(wildcard $(SRCS)/*.cpp))
depend: .depend

.depend: $(NATIVE_SOURCES) .gpu-config Makefile ../native-dependencies.mk
	$(CXX) $(CFLAGS) $(CXXFLAGS) $(CXX_FLAGS) $(INC) $(LIBINC) $(OPENCL_INC) -MM -MP $(NATIVE_SOURCES) > $@.tmp && mv -f $@.tmp $@

include .depend

# CUDA sources are outside the C++ dependency scan.
GPU_INCLUDE := $(SRCS)/../include/geostat/gpu
geostatCuda.o: $(GPU_INCLUDE)/backend.hpp $(GPU_INCLUDE)/kernelPrelude.hpp $(GPU_INCLUDE)/geostatKernels.inc

# The Gaussian executables load the same plugin as QS but do not export
# the QS base class or shared memory manager. Link them into the plugin.
CUDA_OBJECTS := NvidiaGPUAcceleratorDevice.o geostatCuda.o AcceleratorDevice.o sharedMemoryManager.o
CUDA_HOST_FLAGS := $(if $(filter -fopenmp,$(LDFLAGS)),--compiler-options -fopenmp)
