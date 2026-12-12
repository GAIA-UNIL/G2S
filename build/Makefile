BUILD_DIR=../.

export GIT_URL=$(shell sh -c 'git config --get remote.origin.url || echo "https://github.com/GAIA-UNIL/G2S.git"')

export SRCS=$(BUILD_DIR)/../src
G2S_PATH_INDEX_TYPE ?= unsigned
G2S_QS_DISTRIBUTED ?= 0
export CFLAGS=-fPIC -O3 -std=c++11 -Wno-deprecated -Wno-unused -Wno-deprecated-declarations -DG2S_PATH_INDEX_TYPE=$(G2S_PATH_INDEX_TYPE) -DVERSION=\"$(shell cat ../version)\"
export CXXFLAGS= -Wno-vla-extension -DG2S_PATH_INDEX_TYPE=$(G2S_PATH_INDEX_TYPE) #-flto
export QS_DISTRIBUTED_LIBS=
export INC=-I$(BUILD_DIR)/../include
ifndef HOMEBREW_PRODUCT
	export LIBINC=-I/usr/include -I/usr/include/jsoncpp -I/opt/local/include
endif
export LDFLAGS=-lz -lpthread
export LDFLAGS_NO_SERVER_ONLY= -lfftw3f_threads -lfftw3f -ldl
export LDFLAGS_SERVER_ONLY= -lzmq -ljsoncpp -ldl
export LIB_PATH= -L/usr/lib -L/usr/lib/x86_64-linux-gnu/ -L/opt/local/lib -L/usr/local/lib/
export ARFLAGS= rcs
export ExtraDevice=AcceleratorDevice.o

ifeq ($(G2S_QS_DISTRIBUTED),1)
	export CFLAGS += -DG2S_QS_DISTRIBUTED
	export CXXFLAGS += -DG2S_QS_DISTRIBUTED
	export QS_DISTRIBUTED_LIBS += -lzmq -ljsoncpp
endif

export brewIsAvailable := $(shell brew -v > /dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(brewIsAvailable),1)
	export LIBINC+=-I$(shell  brew --prefix)/include
	export LIB_PATH+=-L$(shell  brew --prefix)/lib
endif

export NVCC=nvcc
export NVFLAGS += -std=c++17 --allow-unsupported-compiler
export NVLIB += --allow-unsupported-compiler

ifndef INSTALL_DIR
	export INSTALL_DIR=$(shell echo ${PATH} | tr ":" "\n" | grep -e /opt/local/bin -e /usr/local/bin | head -n 1 |  xargs dirname)
endif

export UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
	OS =linux
	OPENCL_LIB+= -lclFFT -lOpenCL
	ifeq ($(INSTALL_DIR),)
		export INSTALL_DIR=/usr/local
	endif
endif
ifeq ($(UNAME_S),Darwin)
	OS =mac
	OPENCL_LIB+= -lclFFT -framework OpenCL
	ifeq ($(INSTALL_DIR),)
		export INSTALL_DIR=/opt/local
		
	endif
endif

export OS

MAKEFILE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# clFFT built by `make clfft` (static library): searched first, so that the
# OpenCL back ends are enabled on systems that have OpenCL but no packaged clFFT
# (macOS, recent Linux distributions).
CLFFT_PREFIX := $(MAKEFILE_DIR)clfft/install
ifneq ($(wildcard $(CLFFT_PREFIX)/lib/libclFFT.a),)
	OPENCL_LIB := -L$(CLFFT_PREFIX)/lib $(OPENCL_LIB)
	export INC := -I$(CLFFT_PREFIX)/include $(INC)
endif

dosentSupportOpenCL:= $(shell echo 'int main(){}' | c++ -xc - -o /dev/null ${OPENCL_LIB} 2>/dev/null && echo 1 || echo 0 )
ifeq ($(dosentSupportOpenCL),1)
	export OPENCL_INC+=-DWITH_OPENCL=1
	export OPENCL_LIB
else
	export OPENCL_LIB=
endif

# SIMD FFTW built by `make fftw-simd` (static libraries only, so searching it first makes
# -lfftw3f/-lfftw3f_threads resolve to it rather than to the system copy)
FFTW_SIMD_PREFIX := $(MAKEFILE_DIR)fftw-simd/install
ifneq ($(wildcard $(FFTW_SIMD_PREFIX)/lib/libfftw3f.a),)
	export INC := -I$(FFTW_SIMD_PREFIX)/include $(INC)
	export LIB_PATH := -L$(FFTW_SIMD_PREFIX)/lib $(LIB_PATH)
endif
ZMQ_HPP_PATH := $(abspath $(MAKEFILE_DIR)/../include/zmq.hpp)
ZMQ_HPP_URL := https://raw.githubusercontent.com/zeromq/cppzmq/master/zmq.hpp
ZMQ_HPP_AVAILABLE := $(shell [ -f "$(ZMQ_HPP_PATH)" ] && echo 1 || echo 0)
ifeq ($(ZMQ_HPP_AVAILABLE),0)
ZMQ_HPP_DOWNLOADED := $(shell \
	mkdir -p "$(dir $(ZMQ_HPP_PATH))" >/dev/null 2>&1; \
	if command -v curl >/dev/null 2>&1; then \
		curl -fsSL "$(ZMQ_HPP_URL)" -o "$(ZMQ_HPP_PATH).tmp" && mv "$(ZMQ_HPP_PATH).tmp" "$(ZMQ_HPP_PATH)" && echo 1 || echo 0; \
	elif command -v wget >/dev/null 2>&1; then \
		wget -q "$(ZMQ_HPP_URL)" -O "$(ZMQ_HPP_PATH).tmp" && mv "$(ZMQ_HPP_PATH).tmp" "$(ZMQ_HPP_PATH)" && echo 1 || echo 0; \
	elif command -v python3 >/dev/null 2>&1; then \
		python3 -c 'import sys,urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$(ZMQ_HPP_URL)" "$(ZMQ_HPP_PATH).tmp" && mv "$(ZMQ_HPP_PATH).tmp" "$(ZMQ_HPP_PATH)" && echo 1 || echo 0; \
	elif command -v python >/dev/null 2>&1; then \
		python -c 'import sys,urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$(ZMQ_HPP_URL)" "$(ZMQ_HPP_PATH).tmp" && mv "$(ZMQ_HPP_PATH).tmp" "$(ZMQ_HPP_PATH)" && echo 1 || echo 0; \
	else \
		echo 0; \
	fi)
ifeq ($(ZMQ_HPP_DOWNLOADED),1)
$(info Downloaded missing zmq.hpp to $(ZMQ_HPP_PATH))
else
$(error zmq.hpp is missing and automatic download failed. Install curl/wget/python or place include/zmq.hpp manually)
endif
endif

dosentSupportOMP:= $(shell echo "int main(){}" | c++ -xc - -o /dev/null -fopenmp 2>/dev/null && echo 1 || echo 0)
ifeq ($(dosentSupportOMP),1)
	export CFLAGS += -fopenmp
	export LDFLAGS += -fopenmp
endif

NVCC_PATH := $(shell command -v "$(NVCC)" 2>/dev/null)
ifneq ($(NVCC_PATH),)
	# Include machine code for each major GPU generation. With nvcc's default
	# target, newer GPUs can require PTX JIT support newer than the driver.
	ifeq ($(filter -arch% --gpu-architecture% -gencode% --generate-code% -code% --gpu-code%,$(NVFLAGS)),)
		G2S_CUDA_ARCH ?= $(shell "$(NVCC)" --help 2>/dev/null | grep -q 'all-major' && echo all-major)
		export NVFLAGS := $(NVFLAGS) $(if $(G2S_CUDA_ARCH),-arch=$(G2S_CUDA_ARCH))
	endif
	export CFLAGS+= -DWITH_CUDA
	export WITH_CUDA+=g2s_cuda.so
	export LDFLAGS_NO_SERVER_ONLY+=-Wl,--export-dynamic -Wl,-rpath,/usr/local/cuda/targets/x86_64-linux/lib/
	export NVLIB +=-L$(dir $(NVCC_PATH))../targets/x86_64-linux/lib/ -lcudart -lcufft -lcublas -Xlinker -rpath,/usr/local/cuda/targets/x86_64-linux/lib/
	export LIBINC+=-I$(dir $(NVCC_PATH))../targets/x86_64-linux/include/
endif


ifneq ("$(wildcard /usr/include/hbwmalloc.h)","")
	export CFLAGS+= -DHBW_MALLOC
	export LDFLAGS_SERVER_ONLY+= -lmemkind
endif

USE_CURL ?= yes
ifeq ($(USE_CURL),yes)
	ifneq (,$(wildcard /usr/include/*/curl/curl.h /usr/include/curl/curl.h /opt/local/include/curl/curl.h))
		export CFLAGS+= -DWITH_VERSION_CONTROL -DCURRENT_VERSION=\"$(shell cat ../version)\" -DGIT_URL=\"$(GIT_URL)\"
		export LDFLAGS_SERVER_ONLY+= -lcurl
	endif
endif

DEFAULT_JOB=c++
ifneq ($(shell icpc 2>/dev/null; echo $$? ),127)
	DEFAULT_JOB+=intel
endif
ifneq ($(shell icpx 2>/dev/null; echo $$? ),127)
	DEFAULT_JOB+=intel
endif

DEFAULT_JOB := $(sort $(DEFAULT_JOB))

.DEFAULT_GOAL=default

.PHONY: pydev c++ fftw-simd clfft intel wasm wasm-single wasm-threaded update-extension c++-extension intel-extension extension python python-extension-module r r-build r-clean r-prep r-source r-binary r-test

.DEFAULT:
	$(foreach JOB,$(DEFAULT_JOB),$(MAKE) -C $(JOB)-build $(MAKECMDGOALS);)

c++:
	$(MAKE) -C c++-build

fftw-simd:
	sh fftw-simd/build_fftw_simd.sh

clfft:
	sh clfft/build_clfft.sh

intel:
	$(MAKE) -C intel-build

wasm:
	$(MAKE) -C wasm-build

wasm-single:
	$(MAKE) -C wasm-build single

wasm-threaded:
	$(MAKE) -C wasm-build threaded

pydev:
	$(MAKE) -C c++-build pyDev algoNames

c++-server:
	$(MAKE) g2s_server -C c++-build

update-extension:
	git submodule init
	git submodule update
	git submodule foreach git pull origin master

c++-extension:
	$(MAKE) -C c++-build extension

intel-extension:
	$(MAKE) -C intel-build extension

extension: c++-extension intel-extension


R-%:
	@echo "📦 [R build] $* ..."
	@$(MAKE) -C rpkg-build $*

R: r-build

R-test:
	@$(MAKE) -C R-build build
	Rscript -e "install.packages('R-build/G2S_0.1.0.tar.gz', repos=NULL, type='source'); library(G2S); source('R-build/test.R')"

python-%:
	@echo "🐍 [Python build] $* ..."
	@$(MAKE) -C python-build $*

python: python-wheel

# python: ../version ../src/DataImage.cpp ../src_interfaces/python3_interface.cpp
# 	g++ -E -H $(CFLAGS) $(INC) ../src/DataImage.cpp -o python-build/DataImage.pp.cpp 2> python-build/DataImage_headers.txt
# 	g++ -E -H $(CFLAGS) $(INC) ../src_interfaces/python3_interface.cpp -o python-build/python3_interface.pp.cpp 2> python-build/python3_interface_headers.txt
# 	echo "__version__ = \"$$(cat ../version)\"" > python-build/g2s/_version.py;
# 	cd python-build && (python3 -m build)

# clean-python:
# 	rm -rf python-build/src python-build/include python-build/src_interfaces python-build/include_interfaces
# 	rm -rf python-build/build python-build/dist python-build/*.egg-info

python-extension-module: python
	ln -sf  ../python-build/pyEcho.py c++-build/pyEcho.py
	ln -sf  $(shell which python3) c++-build/python3
	ln -sf  ../python-build/pyEcho.py intel-build/pyEcho.py
	ln -sf  $(shell which python3) intel-build/python3
	echo "pyEcho	./pyEcho.py	-ti" >> algosName.config
