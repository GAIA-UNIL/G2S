#pragma once

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <map>
#include <string>
#include <vector>

namespace g2s {

using CudaGetUuid = int (*)(int, unsigned char*);

inline int resolveCudaDevice(std::string selector, int count, CudaGetUuid getUuid) {
	// A bare -W_CUDA historically selects device zero.
	if(selector.empty()) return count > 0 ? 0 : -1;

	// MATLAB and other clients serialize integer ordinals as e.g. "1.000000".
	const auto end = selector.find_first_not_of("0123456789");
	if(end == std::string::npos || (end > 0 && selector[end] == '.' &&
			end + 1 < selector.size() && selector.find_first_not_of('0', end + 1) == std::string::npos)) {
		const long ordinal = std::strtol(selector.c_str(), nullptr, 10);
		return ordinal < count ? static_cast<int>(ordinal) : -1;
	}

	for(char& c : selector) {
		if(c >= 'A' && c <= 'Z') c += 'a' - 'A';
	}
	if(selector.compare(0, 4, "gpu-") == 0) selector.erase(0, 4);
	if(!getUuid || selector.size() != 36) return -1;

	const char hex[] = "0123456789abcdef";
	for(int ordinal = 0; ordinal < count; ++ordinal) {
		unsigned char bytes[16];
		if(!getUuid(ordinal, bytes)) continue;
		std::string uuid;
		for(int i = 0; i < 16; ++i) {
			if(i == 4 || i == 6 || i == 8 || i == 10) uuid += '-';
			uuid += hex[bytes[i] >> 4];
			uuid += hex[bytes[i] & 15];
		}
		if(uuid == selector) return ordinal;
	}
	return -1;
}

template<class Factory>
inline bool loadQsCuda(const std::multimap<std::string, std::string>& args, FILE* report,
		void*& library, Factory& factory, std::vector<int>& devices) {
	library = dlopen("./g2s_cuda.so", RTLD_LAZY);
	if(!library) {
		fprintf(report, "-W_CUDA: %s\n", dlerror());
		return false;
	}
	auto getCount = reinterpret_cast<void (*)(int*)>(dlsym(library, "g2s_cudaGetDeviceCount"));
	factory = reinterpret_cast<Factory>(dlsym(library, "c_NvidiaGPUAcceleratorDevice"));
	// Older plugins minimize magnitude and cannot rank the raw signed QS maps.
	auto scoreVersion = reinterpret_cast<int (*)()>(dlsym(library, "g2s_cudaQsScoreVersion"));
	if(!getCount || !factory || !scoreVersion || scoreVersion() != 2) {
		fprintf(report, "-W_CUDA: incompatible g2s_cuda.so. Rebuild QS and its CUDA plugin together.\n");
		return false;
	}
	auto getUuid = reinterpret_cast<CudaGetUuid>(dlsym(library, "g2s_cudaGetDeviceUUID"));
	int count = 0;
	getCount(&count);
	auto range = args.equal_range("-W_CUDA");
	for(auto it = range.first; it != range.second; ++it) {
		int ordinal = resolveCudaDevice(it->second, count, getUuid);
		if(ordinal < 0) {
			fprintf(report, "-W_CUDA: invalid or unavailable device '%s' (%d visible devices).%s\n",
				it->second.c_str(), count, getUuid ? "" : " Rebuild g2s_cuda.so for UUID support.");
			return false;
		}
		devices.push_back(ordinal);
	}
	return true;
}

} // namespace g2s
