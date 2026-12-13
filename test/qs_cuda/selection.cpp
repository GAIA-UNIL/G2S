#include "qsCuda.hpp"
#include <cassert>

int main() {
	const std::string uuid = "ab112233-4455-6677-8899-aabbccddeeff";
	std::multimap<std::string, std::string> args = {
		{"-W_CUDA", "GPU-AB112233-4455-6677-8899-AABBCCDDEEFF"},
		{"-W_CUDA", "0.000000"}, {"-W_CUDA", uuid}, {"-W_CUDA", "1"}
	};
	void* library = nullptr;
	void (*factory)() = nullptr;
	std::vector<int> devices;
	assert(g2s::loadQsCuda(args, stderr, library, factory, devices));
	assert((devices == std::vector<int>{1, 0, 1, 1}));
	auto getUuid = reinterpret_cast<g2s::CudaGetUuid>(dlsym(library, "g2s_cudaGetDeviceUUID"));
	assert(g2s::resolveCudaDevice("00112233-4455-6677-8899-aabbccddeeff", 2, getUuid) == 0);
	assert(g2s::resolveCudaDevice(uuid, 1, getUuid) == -1);
	assert(g2s::resolveCudaDevice(uuid, 2, nullptr) == -1);
	assert(g2s::resolveCudaDevice("1", 2, nullptr) == 1);
	assert(g2s::resolveCudaDevice("", 2, nullptr) == 0);
	assert(g2s::resolveCudaDevice("", 0, nullptr) == -1);
	for(auto invalid : {"GPU-invalid", "1abc", "1.5", "2", "999999999999999999999"}) {
		assert(g2s::resolveCudaDevice(invalid, 2, getUuid) == -1);
	}
	dlclose(library);
}
