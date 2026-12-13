#include "qsCuda.hpp"
#include "qsCudaSelection.hpp"
#include <cassert>

// Run the actual CUDA thread and block merge logic in GPU-free CI as well.
static void checkSignedOrder() {
	using namespace g2s::cuda_selection;
	const float map[] = {NAN, -INFINITY, -100, 0, 3, 5, 5, INFINITY, -1};
	for (unsigned seed = 0; seed < 100; ++seed) {
		Best<4> a, b;
		a.clear();
		b.clear();
		for (unsigned i = 0; i < sizeof(map)/sizeof(*map); ++i)
			(i%2 ? a : b).insert({map[i],i},seed);
		auto left = MergeBest<4>{seed}(a,b);
		auto right = MergeBest<4>{seed}(b,a);
		const float expected[] = {5,5,3,0};
		for (unsigned i = 0; i < 4; ++i) {
			assert(left.entries[i].score == expected[i]);
			assert(left.entries[i].index == right.entries[i].index);
		}
		assert(left.entries[0].index != left.entries[1].index);
	}
}

int main(int argc, char**) {
	checkSignedOrder();
	const std::string uuid = "ab112233-4455-6677-8899-aabbccddeeff";
	std::multimap<std::string, std::string> args = {
		{"-W_CUDA", "GPU-AB112233-4455-6677-8899-AABBCCDDEEFF"},
		{"-W_CUDA", "0.000000"}, {"-W_CUDA", uuid}, {"-W_CUDA", "1"}
	};
	void* library = nullptr;
	void (*factory)() = nullptr;
	std::vector<int> devices;
	if (argc > 1) {
		assert(!g2s::loadQsCuda({{"-W_CUDA","0"}}, stderr, library, factory, devices));
		assert(library && devices.empty());
		dlclose(library);
		return 0;
	}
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
