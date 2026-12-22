// Optional backend for native G2S Echo Sampling. GNU GPL v3 or later.
#pragma once
#include <cstdio>
#include "echoAdaptive.hpp"

struct EchoCudaGrid { int width, height, depth; };
struct EchoCudaLag { int x,y,z; };

// Version the plugin entry point. Keep C++ containers, exceptions and CUDA
// types on their respective sides of the boundary.
struct EchoCudaRequest {
	FILE* report;
	const char* device;
	unsigned blockSize,threads;
	EchoCudaGrid training,destination;
	bool categorical;
	const float* ti;
	float* di;
	unsigned* sources;
	const unsigned* order;
	const EchoCudaLag* offsets;
	unsigned length,neighbors,seed;
	float k;
	const float* seeds;
	unsigned hardCount,adaptiveCount;
	double adaptiveThreshold;
	g2s::es::AdaptiveStats* adaptiveStats;
	EchoCudaGrid kernelShape;
	const float* kernel;
	float alpha;
	const float* penalties;
	unsigned penaltyCount;
	bool deviceRng;
	unsigned adaptiveBatch;
	g2s::es::Support support;
};
extern "C" int g2s_echo_cuda_v4(const EchoCudaRequest* request,char* error,size_t capacity);
