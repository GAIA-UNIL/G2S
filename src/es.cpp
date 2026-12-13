/*
 * G2S — native Echo Sampling. Distributed under the GNU GPL v3 or later.
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include "utils.hpp"
#include "DataImage.hpp"
#include "jobManager.hpp"
#include "jobReporting.hpp"
#include "simulation.hpp"
#include "echoSampling.hpp"
#include "echoCuda.hpp"
#ifdef __linux__
#include <dlfcn.h>
#include <memory>
#include <unistd.h>
#endif

namespace {
using Image=g2s::DataImage;
using Args=std::multimap<std::string,std::string>;
using Lags=std::vector<std::vector<int>>;

std::string option(Args& args,const std::string& flag,const std::string& fallback="") {
	auto it=args.find(flag);
	if(it==args.end()) return fallback;
	if(args.count(flag)!=1 || it->second.empty()) throw std::invalid_argument("Expected one value for "+flag);
	auto value=it->second;
	args.erase(it);
	return value;
}

double number(const std::string& value,const std::string& flag,double low,double high) {
	char* tail=nullptr;
	double x=std::strtod(value.c_str(),&tail);
	if(tail==value.c_str() || *tail || !std::isfinite(x) || x<low || x>high)
		throw std::invalid_argument("Invalid value for "+flag);
	return x;
}

unsigned integer(Args& args,const std::string& flag,unsigned fallback,unsigned low=0,
                 unsigned high=std::numeric_limits<unsigned>::max()) {
	double x=number(option(args,flag,std::to_string(fallback)),flag,low,high);
	if(x!=std::floor(x)) throw std::invalid_argument("Expected an integer for "+flag);
	return static_cast<unsigned>(x);
}

Image load(FILE* report,const std::string& flag,const std::string& name) {
	if(name.empty()) throw std::invalid_argument("Missing "+flag);
	auto image=Image::createFromFile(name);
	if(image.isEmpty() || !image.dataSize()) throw std::invalid_argument("Cannot load "+flag);
	g2s::reporting::logInput(report,flag,name,image);
	return image;
}

Lags buildOffsets(const Image& di,const Image* kernel,unsigned radius) {
	const size_t rank=di._dims.size();
	int bounds[3]={0,0,0};
	for(size_t d=0;d<rank;++d) {
		const unsigned r=kernel ? kernel->_dims[d]/2 : radius;
		bounds[d]=int(std::min(r,di._dims[d]-1));
	}
	struct Offset { int x,y,z; int64_t d2; };
	std::vector<Offset> offsets;
	for(int z=-bounds[2];z<=bounds[2];++z)
		for(int y=-bounds[1];y<=bounds[1];++y)
			for(int x=-bounds[0];x<=bounds[0];++x) {
				const int64_t d2=int64_t(x)*x+int64_t(y)*y+int64_t(z)*z;
				if(!d2 || (!kernel && d2>int64_t(radius)*radius)) continue;
				if(kernel) {
					const auto& dims=kernel->_dims;
					size_t i=rank==3 ? dims[2]/2+z : 0;
					i=(i*dims[1]+dims[1]/2+y)*dims[0]+dims[0]/2+x;
					const float w=kernel->_data[i];
					if(!std::isfinite(w) || w<=0.f) continue;
				}
				offsets.push_back({x,y,z,d2});
			}
	std::stable_sort(offsets.begin(),offsets.end(),[](const Offset& a,const Offset& b){ return a.d2<b.d2; });
	Lags result;
	result.reserve(offsets.size());
	for(const auto& h:offsets) {
		result.push_back({h.x,h.y});
		if(rank==3) result.back().push_back(h.z);
	}
	return result;
}

// Build a presence mask only when the optional batch rule can use it.
// The set contains distinct observations, not the entire training image.
g2s::es::Support adaptiveSupport(Image& ti,Image& di,std::vector<unsigned>& mask) {
	const unsigned tiSize=ti.dataSize(),diSize=di.dataSize();
	g2s::es::Support support;
	if(ti._types[0]!=Image::Categorical) {
		const auto bounds=std::minmax_element(ti._data,ti._data+tiSize);
		support.low=*bounds.first;
		support.high=*bounds.second;
	}else{
		std::unordered_set<float> absent;
		for(unsigned i=0;i<diSize;++i)
			if(std::isfinite(di._data[i])) absent.insert(di._data[i]);
		for(unsigned i=0;i<tiSize && !absent.empty();++i) absent.erase(ti._data[i]);
		if(!absent.empty()) {
			mask.assign((size_t(diSize)+31)/32,0);
			for(unsigned i=0;i<diSize;++i)
				if(std::isfinite(di._data[i]) && absent.count(di._data[i])) mask[i/32]|=1u<<(i%32);
			support.absent=mask.data();
		}
	}
	return support;
}

void runCuda(const EchoCudaRequest& job) {
#ifdef __linux__
	// Load only the plugin installed next to this worker, even when the
	// server starts us from a different working directory.
	char path[PATH_MAX];
	const auto n=readlink("/proc/self/exe",path,sizeof(path));
	if(n<0 || size_t(n)>=sizeof(path)) throw std::runtime_error("Cannot locate the ES executable");
	std::string plugin(path,n);
	plugin.resize(plugin.rfind('/')+1);
	plugin+="g2s_es_cuda.so";
	auto closePlugin=[](void* handle) { dlclose(handle); };
	std::unique_ptr<void,decltype(closePlugin)> handle(dlopen(plugin.c_str(),RTLD_NOW|RTLD_LOCAL),closePlugin);
	if(!handle) throw std::runtime_error(std::string("Build ES with make -C build es-cuda. ")+dlerror());
	auto launch=reinterpret_cast<decltype(&g2s_echo_cuda_v4)>(dlsym(handle.get(),"g2s_echo_cuda_v4"));
	if(!launch) throw std::runtime_error("Incompatible g2s_es_cuda.so. Rebuild the worker and plugin with make -C build es-cuda.");
	char error[512]={};
	if(launch(&job,error,sizeof(error))) throw std::runtime_error(error);
#else
	throw std::runtime_error("ES CUDA is only supported on Linux");
#endif
}

void run(Args& args,FILE* report,jobIdType id) {
	// These client controls can be forwarded by the G2S server.
	for(const char* key:{"-p","-silent","-TO","-noTO","-submitOnly","-noReturn"}) args.erase(key);
	const bool optimizePath=args.erase("-wPO")!=0;
	if(args.count("-W_CUDA")>1) throw std::invalid_argument("ES takes one -W_CUDA device");
	const bool useCuda=args.count("-W_CUDA") || args.count("-es-cuda");
	const bool deviceRng=args.count("-es-device-rng")!=0;
	if(deviceRng) {
		if(!useCuda) throw std::invalid_argument("-es-device-rng requires -W_CUDA or -es-cuda");
		if(args.count("-es-device-rng")!=1 || !args.find("-es-device-rng")->second.empty())
			throw std::invalid_argument("-es-device-rng is a flag without arguments");
		args.erase("-es-device-rng");
	}
	const std::string device=args.count("-W_CUDA") ? args.find("-W_CUDA")->second : "";
	args.erase("-W_CUDA");
	const unsigned cudaBlock=useCuda ? integer(args,"-es-cuda",128,1) : 0;
	if(cudaBlock && cudaBlock!=32 && cudaBlock!=128)
		throw std::invalid_argument("-es-cuda takes 32 or 128 threads per cell");
	EchoParameters p;
	p.seed=integer(args,"-s",std::chrono::high_resolution_clock::now().time_since_epoch().count());
	p.neighbors=integer(args,"-n",32,1);
	p.listSize=integer(args,"-M",8,1,65535);
	p.randomCount=integer(args,"-R",8);
	p.adaptiveCount=integer(args,"-R-adaptive",0,0,32);
	if(args.count("-adaptive-batch")) {
		if(!p.adaptiveCount) throw std::invalid_argument("-adaptive-batch requires a positive -R-adaptive");
		p.adaptiveBatch=integer(args,"-adaptive-batch",1,1,p.adaptiveCount);
	}
	if(!p.adaptiveCount && args.count("-adaptive-threshold"))
		throw std::invalid_argument("-adaptive-threshold requires a positive -R-adaptive");
	p.adaptiveThreshold=number(option(args,"-adaptive-threshold","0"),"-adaptive-threshold",
	                           0,std::numeric_limits<double>::max());
	p.k=number(option(args,"-k","1.5"),"-k",1,65535);
	p.alpha=number(option(args,"-alpha","0"),"-alpha",0,80);
	p.earlyCount=integer(args,"-R-early",p.randomCount);
	p.earlyFraction=number(option(args,"-early-frac","0"),"-early-frac",0,1);
	p.valueCount=integer(args,"-R-val",0);
	p.valueTolerance=number(option(args,"-val-tol","0"),"-val-tol",0,std::numeric_limits<float>::max());
	if(args.count("-penalty")) {
		p.penalty.clear();
		auto range=args.equal_range("-penalty");
		for(auto it=range.first;it!=range.second;++it)
			p.penalty.push_back(number(it->second,"-penalty",0,std::numeric_limits<float>::max()));
		if(p.penalty.size()!=1 && p.penalty.size()!=64)
			throw std::invalid_argument("-penalty takes a scalar or 64 informed-fraction weights");
		args.erase("-penalty");
	}
	unsigned available=1;
	#ifdef _OPENMP
	available=omp_get_max_threads();
	#endif
	if(args.count("-j") && args.count("--jobs")) throw std::invalid_argument("Specify only one of -j and --jobs");
	const double jobs=number(option(args,args.count("--jobs") ? "--jobs" : "-j","1"),"-j",0,65535);
	if(jobs==0) throw std::invalid_argument("-j must be positive");
	const double requested=jobs==std::floor(jobs) ? jobs : std::max(1.,std::floor(jobs*available));
	if(requested>65535) throw std::invalid_argument("Too many threads requested");
	const unsigned threads=unsigned(requested);
	const auto out=option(args,"-o");
	const auto indexOut=option(args,"-oi");
	const auto kernelName=option(args,"-ki"), pathName=option(args,"-sp"), tableName=option(args,"-kcoh");
	std::vector<Image> tis,kernels;
	tis.push_back(load(report,"-ti",option(args,"-ti")));
	Image& ti=tis.front();
	auto di=load(report,"-di",option(args,"-di"));
	const auto dims=ti._dims.size();
	if((dims!=2 && dims!=3) || dims!=di._dims.size() || ti._nbVariable!=1 || di._nbVariable!=1)
		throw std::invalid_argument("ES requires one univariate TI and a DI of matching rank (2D or 3D)");
	if(args.count("-dt")) {
		const auto type=integer(args,"-dt",0,0,1) ? Image::Categorical : Image::Continuous;
		ti._types[0]=di._types[0]=type;
	}
	if(ti._types!=di._types) throw std::invalid_argument("TI and DI types differ");
	for(unsigned i=0;i<ti.dataSize();++i)
		if(!std::isfinite(ti._data[i])) throw std::invalid_argument("TI must be fully informed and finite");
	if(!kernelName.empty() && args.count("-rmax")) throw std::invalid_argument("Use either -ki or -rmax");
	const unsigned radius=integer(args,"-rmax",std::max(4u,*std::min_element(ti._dims.begin(),ti._dims.end())/4),
	                              1,std::numeric_limits<int>::max());
	if(!args.empty()) throw std::invalid_argument("Unsupported ES argument "+args.begin()->first);
	if(!kernelName.empty()) {
		kernels.push_back(load(report,"-ki",kernelName));
		auto& kernel=kernels[0];
		if(kernel._dims.size()!=dims || kernel._nbVariable!=1 ||
		   std::any_of(kernel._dims.begin(),kernel._dims.end(),[](unsigned n){return n%2==0;}))
			throw std::invalid_argument("-ki requires odd sizes, one variable and the DI rank");
	}
	Image table;
	if(!tableName.empty()) {
		table=load(report,"-kcoh",tableName);
		if(table._dims.size()==dims+1) table.convertFirstDimInVariable();
		if(table._dims!=ti._dims || ti.dataSize()>16777216)
			throw std::invalid_argument("-kcoh requires a TI-sized table with exactly representable indices");
		for(unsigned i=0;i<table.dataSize();++i) {
			float v=table._data[i];
			if(!std::isfinite(v) || v<-1 || v>=ti.dataSize() || v!=std::floor(v))
				throw std::invalid_argument("Invalid -kcoh source index");
		}
	}
	Image sp;
	if(!pathName.empty()) {
		sp=load(report,"-sp",pathName);
		if(sp._dims!=di._dims || sp._nbVariable!=1) throw std::invalid_argument("-sp must match the DI");
	}
	std::vector<g2s_path_index_t> path;
	std::vector<g2s_path_index_t> posterior(di.dataSize(),std::numeric_limits<g2s_path_index_t>::max());
	unsigned hard=0;
	for(unsigned i=0;i<di.dataSize();++i) {
		if(std::isinf(di._data[i])) throw std::invalid_argument("DI must contain finite values or NaN");
		if(!std::isnan(di._data[i])) {
			posterior[i]=0; // strict precedence, including for the first simulated cell
			++hard;
		}else if(sp.isEmpty() || sp._data[i]!=-std::numeric_limits<float>::infinity()) {
			path.push_back(i);
		}
	}
	if(cudaBlock && (!sp.isEmpty() || !table.isEmpty()
	                 || (!kernels.empty() && kernels.front().dataSize()>INT_MAX)
	                 || p.neighbors>32 || p.listSize!=8 || p.randomCount!=8 || p.earlyCount!=8
	                 || p.valueCount
	                 || ti.dataSize()>INT_MAX || di.dataSize()>UINT_MAX/32))
		throw std::invalid_argument("CUDA ES requires a random path, "
		                            "n<=32, M=R=8, no table or value proposals, "
		                            "and 32-bit cell, kernel and edge indices");
	std::mt19937 generator(p.seed);
	if(sp.isEmpty()) std::shuffle(path.begin(),path.end(),generator);
	else std::stable_sort(path.begin(),path.end(),[&](unsigned a,unsigned b){
		const float x=sp._data[a], y=sp._data[b];
		return std::isnan(y) ? !std::isnan(x) : x<y;
	});
	for(size_t i=0;i<path.size();++i) posterior[path[i]]=i+1;
	auto indexMap=di.emptyCopy(true);
	indexMap.setEncoding(Image::UInteger);
	auto* sources=reinterpret_cast<unsigned*>(indexMap._data);
	std::fill_n(sources,di.dataSize(),std::numeric_limits<unsigned>::max());
	g2s::reporting::logParameter(report,"seed",std::to_string(p.seed));
	g2s::reporting::logParameter(report,"threads",std::to_string(threads));
	g2s::reporting::logParameter(report,"path_optimization",g2s::reporting::boolString(optimizePath));
	g2s::reporting::logParameter(report,"neighbors",std::to_string(p.neighbors));
	g2s::reporting::logParameter(report,"list_size",std::to_string(p.listSize));
	g2s::reporting::logParameter(report,"random_candidates",std::to_string(p.randomCount));
	g2s::reporting::logParameter(report,"simulation_path_size",std::to_string(path.size()));
	g2s::reporting::logParameter(report,"hard_data",std::to_string(hard));
	g2s::es::AdaptiveStats adaptiveStats{};
	if(p.adaptiveCount) {
		g2s::reporting::logParameter(report,"adaptive_candidates",std::to_string(p.adaptiveCount));
		g2s::reporting::logParameter(report,"adaptive_batch",std::to_string(p.adaptiveBatch));
		std::ostringstream threshold;
		threshold.precision(std::numeric_limits<double>::max_digits10);
		threshold<<p.adaptiveThreshold;
		g2s::reporting::logParameter(report,"adaptive_threshold",threshold.str());
	}
	const auto begin=std::chrono::steady_clock::now();
	if(!path.empty()) {
		std::vector<unsigned> absent;
		if(p.adaptiveBatch && hard) p.support=adaptiveSupport(ti,di,absent);
		Image* kernel=kernels.empty() ? nullptr : &kernels[0];
		std::vector<Lags> offsets;
		offsets.push_back(buildOffsets(di,kernel,radius));
		// Avoid reserving more per-worker scratch space than there are lags.
		const unsigned neighbors=std::min<size_t>(p.neighbors,offsets.front().size());
		std::uniform_real_distribution<float> uniform(0.f,1.f);
		std::vector<float> seeds(path.size());
		for(float& seed:seeds) seed=uniform(generator);
		if(cudaBlock) {
			g2s::reporting::logParameter(report,"cuda_block",std::to_string(cudaBlock));
			std::vector<EchoCudaLag> lags;
			lags.reserve(offsets.front().size());
			for(const auto& h:offsets.front()) lags.push_back({h[0],h[1],dims==3 ? h[2] : 0});
			auto grid=[](const Image& image) {
				const auto& d=image._dims;
				return EchoCudaGrid{int(d[0]),int(d[1]),d.size()==3 ? int(d[2]) : 1};
			};
			// Path index width is configurable in G2S. The CUDA graph uses
			// unsigned indices and the guard above bounds every cell rank.
			std::vector<unsigned> ranks(posterior.begin(),posterior.end());
			runCuda({report,device.c_str(),cudaBlock,threads,grid(ti),grid(di),
			         ti._types[0]==Image::Categorical,
			         ti._data,di._data,sources,ranks.data(),lags.data(),unsigned(lags.size()),
			         p.neighbors,p.seed,p.k,seeds.data(),hard,p.adaptiveCount,p.adaptiveThreshold,&adaptiveStats,
			         kernel ? grid(*kernel) : EchoCudaGrid{},kernel ? kernel->_data : nullptr,
			         p.alpha,p.penalty.data(),unsigned(p.penalty.size()),deviceRng,p.adaptiveBatch,p.support});
		}else{
			EchoSamplingModule sampler(ti,di,offsets.front(),p,threads,hard,path.size(),sources,
			                           kernel,table.isEmpty() ? nullptr : &table);
			const bool matched=simulation(report,di,tis,kernels,sampler,offsets,path.data(),path.size(),nullptr,nullptr,
			           seeds.data(),sources,{neighbors},nullptr,nullptr,{},threads,false,false,false,
			           false,optimizePath,posterior.data(),nullptr,nullptr,nullptr,nullptr,p.seed);
			if(!matched) throw std::runtime_error("No valid training image match for an ES pattern");
			if(p.adaptiveCount) adaptiveStats=sampler.adaptiveStats();
		}
	}
	const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
	fprintf(report,"computation time: %.0f ms\n",ms);
	g2s::reporting::recordMetric(report,"duration_ms",std::to_string(ms));
	if(p.adaptiveCount) {
		g2s::reporting::logParameter(report,"adaptive_events",std::to_string(adaptiveStats.events));
		g2s::reporting::logParameter(report,"adaptive_draws",std::to_string(adaptiveStats.draws));
		g2s::reporting::logParameter(report,"adaptive_improved",std::to_string(adaptiveStats.improved));
	}
	g2s::reporting::writeOutput(report,id,1,"simulation",di,out);
	g2s::reporting::writeOutput(report,id,2,"indexmap",indexMap,indexOut);
	g2s::reporting::markFinished(report,ms);
}
} // namespace

int main(int argc,char const* argv[]) {
	auto args=g2s::argumentReader(argc,argv);
	if(args.count("-h") || args.count("--help")) {
		printf("Echo Sampling (es) -ti TI -di DI [-dt 0|1] [-n 32] [-M 8] [-R 8] [-k 1.5] [-s seed] [-j jobs] [-wPO]\n"
		       "  [-sp path] [-rmax radius | -ki kernel] [-alpha 0] [-penalty 0] [-kcoh table]\n"
		       "  [-R-early count] [-early-frac fraction] [-R-val count] [-val-tol tolerance] [-o image] [-oi index]\n"
		       "  [-R-adaptive 0..32] [-adaptive-threshold score]  Add proposals above the score threshold\n"
		       "  [-adaptive-batch count]  Stop batches once the attainable excess meets the threshold\n"
		       "  [-es-device-rng]  Generate CUDA proposals with Philox (changes the seeded result)\n"
		       "  [-W_CUDA device] [-es-cuda 32|128]  CUDA for 2D or 3D with optional weights and penalty\n");
		return 0;
	}
	FILE* report=stderr;
	try {
		jobIdType id=0;
		if(args.count("-r")) {
			report=g2s::reporting::openReportFile(option(args,"-r").c_str(),id);
			if(!report) throw std::runtime_error("Cannot open report");
		}
		id=integer(args,"-id",id);
		g2s::reporting::markStarted(report,"es");
		run(args,report,id);
		return 0;
	}catch(const std::exception& e) {
		fprintf(report ? report : stderr,"ES error: %s\n",e.what());
		if(report) g2s::reporting::recordError(report,e.what());
		return 1;
	}
}
