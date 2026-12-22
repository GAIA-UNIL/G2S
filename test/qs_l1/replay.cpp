// Feed a complete 2D TI and arbitrary uniform-weight neighbourhoods through
// the production CPU search. Input: nx ny radius, nx*ny values (x fastest),
// then n followed by n triples (dx dy value) for each query. Output: the
// zero-based flat indices of the two best matches per query.
#include <iostream>
#include <random>
#include "utils.hpp"
#include "DataImage.hpp"
#include "sharedMemoryManager.hpp"
#include "CPUThreadDevice.hpp"
#include "quantileSamplingModule.hpp"

int main(int argc, char** argv){
	if(argc!=3){
		std::cerr<<"usage: replay K off|adaptive|M\n";
		return 1;
	}
	const unsigned harmonics=std::stoul(argv[1]);
	const std::string mode=argv[2];
	unsigned dims[2], radius;
	if(!(std::cin>>dims[0]>>dims[1]>>radius) || !dims[0] || !dims[1] || !harmonics) return 1;
	std::vector<g2s::DataImage> images;
	images.emplace_back(2,dims,1);
	auto& ti=images.front();
	for(unsigned i=0;i<ti.dataSize();++i) if(!(std::cin>>ti._data[i])) return 1;
	const auto bounds=std::minmax_element(ti._data,ti._data+ti.dataSize());
	if(*bounds.first>=*bounds.second) return 1;
	unsigned shape[2]={2*radius+1,2*radius+1};
	g2s::DataImage kernel(2,shape,1);
	std::fill_n(kernel._data,kernel.dataSize(),1.f);
	std::vector<g2s::L1Expansion> expansions={g2s::makeL1Expansion(harmonics,g2s::L1_MINIMAX,*bounds.first,*bounds.second)};
	std::vector<std::vector<conversionType>> channels;
	std::vector<g2s::OperationMatrix> matrices;
	std::vector<std::vector<std::vector<conversionType>>> constants;
	std::vector<std::vector<std::vector<float>>> coefs;
	ti.generateCoefMatrix4Xcorr(matrices,channels,constants,coefs,false,{},expansions);
	SharedMemoryManager smm(ti._dims);
	auto converted=ti.convertInput4Xcorr(smm._fftSize,false,{},expansions);
	for(auto& variable:converted) for(auto& channel:variable) smm.addVariable(channel._data);
	CPUThreadDevice device(&smm,matrices,1,false,false);
	device.setTrueMismatch(false);
	std::vector<ComputeDeviceModule*> devices[1]={{&device}};
	QuantileSamplingModule sampler(devices,&kernel,1.2f,channels,constants,coefs,false,true,1);
	if(mode!="off"){
		g2s::L1Refinement config;
		config.adaptive=mode=="adaptive";
		config.width=config.adaptive ? 8 : std::stoul(mode);
		config.prepare(images,expansions);
		sampler.setL1Refinement(config);
	}
	unsigned n;
	while(std::cin>>n){
		std::vector<std::vector<int>> offsets(n,std::vector<int>(2));
		std::vector<std::vector<float>> values(n,std::vector<float>(1));
		int lo[2]={0,0}, hi[2]={0,0};
		for(unsigned i=0;i<n;++i){
			if(!(std::cin>>offsets[i][0]>>offsets[i][1]>>values[i][0])) return 1;
			for(unsigned d=0;d<2;++d){
				lo[d]=std::min(lo[d],offsets[i][d]);
				hi[d]=std::max(hi[d],offsets[i][d]);
				if(lo[d]<-int(radius) || hi[d]>int(radius) || hi[d]-lo[d]>=int(dims[d])) return 1;
			}
		}
		auto result=sampler.distribution(offsets,values,0.42f,{1,0});
		if(result.size()!=2) return 1;
		std::cout<<result[0].index<<" "<<result[1].index<<"\n";
	}
	return std::cin.eof() ? 0 : 1;
}
