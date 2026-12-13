// Time just the cache key calculation, with no simulation or file I/O.
#include "cacheKey.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

int main(){
	using namespace g2s::cache;
	std::vector<unsigned char> data(64000000);
	for(std::size_t i=0;i<data.size();++i) data[i]=static_cast<unsigned char>(i);
	std::vector<double> timings[2];
	for(int trial=0;trial<10;++trial){
		for(int j=0;j<2;++j){
			const int index=(trial+j)%2;
			const auto method=index ? Algorithm::XXH3_128 : Algorithm::SHA256;
			data.front()=static_cast<unsigned char>(trial);
			const auto begin=std::chrono::steady_clock::now();
			const Key key=contentKey(data.data(),data.size(),method);
			const auto end=std::chrono::steady_clock::now();
			if(trial) timings[index].push_back(std::chrono::duration<double,std::milli>(end-begin).count());
			if(!key[0]) return 1;
			std::printf("%s\n",key.data());
		}
	}
	for(int index=0;index<2;++index){
		auto& times=timings[index];
		std::sort(times.begin(),times.end());
		std::printf("%s median for %zu bytes = %.3f ms\n",index ? "XXH3-128" : "PicoSHA2",data.size(),times[times.size()/2]);
	}
}
