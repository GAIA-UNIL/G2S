/* G2S — ordered QS and DS vector searches. GPL v3 or later. */
#include "compactNeighbors.hpp"
#include <cassert>
#include <type_traits>

int main() {
	using namespace g2s;
	using Paths=std::vector<simulation_detail::Path>;
	for(auto dims:std::vector<std::vector<unsigned>>{{7,3},{4,7,5},{4,3,2,2},std::vector<unsigned>(13,2)}) {
		DataImage di(dims.size(),dims.data(),2);
		Paths paths{{{2,0},{0,1},{0,0},{1,0},{-1,0}},{{0,-1},{0,0}}};
		if(dims.size()>2) {
			for(auto& path:paths) for(auto& h:path) h.resize(dims.size());
			paths.front()[1].back()=-1;
		}
		unsigned calls=0;
		withNeighborPaths(paths,di,false,nullptr,[&](auto& selected) {
			++calls;
			assert(selected.size()==paths.size());
			for(size_t k=0;k<paths.size();++k) {
				assert(selected[k].size()==paths[k].size());
				for(unsigned cell=0;cell<di.dataSize()/di._nbVariable;++cell) {
					qs_transform_utils::ThreadTransformCache cache;
					auto view=simulation_detail::view(di,nullptr,cache,selected[k],k,cell,0);
					assert((std::is_same<decltype(view),simulation_detail::CompactView>::value));
					for(size_t i=0;i<paths[k].size();++i) {
						const auto& h=paths[k][i];
						assert(view.lag(i,true)==h && view.lag(i,false)==h);
						unsigned expected=0,actual=0;
						int scratch[DataImage::MaxDimensions];
						bool valid=di.indexWithDelta(expected,cell,h,scratch);
						assert(view.lookup(di,actual,i,scratch)==valid);
						if(valid) assert(actual==expected);
					}
				}
			}
		});
		auto generic=[&](auto& chosen) {
			++calls;
			assert((std::is_same<decltype(chosen),Paths&>::value));
		};
		qs_transform_utils::TransformContext transform;
		withNeighborPaths(paths,di,true,nullptr,generic);
		withNeighborPaths(paths,di,false,&transform,generic);
		paths.back().back().pop_back();
		withNeighborPaths(paths,di,false,nullptr,generic);
		assert(calls==4);
	}
}
