/* Compare compact and on-demand lookup to the general G2S image API. */
#include "echoOffsets.hpp"
#include <cassert>
#include <cstdio>
#include <numeric>

using namespace g2s;

static void checkSearch(std::vector<unsigned> dims,unsigned radius,const DataImage* kernel=nullptr) {
	DataImage image(dims.size(),dims.data(),1);
	RadiusPath path(image,radius,kernel);
	auto search=buildOffsets(image,radius,kernel);
	const size_t shared=search.shared.size();
	qs_transform_utils::ThreadTransformCache cache;
	// Independent reference, sorted by distance then flat destination index.
	for(unsigned cell=0;cell<image.dataSize();++cell) {
		std::vector<std::pair<uint64_t,unsigned>> expected;
		for(unsigned i=0;i<image.dataSize();++i) {
			unsigned a=cell,b=i;
			uint64_t distance=0;
			unsigned index=0,stride=1;
			bool inside=true;
			for(size_t d=0;d<dims.size();++d) {
				const unsigned n=dims[d];
				const int h=int(b%n)-int(a%n);
				distance+=uint64_t(int64_t(h)*h);
				if(kernel) {
					const unsigned width=kernel->_dims[d];
					const int x=int(width/2)+h;
					if(x<0 || unsigned(x)>=width) { inside=false; break; }
					index+=unsigned(x)*stride;
					stride*=width;
				}
				a/=n;
				b/=n;
			}
			if(!inside || !distance) continue;
			if(kernel) {
				const float w=kernel->_data[index];
				if(!std::isfinite(w) || w<=0.f) continue;
			} else if(distance>uint64_t(radius)*radius) continue;
			expected.emplace_back(distance,i);
		}
		std::sort(expected.begin(),expected.end());
		auto verify=[&](auto cursor) {
			size_t found=0;
			for(size_t i=0;cursor.next(i);++i) {
				unsigned index=0,legacy=0;
				if(!cursor.lookup(image,index,i,nullptr)) continue;
				assert(found<expected.size() && index==expected[found].second);
				assert(image.indexWithDelta(legacy,cell,cursor.lag(i,true)) && legacy==index);
				++found;
			}
			assert(found==expected.size());
		};
		verify(path.cursor(image,cell));
		if(search.complete()) verify(simulation_detail::view(image,nullptr,cache,search.shared,0,cell,0));
		else verify(simulation_detail::view(image,nullptr,cache,search,0,cell,0));
		assert(search.shared.size()==shared);
	}
}

int main() {
	// The builder uses geometry alone and shares the entire benchmark paths.
	DataImage geometry;
	geometry._dims={4000,4000};
	const auto planar=buildOffsets(geometry,62,nullptr);
	assert(planar.complete() && planar.shared.size()==12060);
	geometry._dims={256,256,256};
	const auto volume=buildOffsets(geometry,30,nullptr);
	assert(volume.complete() && volume.shared.size()==113080);
	// The next squared distance has four tied lags. Keep all four together.
	geometry._dims={3,4};
	const auto split=buildOffsets(geometry,3,nullptr);
	assert(!split.complete() && split.shared.size()==4 && split.resumeAt==2);
	checkSearch({3,4},3);
	geometry._dims.assign(DataImage::MaxDimensions,2);
	const auto high=buildOffsets(geometry,4,nullptr);
	assert(high.shared.size()>0 && !high.complete());
	std::printf("shared offsets 2D=%zu 3D=%zu high-rank prefix=%zu\n",
	            planar.shared.size(),volume.shared.size(),high.shared.size());
	unsigned long long probes=0,valid=0,interior=0;
	for(auto dims:std::vector<std::vector<unsigned>>{{1,7},{11,1},{13,19},{7,12,1},{9,7,11},{1,4,3}}) {
		DataImage di(dims.size(),dims.data(),1);
		for(int r:{1,3,12}) {
			CompactPath path(dims.size());
			const int rz=dims.size()==3 ? r : 0;
			for(int z=-rz;z<=rz;++z)
				for(int y=-r;y<=r;++y)
					for(int x=-r;x<=r;++x) {
						const int h[]={x,y,z};
						path.add(h);
					}
			std::vector<std::vector<int>> legacy;
			for(size_t i=0;i<path.size();++i)
				legacy.emplace_back(path[i],path[i]+dims.size());
			for(unsigned cell=0;cell<di.dataSize();++cell) {
				const auto center=path.origin(di,cell);
				interior+=center.interior;
				for(size_t i=0;i<path.size();++i) {
					unsigned expected=0,actual=di.dataSize();
					int scratch[DataImage::MaxDimensions];
					bool ok=di.indexWithDelta(expected,cell,legacy[i],scratch);
					assert(di.indexWithDelta(actual,center,path[i])==ok);
					assert(ok ? actual==expected && actual<di.dataSize() : actual==di.dataSize());
					++probes;
					valid+=ok;
				}
			}
		}
	}
	for(auto dims:std::vector<std::vector<unsigned>>{{1},{27},{3,8},{4,3,5},{2,3,4,3},{2,3,1,4,2}})
		for(unsigned r:{1u,2u,3u,7u,2000000000u}) checkSearch(dims,r);
	for(size_t rank=1;rank<=DataImage::MaxDimensions;++rank) {
		std::vector<unsigned> dims(rank,1);
		dims.front()=3;
		dims[rank/2]=4;
		dims.back()=5;
		checkSearch(dims,5);
	}
	// A kernel replaces the radius. Check long lags, ties, holes, a singleton
	// kernel axis and edge clipping against independent flat-index enumeration.
	unsigned widths[]={11,1,3,5};
	DataImage kernel(4,widths,1);
	checkSearch({7,2,4,3},1,&kernel); // No active lags.
	const float weights[]={0.f,-1.f,NAN,INFINITY,0.25f,2.f,3.f};
	for(unsigned i=0;i<kernel.dataSize();++i) kernel._data[i]=weights[i%7];
	kernel._data[0]=1.f;
	checkSearch({7,2,4,3},1,&kernel);
	assert(interior && valid && valid<probes);
	std::printf("probes=%llu valid=%llu interior_centres=%llu\n",probes,valid,interior);
}
