/*
 * G2S — neighbourhoods for the vector simulation driver. GPL v3 or later.
 */
#ifndef G2S_SIMULATION_PATH_HPP
#define G2S_SIMULATION_PATH_HPP

#include <algorithm>
#include <stdexcept>
#include "qsTransformUtils.hpp"
#include "radiusPath.hpp"

namespace g2s {

// One contiguous, rank-wide row per lag. Reach bounds the non-circular
// search on each axis, including for sparse or asymmetric kernels.
class CompactPath {
	size_t axes;
	std::vector<int> lags;
	DataImage::AxisSizes reach{};
public:
	explicit CompactPath(size_t rank):axes(rank) {
		if(!axes || axes>DataImage::MaxDimensions) throw std::invalid_argument("Invalid path rank");
	}
	void reserve(size_t count) {
		if(count>lags.max_size()/axes) throw std::length_error("Search path too large");
		lags.reserve(count*axes);
	}
	void add(const int* h) {
		lags.insert(lags.end(),h,h+axes);
		for(size_t d=0;d<axes;++d)
			reach[d]=std::max(reach[d],h[d]<0 ? 0u-unsigned(h[d]) : unsigned(h[d]));
	}
	// Retaining the old reach is conservative for the interior fast path.
	void truncate(size_t count) {
		if(count<size()) lags.resize(count*axes);
	}
	size_t rank() const { return axes; }
	size_t size() const { return lags.size()/axes; }
	const int* operator[](size_t i) const { return lags.data()+i*axes; }
	DataImage::DeltaOrigin origin(const DataImage& image,unsigned cell) const {
		return image.deltaOrigin(cell,reach);
	}
};

namespace simulation_detail {
using Path=std::vector<std::vector<int>>;
using qs_transform_utils::TransformContext;
using qs_transform_utils::ThreadTransformCache;

inline void prepare(Path& path,size_t rank,bool,const TransformContext*) {
	for(auto& h:path) h.resize(rank,0);
}
template<class Search>
inline void prepare(const Search& path,size_t rank,bool circular,const TransformContext* transform) {
	if(path.rank()!=rank || circular || transform)
		throw std::invalid_argument("Ordered search requires a matching non-circular, untransformed grid");
}

// The scheduler selects the path representation at compile time. Both
// the dependency prepass and the traversal use the same neighbourhood.
struct VectorView {
	qs_transform_utils::EffectivePath path;
	unsigned cell;
	bool next(size_t i) const { return i<path.simulationPath->size(); }
	bool lookup(DataImage& di,unsigned& index,size_t i,int* scratch) const {
		return di.indexWithDelta(index,cell,(*path.simulationPath)[i],scratch);
	}
	const std::vector<int>& lag(size_t i,bool simulationSpace) const {
		return (*(simulationSpace ? path.simulationPath : path.matchingPath))[i];
	}
};
struct CompactView {
	const CompactPath& path;
	DataImage::DeltaOrigin center;
	size_t count;
	bool next(size_t i) const { return i<count; }
	bool lookup(DataImage& di,unsigned& index,size_t i,int*) const {
		return di.indexWithDelta(index,center,path[i]);
	}
	const int* offset(size_t i) const { return path[i]; }
	// Only accepted neighbours cross the existing SamplingModule interface.
	std::vector<int> lag(size_t i,bool) const {
		return std::vector<int>(path[i],path[i]+path.rank());
	}
};

inline VectorView view(const DataImage&,const TransformContext* transform,ThreadTransformCache& cache,
                       const Path& path,int kernel,unsigned cell,uint64_t order) {
	return {qs_transform_utils::effectivePath(transform,cache,path,kernel,cell,order,0),cell};
}
inline CompactView view(const DataImage& di,const TransformContext*,ThreadTransformCache&,
                        const CompactPath& path,int,unsigned cell,uint64_t) {
	return {path,path.origin(di,cell),path.size()};
}
template<class Search>
inline auto view(const DataImage& di,const TransformContext*,ThreadTransformCache&,
                 const Search& path,int,unsigned cell,uint64_t) -> decltype(path.cursor(di,cell)) {
	return path.cursor(di,cell);
}
} // namespace simulation_detail
} // namespace g2s
#endif
