/*
 * G2S — reuse ordered QS and DS neighbourhoods without changing kernel
 * priorities or the correspondence to DS kernel weights. GPL v3 or later.
 */
#ifndef G2S_COMPACT_NEIGHBORS_HPP
#define G2S_COMPACT_NEIGHBORS_HPP

#include "simulationPath.hpp"

namespace g2s {

// Unlike ES, QS and DS have already ordered the lags by kernel priority.
// Keep the original order, including ties and the centre if present.
inline bool packNeighbors(CompactPath& dest,const simulation_detail::Path& path,size_t rank) {
	if(dest.rank()!=rank) return false;
	dest.reserve(path.size());
	for(const auto& h:path) {
		if(h.size()!=rank) return false;
		dest.add(h.data());
	}
	return true;
}

// Dispatch once per vector simulation. The generic path also handles
// transformations where the search and matching coordinates can differ.
template<class Run>
void withNeighborPaths(std::vector<simulation_detail::Path>& paths,const DataImage& di,
                       bool circular,const qs_transform_utils::TransformContext* transform,Run run) {
	const size_t rank=di._dims.size();
	if(circular || transform || !rank || rank>DataImage::MaxDimensions) {
		run(paths);
		return;
	}
	std::vector<CompactPath> compact(paths.size(),CompactPath(rank));
	for(size_t i=0;i<paths.size();++i) {
		if(!packNeighbors(compact[i],paths[i],rank)) {
			run(paths);
			return;
		}
	}
	run(compact);
}
} // namespace g2s
#endif
