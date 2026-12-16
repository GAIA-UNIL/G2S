/*
 * G2S — shared n-dimensional Echo Sampling neighbourhood. GPL v3 or later.
 */
#ifndef G2S_ECHO_OFFSETS_HPP
#define G2S_ECHO_OFFSETS_HPP

#include <optional>
#include "simulationPath.hpp"

namespace g2s {

// Most searches only need 'shared'. If a complete nD ball is too large,
// retain whole distance shells and continue at the first unshared shell.
struct EchoOffsets {
	CompactPath shared;
	RadiusPath radius;
	uint64_t resumeAt=0;

	bool complete() const { return resumeAt==0; }
	size_t rank() const { return shared.rank(); }
	size_t size() const { return complete() ? shared.size() : radius.size(); }

	struct Cursor {
		simulation_detail::CompactView prefix;
		const EchoOffsets& path;
		const DataImage& image;
		std::optional<RadiusPath::Cursor> tail;

		bool next(size_t i) {
			if(prefix.next(i)) return true;
			if(path.complete()) return false;
			if(!tail) tail.emplace(path.radius,image,&prefix.center,path.resumeAt);
			return tail->next(i);
		}
		bool lookup(DataImage& di,unsigned& index,size_t i,int* scratch) const {
			return tail ? tail->lookup(di,index,i,scratch) : prefix.lookup(di,index,i,scratch);
		}
		const int* offset(size_t i) const {
			return tail ? tail->offset(i) : prefix.offset(i);
		}
		std::vector<int> lag(size_t i,bool) const {
			const auto h=offset(i);
			return std::vector<int>(h,h+path.rank());
		}
	};
	Cursor cursor(const DataImage& di,unsigned cell) const {
		return {{shared,shared.origin(di,cell),shared.size()},*this,di,{}};
	}
};

// Enumerate once in increasing squared distance, first axis fastest for
// equal distances. Store only relative coordinates, never flat addresses.
inline EchoOffsets buildOffsets(const DataImage& di,unsigned radius,const DataImage* kernel) {
	const size_t rank=di._dims.size();
	EchoOffsets path{CompactPath(rank),RadiusPath(di,radius,kernel)};
	// Budget one coordinate word per DI cell, with room for all unit steps.
	const size_t maxLags=std::max(2*rank,(path.radius.size()+1)/rank);
	auto cursor=path.radius.allOffsets(di);
	uint64_t distance=0;
	size_t shellStart=0;
	while(cursor.next(path.shared.size())) {
		if(cursor.distanceSquared()!=distance) {
			distance=cursor.distanceSquared();
			shellStart=path.shared.size();
		}
		if(path.shared.size()==maxLags) {
			// A partial shell would change tie order at the join.
			path.shared.truncate(shellStart);
			path.resumeAt=distance;
			break;
		}
		path.shared.add(cursor.offset(path.shared.size()));
	}
	return path;
}

} // namespace g2s
#endif
