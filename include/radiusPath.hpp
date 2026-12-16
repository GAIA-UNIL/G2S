/*
 * G2S — lazy nearest-first integer offsets. GPL v3 or later.
 */
#ifndef G2S_RADIUS_PATH_HPP
#define G2S_RADIUS_PATH_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include "DataImage.hpp"

namespace g2s {

// Use the same centred, first-axis-fast lookup for filtering and scoring.
inline float kernelWeightAtLag(const DataImage* kernel,const int* h) {
	if(!kernel) return 1.f;
	unsigned index=0;
	for(size_t d=kernel->_dims.size();d-- > 0;) {
		const unsigned size=kernel->_dims[d];
		index=index*size+int(size/2)+h[d];
	}
	return kernel->_data[index];
}

// Enumerate a radius or kernel within the valid DI box. A cursor holds only
// O(rank) state, so a short search never needs the full n-dimensional ball.
class RadiusPath {
	using Point=std::array<int,DataImage::MaxDimensions>;
	using Distance=uint64_t;
	static Distance square(int x) { return Distance(int64_t(x)*x); }
	size_t axes;
	unsigned cells;
	Distance limit;
	const DataImage* kernel;
public:
	RadiusPath(const DataImage& di,unsigned radius,const DataImage* weights=nullptr):
		axes(di._dims.size()),cells(1),limit(weights ? 0 : Distance(radius)*radius),kernel(weights) {
		// An explicit kernel replaces the radius. Include its farthest corner.
		for(size_t d=0;d<axes;++d) {
			cells*=di._dims[d];
			if(kernel) limit+=square(int(kernel->_dims[d]/2));
		}
	}
	size_t rank() const { return axes; }
	// Upper bound for the scheduler's neighbour scratch space.
	size_t size() const { return cells-1; }

	class Cursor {
		const RadiusPath& search;
		DataImage::DeltaOrigin center;
		Point lo{},hi{},h{},end{};
		std::array<Distance,DataImage::MaxDimensions> remaining{};
		Distance shell=0,nextShell=1;
		size_t axis;
		bool started=false;

		// Higher axes are fixed. Limit this axis by the remaining squared
		// radius and remember the nearest excluded prefix. Its other axes
		// can all be zero, so it is a candidate for the next occupied shell.
		void descend(Distance budget) {
			remaining[axis]=budget;
			int b=int(std::sqrt(double(budget)));
			if(square(b)>budget) --b;
			const int extent=std::max(-lo[axis],hi[axis]);
			if(b<extent) nextShell=std::min(nextShell,shell-budget+square(b+1));
			h[axis]=std::max(lo[axis],-b);
			end[axis]=std::min(hi[axis],b);
			// Only the two exact roots can complete the innermost axis.
			if(axis==0) {
				if(square(b)!=budget) h[0]=end[0]+1;
				else if(h[0]!=-b) h[0]=b;
			}
		}

		bool advance() {
			if(started) {
				if(h[0]<0) h[0]=-h[0];
				else ++h[0];
			} else {
				started=true;
				if(shell>search.limit) return false;
				nextShell=std::numeric_limits<Distance>::max();
				descend(shell);
			}
			for(;;) {
				if(h[axis]>end[axis]) {
					if(axis+1<search.axes) {
						++axis;
						++h[axis];
					} else {
						if(nextShell>search.limit) return false;
						shell=nextShell;
						nextShell=std::numeric_limits<Distance>::max();
						descend(shell);
					}
				} else if(axis==0) {
					return true;
				} else {
					const auto budget=remaining[axis]-square(h[axis]);
					--axis;
					descend(budget);
				}
			}
		}

	public:
		// A shared search covers every displacement possible anywhere on the DI.
		// A site search clips the same order to the bounds of one cell.
		Cursor(const RadiusPath& path,const DataImage& di,const DataImage::DeltaOrigin* origin,
		       Distance first):search(path),center(origin ? *origin : DataImage::DeltaOrigin{}),
		                       shell(first),axis(path.axes-1) {
			for(size_t d=0;d<path.axes;++d) {
				const int extent=int(di._dims[d]-1);
				const int reach=path.kernel ? int(path.kernel->_dims[d]/2) : extent;
				const int x=int(center.coordinates[d]);
				lo[d]=-std::min(reach,origin ? x : extent);
				hi[d]=std::min(reach,extent-x);
			}
		}
		Distance distanceSquared() const { return shell; }
		// The driver visits lags sequentially. Every generated lag is valid,
		// so indexWithDelta can use the interior (no wrap) calculation.
		bool next(size_t) {
			if(!search.kernel) return advance();
			while(advance()) {
				const float weight=kernelWeightAtLag(search.kernel,h.data());
				if(weight>0.f && std::isfinite(weight)) return true;
			}
			return false;
		}
		bool lookup(DataImage& di,unsigned& index,size_t,int*) const {
			return di.indexWithDelta(index,center,h.data());
		}
		std::vector<int> lag(size_t,bool) const {
			return std::vector<int>(h.begin(),h.begin()+search.axes);
		}
		const int* offset(size_t) const { return h.data(); }
	};
	Cursor allOffsets(const DataImage& di) const { return Cursor(*this,di,nullptr,1); }
	Cursor cursor(const DataImage& di,unsigned cell,Distance first=1) const {
		const auto origin=di.deltaOrigin(cell,{});
		return Cursor(*this,di,&origin,first);
	}
};

} // namespace g2s
#endif
