/*
 * G2S — Echo Sampling. Distributed under the GNU GPL v3 or later.
 */
#ifndef G2S_ECHO_SAMPLING_HPP
#define G2S_ECHO_SAMPLING_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#include "DataImage.hpp"
#include "echoDeterminism.hpp"
#include "echoAdaptive.hpp"
class ComputeDeviceModule;
#include "samplingModule.hpp"

struct EchoParameters {
	unsigned neighbors=32, listSize=8, randomCount=8;
	unsigned earlyCount=0, valueCount=0, adaptiveCount=0;
	unsigned adaptiveBatch=0;
	double adaptiveThreshold=0.;
	g2s::es::Support support{};
	float k=1.5f, alpha=0.f, earlyFraction=0.f, valueTolerance=0.f;
	std::vector<float> penalty{0.f};
	unsigned seed=0;
};

// One list per destination cell. Only its owner writes it, before returning
// from sample(). simulation.hpp publishes the value afterwards and waits for
// all earlier neighbours before calling us. There is no ES scheduling loop.
class EchoSamplingModule final: public SamplingModule {
	using Image=g2s::DataImage;
	using Lags=std::vector<std::vector<int>>;
	using Values=std::vector<std::vector<float>>;
	using Point=std::array<int,3>;
	static constexpr unsigned missing=std::numeric_limits<unsigned>::max();

	struct Grid {
		Point size{{1,1,1}};
		explicit Grid(const Image& image) {
			std::copy(image._dims.begin(),image._dims.end(),size.begin());
		}
		Point coordinates(unsigned p) const {
			return {{int(p%size[0]),int(p/size[0]%size[1]),int(p/size[0]/size[1])}};
		}
		unsigned index(const Point& p) const {
			return (unsigned(p[2])*size[1]+p[1])*size[0]+p[0];
		}
		// Subtract a lag coordinate by coordinate. Flat subtraction can
		// otherwise wrap an invalid proposal across a row or a slice.
		unsigned shift(unsigned p,const Point& h) const {
			Point q=coordinates(p);
			for(unsigned d=0;d<3;++d) {
				q[d]-=h[d];
				if(q[d]<0 || q[d]>=size[d]) return missing;
			}
			return index(q);
		}
	};

	struct Neighbor {
		Point h;
		unsigned cell;
		std::ptrdiff_t offset;
		float observed;
		double weight, radius;
	};
	struct Event {
		Point lo,hi;
		std::vector<Neighbor> neighbors;
		bool supports(const Point& p) const {
			for(unsigned d=0;d<3;++d) if(p[d]<lo[d] || p[d]>hi[d]) return false;
			return true;
		}
	};
	struct Candidate {
		double distance;
		uint32_t tie;
		unsigned index;
		bool operator<(const Candidate& other) const {
			return g2s::es::before(distance,tie,index,other.distance,other.tie,other.index);
		}
	};
	struct alignas(64) Worker {
		Event event;
		std::vector<unsigned> candidates;
		std::vector<Candidate> best;
		std::vector<unsigned> coherent;
		g2s::es::AdaptiveStats adaptiveStats{};
	};

	const EchoParameters params;
	const Image& ti;
	const Grid source, destination;
	const bool categorical;
	const unsigned cells,hardCount,tiCount,earlyUntil;
	const Image* alternatives;
	const unsigned* sources;
	std::vector<unsigned> lists,byValue;
	std::vector<uint16_t> counts;
	std::vector<Worker> workers;

	static SampleContext& threadSampleContext() {
		static thread_local SampleContext context;
		return context;
	}
	static unsigned draw(std::mt19937& rng,unsigned size) {
		return std::uniform_int_distribution<unsigned>(0,size-1)(rng);
	}
	static Point lag(const std::vector<int>& h) {
		return {{h[0],h[1],h.size()==3 ? h[2] : 0}};
	}
	float kernelWeight(const Point& h) const {
		if(!_kernel) return 1.f;
		unsigned index=0;
		for(int d=int(_kernel->_dims.size())-1;d>=0;--d) {
			const unsigned size=_kernel->_dims[d];
			index=index*size+int(size/2)+h[d];
		}
		return _kernel->_data[index];
	}
	void reset(Event& e) const {
		e.lo={{0,0,0}};
		for(unsigned d=0;d<3;++d) e.hi[d]=source.size[d]-1;
		e.neighbors.clear();
	}
	// The valid centre box is the intersection of the supports of all
	// lags. Keep the longest nearest-first prefix fitting in the TI.
	bool append(Event& e,const Point& h,unsigned cell,float value,float weight) const {
		Point lo=e.lo,hi=e.hi;
		float radius2=0.f;
		for(unsigned d=0;d<3;++d) {
			lo[d]=std::max(lo[d],-h[d]);
			hi[d]=std::min(hi[d],source.size[d]-1-h[d]);
			if(lo[d]>hi[d]) return false;
			radius2+=float(h[d])*h[d];
		}
		e.lo=lo; e.hi=hi;
		const std::ptrdiff_t offset=(std::ptrdiff_t(h[2])*source.size[1]+h[1])*source.size[0]+h[0];
		e.neighbors.push_back({h,cell,offset,value,weight,std::sqrt(radius2)});
		return true;
	}
	void normalize(Event& e) const {
		const double radius=std::max(1.,e.neighbors.back().radius);
		double sum=0.;
		for(auto& v:e.neighbors) {
			if(params.alpha>0) v.weight*=std::exp(-params.alpha*v.radius/radius);
			sum+=v.weight;
		}
		for(auto& v:e.neighbors) v.weight/=sum;
	}
	double distance(const Event& e,unsigned p,double limit,double score) const {
		const float* center=ti._data+p;
		for(const auto& v:e.neighbors) {
			const float x=center[v.offset];
			if(categorical) score+=v.weight*float(x!=v.observed);
			else score=g2s::es::accumulateSquared(score,v.weight,x,v.observed);
			if(score>limit) break;
		}
		return score;
	}
	void rank(Worker& w,unsigned p,uint32_t salt,float penalty) const {
		auto& best=w.best;
		const double limit=best.size()==params.listSize ? best.back().distance : std::numeric_limits<double>::infinity();
		const Candidate c{distance(w.event,p,limit,penalty),g2s::es::mix(p^salt),p};
		if(best.size()==params.listSize && !(c<best.back())) return;
		if(best.size()==params.listSize) best.pop_back();
		best.insert(std::lower_bound(best.begin(),best.end(),c),c);
	}
	void bootstrap(Worker& w,uint32_t salt) const {
		auto& e=w.event;
		for(int z=e.lo[2];z<=e.hi[2];++z)
			for(int y=e.lo[1];y<=e.hi[1];++y)
				for(int x=e.lo[0];x<=e.hi[0];++x)
					rank(w,source.index({{x,y,z}}),salt,0.f);
	}
	void save(unsigned cell,const Worker& w) {
		counts[cell]=uint16_t(w.best.size());
		for(size_t i=0;i<w.best.size();++i) lists[size_t(cell)*params.listSize+i]=w.best[i].index;
	}
	void initHardData(Image& di,const Lags& offsets) {
		// Hard data have no sampled source. Seed their lists once from
		// the centre and the nearby hard data, before the shared traversal.
		Worker& w=workers.front();
		for(unsigned cell=0;cell<cells;++cell) {
			if(std::isnan(di._data[cell])) continue;
			reset(w.event);
			append(w.event,{{0,0,0}},cell,di._data[cell],1.f);
			for(const auto& h:offsets) {
				if(w.event.neighbors.size()==params.neighbors) break;
				unsigned other;
				int scratch[3];
				if(!di.indexWithDelta(other,cell,h,scratch) || std::isnan(di._data[other])) continue;
				if(!append(w.event,lag(h),other,di._data[other],kernelWeight(lag(h)))) break;
			}
			normalize(w.event);
			w.best.clear();
			bootstrap(w,g2s::es::mix(cell^params.seed));
			save(cell,w);
		}
	}
	float penalty(g2s_path_index_t order) const {
		if(params.penalty.size()==1) return params.penalty.front();
		const double f=(double(order)+hardCount)/cells;
		int bin=int(std::floor(64.*(1.-std::log(f)/std::log(1.e-4))));
		return params.penalty[std::max(0,std::min(63,bin))];
	}
	void propose(Worker& w,std::mt19937& rng) const {
		auto& e=w.event;
		auto& out=w.candidates;
		out.clear();
		auto add=[&](unsigned p) {
			if(p!=missing && e.supports(source.coordinates(p))) out.push_back(p);
		};
		for(const auto& v:e.neighbors) {
			const size_t base=size_t(v.cell)*params.listSize;
			for(unsigned j=0;j<counts[v.cell];++j) {
				const unsigned p=source.shift(lists[base+j],v.h);
				if(p==missing) continue;
				add(p);
				if(alternatives) {
					const float* row=alternatives->_data+size_t(p)*alternatives->_nbVariable;
					for(unsigned k=0;k<alternatives->_nbVariable;++k) if(row[k]>=0) add(unsigned(row[k]));
				}
			}
		}
		if(out.empty()) return; // Bootstrap only if no propagated centre is valid.
		const bool early=threadSampleContext().pathIndex<=earlyUntil;
		const unsigned count=early ? params.earlyCount : params.randomCount;
		for(unsigned r=0;r<count;++r) {
			Point p;
			for(unsigned d=0;d<3;++d) p[d]=std::uniform_int_distribution<int>(e.lo[d],e.hi[d])(rng);
			out.push_back(source.index(p));
		}
		for(unsigned r=0;r<params.valueCount;++r) {
			const auto& v=e.neighbors[draw(rng,e.neighbors.size())];
			auto low=std::lower_bound(byValue.begin(),byValue.end(),v.observed-params.valueTolerance,
				[&](unsigned i,float x){return ti._data[i]<x;});
			auto high=std::upper_bound(low,byValue.end(),v.observed+params.valueTolerance,
				[&](float x,unsigned i){return x<ti._data[i];});
			if(low==high) {
				if(low!=byValue.begin()) --low;
				if(high!=byValue.end()) ++high;
			}
			add(source.shift(low[draw(rng,high-low)],v.h));
		}
		std::sort(out.begin(),out.end());
		out.erase(std::unique(out.begin(),out.end()),out.end());
	}

	template<class Consider>
	void adapt(Worker& w,unsigned cell,float lambda,const Consider& consider) const {
		const auto& e=w.event;
		const bool uniform=categorical && !_kernel && params.alpha==0.f && lambda==0.f;
		// In batch mode only, discount error that no TI center can remove.
		double floor=0.;
		if(params.adaptiveBatch) {
			for(const auto& v:e.neighbors)
				floor=params.support.accumulate(floor,v.cell,v.observed,v.weight,categorical);
		}
		auto poor=[&]() {
			return g2s::es::excess(w.best.front().distance,floor,unsigned(e.neighbors.size()),uniform)
			       >params.adaptiveThreshold;
		};
		if(!poor()) return;
		const double initial=w.best.front().distance;
		const unsigned batch=params.adaptiveBatch ? params.adaptiveBatch : params.adaptiveCount;
		unsigned i=0;
		do {
			const unsigned end=std::min(i+batch,params.adaptiveCount);
			// A batch boundary never resets the proposal counter.
			for(;i<end;++i) {
				Point q;
				for(unsigned d=0;d<3;++d)
					q[d]=e.lo[d]+int(g2s::es::adaptiveDraw(params.seed,cell,i,d,e.hi[d]-e.lo[d]+1));
				const unsigned p=source.index(q);
				// Only a candidate still in the top M could enter twice.
				if(std::none_of(w.best.begin(),w.best.end(),[&](const Candidate& c){return c.index==p;}))
					consider(p);
			}
		} while(i<params.adaptiveCount && poor());
		++w.adaptiveStats.events;
		w.adaptiveStats.draws+=i;
		if(w.best.front().distance<initial) ++w.adaptiveStats.improved;
	}

public:
	EchoSamplingModule(Image& training,Image& di,const Lags& offsets,const EchoParameters& options,
	                   unsigned threads,unsigned hard,unsigned pathSize,const unsigned* indexMap,
	                   Image* kernel=nullptr,Image* table=nullptr):
		SamplingModule(nullptr,kernel),params(options),ti(training),source(ti),destination(di),
		categorical(ti._types[0]==Image::Categorical),cells(di.dataSize()),hardCount(hard),tiCount(training.dataSize()),
		earlyUntil(unsigned(std::ceil(double(params.earlyFraction)*pathSize))),
		alternatives(table),sources(indexMap),lists(size_t(cells)*params.listSize),
		counts(cells,0),workers(threads) {
		if(params.valueCount) {
			byValue.resize(tiCount);
			std::iota(byValue.begin(),byValue.end(),0u);
			std::stable_sort(byValue.begin(),byValue.end(),[&](unsigned i,unsigned j){ return ti._data[i]<ti._data[j]; });
		}
		if(hardCount) initHardData(di,offsets);
	}

	g2s::es::AdaptiveStats adaptiveStats() const {
		g2s::es::AdaptiveStats total{};
		for(const auto& w:workers) {
			total.events+=w.adaptiveStats.events;
			total.improved+=w.adaptiveStats.improved;
			total.draws+=w.adaptiveStats.draws;
		}
		return total;
	}

	bool useRawNeighborValues() const override { return true; }
	bool strictInformedNeighbors() const override { return true; }
	bool sampleEmptyNeighborhood() const override { return true; }
	void setSampleContext(const SampleContext& context) override {
		threadSampleContext()=context;
	}

	matchLocation sample(Lags lags,Values values,float localSeed,matchLocation,unsigned moduleID,
	                     bool,unsigned,float,int,Image*) override {
		auto& w=workers[moduleID];
		const auto& ctx=threadSampleContext();
		const unsigned cell=ctx.currentCell;
		// Independent of OpenMP team size and scheduling order.
		std::mt19937 rng(g2s::es::cellSeed(ctx.globalSeed,cell));
		reset(w.event);
		const auto origin=destination.coordinates(cell);
		for(size_t i=0;i<lags.size();++i) {
			const auto h=lag(lags[i]);
			Point q=origin;
			for(unsigned d=0;d<3;++d) q[d]+=h[d];
			if(!append(w.event,h,destination.index(q),values[i][0],kernelWeight(h))) break;
		}
		if(w.event.neighbors.empty()) {
			const size_t base=size_t(cell)*params.listSize;
			for(unsigned i=0;i<params.listSize;++i) lists[base+i]=draw(rng,tiCount);
			counts[cell]=params.listSize;
			return {0,lists[base]};
		}
		normalize(w.event);
		propose(w,rng);
		w.best.clear();
		const uint32_t salt=rng();
		if(w.candidates.empty()) {
			bootstrap(w,salt);
		}else{
			const float lambda=penalty(ctx.pathIndex);
			w.coherent.clear();
			if(lambda>0) {
				for(const auto& v:w.event.neighbors)
					if(sources[v.cell]!=missing) w.coherent.push_back(source.shift(sources[v.cell],v.h));
			}
			auto consider=[&](unsigned p) {
				const auto reuse=std::count(w.coherent.begin(),w.coherent.end(),p);
				rank(w,p,salt,lambda*float(reuse)/w.event.neighbors.size());
			};
			for(unsigned p:w.candidates) consider(p);
			if(params.adaptiveCount) adapt(w,cell,lambda,consider);
		}
		save(cell,w);
		const auto j=g2s::es::selectedRank(localSeed,params.k,unsigned(w.best.size()));
		return {0,w.best[j].index};
	}

	narrownessMeasurment narrowness(Lags,Values,float,unsigned,bool) override {
		throw std::logic_error("Echo Sampling uses vector simulation");
	}
};

#endif
