#ifndef G2S_L1_REFINEMENT_HPP
#define G2S_L1_REFINEMENT_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "DataImage.hpp"
#include "computeDeviceModule.hpp"

namespace g2s {

// Bound any overshoot of the stored (float) coefficients between grid points.
// On an interval of length h the linear interpolation error is <= h^2 sup|q''|/8.
// This also covers a Remez fit that touches the bound between exchange points.
inline double l1Overshoot(const L1Expansion& expansion){
	const double pi=3.14159265358979323846;
	const size_t n=std::max<size_t>(4096,1024*expansion.weights.size());
	double curvature=0., above=0.;
	std::vector<double> weights(expansion.weights.begin(),expansion.weights.end());
	for(size_t m=0;m<weights.size();++m){
		const double omega=(2*m+1)*pi;
		curvature+=std::abs(weights[m])*omega*omega;
	}
	for(size_t i=0;i<=n;++i){
		const double d=double(i)/n;
		above=std::max(above,l1ExpansionValue(weights,d,expansion.constant)-d);
	}
	return above+curvature/(8.*n*n);
}

struct L1Refinement {
	unsigned width=0; // 0 disables refinement. Otherwise retain at least ceil(k) per TI.
	bool adaptive=false;
	const std::vector<DataImage>* images=nullptr;
	std::vector<L1Expansion> expansions;
	std::vector<double> overshoot;

	void prepare(const std::vector<DataImage>& tis, const std::vector<L1Expansion>& variables){
		images=&tis;
		expansions=variables;
		overshoot.clear();
		for(const auto& e:variables) overshoot.push_back(adaptive ? l1Overshoot(e) : 0.);
	}
};

// Per query, shared across eligible TIs. The CPU score is the unnormalised
// *negative* mismatch without the candidate-independent constant.
class L1Search {
	struct Candidate {
		double distance;
		uint32_t tie;
		unsigned ti, index;
		bool operator<(const Candidate& other) const {
			if(distance!=other.distance) return distance<other.distance;
			if(tie!=other.tie) return tie<other.tie;
			return ti!=other.ti ? ti<other.ti : index<other.index;
		}
	};
	struct Term { std::ptrdiff_t offset; double value, weight; float lower, upper; };
	std::vector<Candidate> best;

	// Seeded tie-breaking independent of scan order and shortlist size.
	static uint32_t tieKey(unsigned seed, unsigned ti, unsigned index){
		uint32_t x=seed+0x9e3779b9u*ti+index;
		x=(x^(x>>16))*0x7feb352du;
		x=(x^(x>>15))*0x846ca68bu;
		return x^(x>>16);
	}
public:
	void add(const L1Refinement& config, unsigned ti, ComputeDeviceModule& device,
	         DataImage& kernel, const std::vector<std::vector<int>>& offsets,
	         const std::vector<std::vector<float>>& values, unsigned k, unsigned seed){
		const auto& image=(*config.images)[ti];
		const unsigned size=device.getErrorsArraySize();
		const float* scores=device.getErrorsArray();
		const unsigned width=std::min(size,std::max(k,config.width));
		std::vector<Term> terms;
		terms.reserve(offsets.size()*image._nbVariable);
		unsigned center=0;
		for(size_t d=kernel._dims.size();d-- > 0;)
			center=center*kernel._dims[d]+kernel._dims[d]/2;
		std::vector<int> scratch(kernel._dims.size());
		double constant=0., margin=0.;
		const double fftStages=std::log2(double(size));
		for(size_t j=0;j<offsets.size();++j){
			unsigned cell;
			if(!kernel.indexWithDelta(cell,center,offsets[j],scratch.data())) continue;
			std::ptrdiff_t shift=0;
			for(size_t d=image._dims.size();d-- > 0;)
				shift=shift*image._dims[d]+offsets[j][d];
			for(unsigned v=0;v<image._nbVariable;++v){
				const double w=kernel._data[cell*kernel._nbVariable+v%kernel._nbVariable];
				if(std::isnan(values[j][v]) || w==0.) continue;
				const auto& e=config.expansions[v];
				const double s=std::max(e.lowerBound,std::min(values[j][v],e.upperBound));
				terms.push_back({shift*image._nbVariable+v,s,w,e.lowerBound,e.upperBound});
				if(!config.adaptive) continue;
				constant+=w*e.range()*e.constant;
				// Separate the interpolation bound from a numerical safety
				// allowance for float phases, channel sums and FFT roundoff.
				const double allowance=64.*std::numeric_limits<float>::epsilon()
					*(1.+fftStages+e.numberOfHarmonics());
				margin+=w*e.range()*(config.overshoot[v]+allowance);
			}
		}

		auto cutoff=[&](){ return best.size()<k ? std::numeric_limits<double>::infinity() : best.front().distance; };
		auto evaluate=[&](unsigned index){
			// The CPU mask has already excluded every position where the
			// original matching offsets would leave the non-circular TI.
			const float* base=image._data+size_t(device.cvtIndexToPosition(index))*image._nbVariable;
			double distance=0.;
			const double limit=cutoff();
			for(const Term& term:terms){
				distance+=term.weight*std::abs(double(std::max(term.lower,std::min(base[term.offset],term.upper)))-term.value);
				if(distance>limit) return;
			}
			const Candidate candidate{distance,tieKey(seed,ti,index),ti,index};
			if(best.size()==k){
				if(!(candidate<best.front())) return;
				std::pop_heap(best.begin(),best.end());
				best.pop_back();
			}
			best.push_back(candidate);
			std::push_heap(best.begin(),best.end());
		};

		// If all positions are requested, avoid allocating a TI-sized heap.
		if(width==size){
			for(unsigned i=0;i<size;++i) if(scores[i]!=-INFINITY) evaluate(i);
			return;
		}
		std::vector<Candidate> head;
		head.reserve(width);
		float minimum=-INFINITY;
		for(unsigned i=0;i<size;++i){
			if(scores[i]<minimum || scores[i]==-INFINITY) continue;
			const double d=std::isfinite(scores[i]) ? -double(scores[i]) : -INFINITY;
			const Candidate candidate{d,tieKey(seed,ti,i),ti,i};
			if(head.size()==width){
				if(!(candidate<head.front())) continue;
				std::pop_heap(head.begin(),head.end());
				head.pop_back();
			}
			head.push_back(candidate);
			std::push_heap(head.begin(),head.end());
			if(head.size()==width) minimum=-head.front().distance;
		}
		for(const auto& candidate:head) evaluate(candidate.index);
		if(!config.adaptive || head.size()<width) return;

		// Never discard a possible tie. Tighten the threshold as we go.
		// The map is scratch space, overwritten by candidateForPattern on the next query.
		for(const auto& candidate:head) device.getErrorsArray()[candidate.index]=-INFINITY;
		double threshold=(constant-margin-cutoff())*size;
		for(unsigned i=0;i<size;++i){
			if(scores[i]<threshold || scores[i]==-INFINITY) continue;
			evaluate(i);
			threshold=(constant-margin-cutoff())*size;
		}
	}

	// The caller only uses these scores for ordering. Store ranks, avoiding
	// rounding near-equal double distances back to float across multiple TIs.
	void writeRanks(float* scores, unsigned* positions, unsigned k){
		std::sort_heap(best.begin(),best.end());
		for(size_t rank=0;rank<best.size();++rank){
			const auto& c=best[rank];
			const size_t slot=size_t(c.ti)*k+rank;
			scores[slot]=-float(rank);
			positions[slot]=c.index;
		}
	}
};

} // namespace g2s
#endif
