/*
 * G2S
 * Copyright (C) 2018, Mathieu Gravey (gravey.mathieu@gmail.com) and UNIL (University of Lausanne)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef L1_EXPANSION_HPP
#define L1_EXPANSION_HPP

// L1 (absolute difference) mismatch for continuous variables, as a sum of cross-correlations.
//
// With both values normalised to [0,1], d=t-s lies in [-1,1] and
//     |d| = 1/2 - sum_{m>=0} a_m cos((2m+1) pi d),        a_m = 4/(pi^2 (2m+1)^2),
// where each term separates:  cos(k pi (t-s)) = cos(k pi t)cos(k pi s) + sin(k pi t)sin(k pi s).
// Keeping the first K harmonics therefore costs 2K training-image channels (cos and sin of each
// harmonic), which fit in the same decomposition as L2 (T^2, T) and the categorical indicators.
//
// Two sets of weights a_m are available:
//  - Fourier: the series coefficients, with the constant written as sum_{m<K} a_m instead of 1/2,
//    i.e. |d| ~ sum_{m<K} a_m (1 - cos((2m+1) pi d)). Every dropped term is >= 0, so the truncation
//    is a lower bound of |d|, is never negative and is exact at d=0. Its largest error is at |d|=1.
//    (With the constant 1/2 the truncation is NOT a lower bound: it overestimates |d| for |d|<1/2.)
//  - minimax (default): the weights with the smallest maximum error E over d in [-1,1] when the
//    constant is 1/2 (Remez fit). The constant actually used is sum_{m<K} a_m = 1/2 - E, which only
//    shifts the mismatch by E: it is then exact at d=0, never negative, a lower bound of |d|, and
//    its largest error is 2E, about half that of the Fourier weights. The shape, hence the ranking
//    of the candidates on a complete training image, is that of the minimax fit.
// The constant is the same for every candidate, so it only changes the ranking when training-image
// values are missing (the number of compared values then differs between candidates).

#include <cmath>
#include <vector>
#include "typeDefine.hpp"

namespace g2s{

enum L1WeightType{
	L1_FOURIER,
	L1_MINIMAX
};

// The expansion of one variable. No weights means that the variable is not an L1 variable.
struct L1Expansion{
	float lowerBound=0.f;			// normalisation range, in data units
	float upperBound=1.f;
	float constant=0.5f;			// |d| ~ constant - sum_m weights[m] cos((2m+1) pi d), d normalised
	std::vector<float> weights;		// one per harmonic, harmonic m has frequency 2m+1

	inline bool active() const { return !weights.empty(); }
	inline unsigned numberOfHarmonics() const { return weights.size(); }
	inline float range() const { return upperBound-lowerBound; }

	// channel of harmonic m: its cosine or its sine part
	inline conversionType channel(unsigned m, bool sine) const {
		const double pi=3.14159265358979323846;
		return conversionType(sine ? conversionType::Sin : conversionType::Cos, lowerBound, upperBound, float((2*m+1)*pi/double(range())));
	}
};

inline std::vector<double> l1FourierWeights(unsigned numberOfHarmonics){
	const double pi=3.14159265358979323846;
	std::vector<double> weights(numberOfHarmonics);
	for (unsigned m = 0; m < numberOfHarmonics; ++m)
	{
		weights[m]=4./(pi*pi*double(2*m+1)*double(2*m+1));
	}
	return weights;
}

// value of the truncated expansion for a normalised difference d
inline double l1ExpansionValue(const std::vector<double> &weights, double d, double constant=0.5){
	const double pi=3.14159265358979323846;
	double value=constant;
	for (size_t m = 0; m < weights.size(); ++m)
	{
		value-=weights[m]*std::cos(double(2*m+1)*pi*d);
	}
	return value;
}

// Weights minimising max |  |d| - (1/2 - sum_m a_m cos((2m+1) pi d))  | over d in [-1,1].
// Both sides are even in d and odd around d=1/2, so the fit is done on [0,1/2), where the K cosines
// form a Chebyshev system, with a Remez exchange on a dense grid. The fit uses the constant 1/2;
// makeL1Expansion then lowers it by the largest error so that the expansion is zero at d=0.
// Returns false (and leaves weights untouched) if the exchange did not converge.
inline bool l1MinimaxWeights(unsigned numberOfHarmonics, std::vector<double> &weights, double* maxError=nullptr){
	const double pi=3.14159265358979323846;
	const unsigned K=numberOfHarmonics;
	if(K==0) return false;
	const unsigned gridSize=std::max(20000u,4000u*K);
	const unsigned n=K+1; // unknowns: K weights and the levelled error

	auto position=[gridSize](unsigned j){ return 0.5*double(j)/double(gridSize); };

	std::vector<unsigned> reference(n);
	for (unsigned i = 0; i < n; ++i)
	{
		reference[i]=unsigned((double(i)/double(n))*gridSize);
	}

	std::vector<double> solution(n,0.);
	std::vector<double> error(gridSize);
	const unsigned maxIteration=200*n+200;
	for (unsigned iteration = 0; iteration < maxIteration; ++iteration)
	{
		// sum_m a_m cos((2m+1) pi x_i) + (-1)^i E = 1/2 - x_i
		std::vector<double> matrix(n*(n+1));
		for (unsigned i = 0; i < n; ++i)
		{
			const double x=position(reference[i]);
			for (unsigned m = 0; m < K; ++m)
			{
				matrix[i*(n+1)+m]=std::cos(double(2*m+1)*pi*x);
			}
			matrix[i*(n+1)+K]=(i%2 ? -1. : 1.);
			matrix[i*(n+1)+n]=0.5-x;
		}
		// Gaussian elimination with partial pivoting
		for (unsigned column = 0; column < n; ++column)
		{
			unsigned pivot=column;
			for (unsigned row = column+1; row < n; ++row)
			{
				if(std::fabs(matrix[row*(n+1)+column])>std::fabs(matrix[pivot*(n+1)+column])) pivot=row;
			}
			if(std::fabs(matrix[pivot*(n+1)+column])<1e-300) return false;
			if(pivot!=column){
				for (unsigned k = 0; k <= n; ++k) std::swap(matrix[pivot*(n+1)+k],matrix[column*(n+1)+k]);
			}
			for (unsigned row = 0; row < n; ++row)
			{
				if(row==column) continue;
				const double factor=matrix[row*(n+1)+column]/matrix[column*(n+1)+column];
				if(factor==0.) continue;
				for (unsigned k = column; k <= n; ++k) matrix[row*(n+1)+k]-=factor*matrix[column*(n+1)+k];
			}
		}
		for (unsigned i = 0; i < n; ++i)
		{
			solution[i]=matrix[i*(n+1)+n]/matrix[i*(n+1)+i];
			if(!std::isfinite(solution[i])) return false;
		}

		unsigned worst=0;
		for (unsigned j = 0; j < gridSize; ++j)
		{
			const double x=position(j);
			double value=0.5-x;
			for (unsigned m = 0; m < K; ++m)
			{
				value-=solution[m]*std::cos(double(2*m+1)*pi*x);
			}
			error[j]=value;
			if(std::fabs(value)>std::fabs(error[worst])) worst=j;
		}

		const double levelledError=std::fabs(solution[K]);
		if(std::fabs(error[worst])<=levelledError*(1.+1e-9)+1e-15){
			weights.assign(solution.begin(),solution.begin()+K);
			if(maxError) *maxError=std::fabs(error[worst]);
			return true;
		}

		// exchange: bring the worst point in the reference, keeping the alternation of signs
		const bool worstIsPositive=error[worst]>0.;
		auto isPositive=[&error,&reference](unsigned i){ return error[reference[i]]>0.; };
		if(worst<reference.front()){
			if(isPositive(0)==worstIsPositive){
				reference.front()=worst;
			}else{
				reference.insert(reference.begin(),worst);
				reference.pop_back();
			}
		}else if(worst>reference.back()){
			if(isPositive(n-1)==worstIsPositive){
				reference.back()=worst;
			}else{
				reference.push_back(worst);
				reference.erase(reference.begin());
			}
		}else{
			unsigned i=0;
			while(i+1<n && reference[i+1]<=worst) ++i;
			if(reference[i]==worst) return false; // no progress possible
			if(isPositive(i)==worstIsPositive){
				reference[i]=worst;
			}else{
				reference[i+1]=worst;
			}
		}
	}
	return false;
}

// Expansion with K harmonics over [lowerBound, upperBound]. If the minimax fit fails, the Fourier
// weights are used and *minimaxFailed is set.
inline L1Expansion makeL1Expansion(unsigned numberOfHarmonics, L1WeightType weightType, float lowerBound, float upperBound, bool* minimaxFailed=nullptr){
	L1Expansion expansion;
	expansion.lowerBound=lowerBound;
	expansion.upperBound=upperBound;
	std::vector<double> weights;
	bool isMinimax=(weightType==L1_MINIMAX) && l1MinimaxWeights(numberOfHarmonics,weights);
	if(minimaxFailed) *minimaxFailed=(weightType==L1_MINIMAX) && !isMinimax;
	if(!isMinimax){
		weights=l1FourierWeights(numberOfHarmonics);
	}
	// constant = sum of the weights for both sets: identical values then have a mismatch of exactly zero.
	double constant=0.;
	for (size_t m = 0; m < weights.size(); ++m) constant+=weights[m];
	expansion.constant=float(constant);
	expansion.weights.assign(weights.begin(),weights.end());
	return expansion;
}

}

#endif // L1_EXPANSION_HPP
