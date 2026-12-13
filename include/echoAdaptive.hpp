// G2S Echo Sampling. Distributed under the GNU GPL v3 or later.
#pragma once
#include "echoDeterminism.hpp"
#include <cfloat>
#include <cmath>

#ifdef __CUDACC__
#define G2S_ADAPTIVE_HD __host__ __device__
#else
#define G2S_ADAPTIVE_HD
#endif

namespace g2s { namespace es {
struct AdaptiveStats {
    unsigned events,improved;
    unsigned long long draws;
};

// Only fixed observations can be outside the training support. Categorical
// absence is exact. For continuous data the TI range gives a lower bound,
// even when no training value lies near the observation inside that range.
struct Support {
    const unsigned* absent=nullptr;
    float low=-FLT_MAX,high=FLT_MAX;

    G2S_ADAPTIVE_HD double accumulate(double floor,unsigned cell,float value,double weight,
                                      bool categorical) const {
        if(categorical)
            return absent && (absent[cell/32] & (1u<<(cell%32))) ? floor+weight : floor;
        if(value>=low && value<=high) return floor;
        return accumulateSquared(floor,weight,value<low ? low : high,value);
    }
};

// Integer mismatch counts remove rounding at categorical threshold boundaries.
G2S_ADAPTIVE_HD inline double excess(double score,double floor,unsigned n,bool uniformCategorical) {
    if(uniformCategorical) return (round(score*n)-round(floor*n))/n;
    return score-floor;
}
} }
#undef G2S_ADAPTIVE_HD
