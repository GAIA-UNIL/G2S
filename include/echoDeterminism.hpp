// G2S Echo Sampling. Distributed under the GNU GPL v3 or later.
#ifndef G2S_ECHO_DETERMINISM_HPP
#define G2S_ECHO_DETERMINISM_HPP

#include <climits>
#include <cstdint>

#ifdef __CUDACC__
#define G2S_ES_HD __host__ __device__
#else
#define G2S_ES_HD
#endif

namespace g2s { namespace es {
static_assert(UINT_MAX==0xffffffffU,"ES requires 32-bit unsigned integers");

// Retain the native per-cell mt19937 streams and the original tie permutation.
G2S_ES_HD inline unsigned mix(unsigned x) {
    x^=x>>16; x*=0x7feb352dU; x^=x>>15; x*=0x846ca68bU; x^=x>>16;
    return x;
}

G2S_ES_HD inline unsigned cellSeed(unsigned seed,unsigned cell) {
    return mix(seed^mix(cell));
}

// Only compare valid candidates. For finite scores this order gives the
// same winner for every grouping of the CUDA reduction and CPU insertion.
template<class Score>
G2S_ES_HD inline bool before(Score a,unsigned tieA,unsigned indexA,
                             Score b,unsigned tieB,unsigned indexB) {
    if(a!=b) return a<b;
    return tieA!=tieB ? tieA<tieB : indexA<indexB;
}

// Visit neighbours in order, rounding the multiply before the addition.
// The ES build disables contraction on both host and device.
G2S_ES_HD inline double accumulateSquared(double score,double weight,float value,float observed) {
    const double delta=double(value)-double(observed);
    return score+weight*(delta*delta);
}

// The draw and k are both float in native ES. Keep their product in float.
G2S_ES_HD inline unsigned selectedRank(float draw,float k,unsigned count) {
    const unsigned rank=unsigned(draw*k);
    return rank<count ? rank : count-1;
}

// Philox4x32-10 with one counter per cell, proposal, coordinate and
// rejection attempt. Stream 0 is adaptive, stream 1 is ordinary CUDA
// exploration. Neither advances the host mt19937 selection stream.
G2S_ES_HD inline unsigned philoxWord(unsigned seed,unsigned stream,unsigned cell,
                                    unsigned proposal,unsigned axis,unsigned attempt) {
    unsigned a=cell,b=proposal,c=axis,d=attempt;
    unsigned k0=seed,k1=stream;
    for(unsigned round=0;round<10;++round) {
        const std::uint64_t p0=std::uint64_t(0xd2511f53U)*a;
        const std::uint64_t p1=std::uint64_t(0xcd9e8d57U)*c;
        a=unsigned(p1>>32)^b^k0;
        b=unsigned(p1);
        c=unsigned(p0>>32)^d^k1;
        d=unsigned(p0);
        k0+=0x9e3779b9U;
        k1+=0xbb67ae85U;
    }
    return a;
}

// Multiply-high with rejection keeps [0,bound) uniform for arbitrary box sizes.
G2S_ES_HD inline unsigned philoxDraw(unsigned seed,unsigned stream,unsigned cell,
                                    unsigned proposal,unsigned axis,unsigned bound) {
    if(bound<=1) return 0;
    for(unsigned attempt=0;;++attempt) {
        const std::uint64_t product=std::uint64_t(philoxWord(seed,stream,cell,proposal,axis,attempt))*bound;
        const unsigned low=unsigned(product);
        if(low>=bound || low>=(-bound)%bound) return unsigned(product>>32);
    }
}

G2S_ES_HD inline unsigned adaptiveDraw(unsigned seed,unsigned cell,unsigned proposal,
                                       unsigned axis,unsigned bound) {
    return philoxDraw(seed,0,cell,proposal,axis,bound);
}
} } // namespace g2s::es

#undef G2S_ES_HD
#endif
