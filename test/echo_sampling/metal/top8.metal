// G2S Echo Sampling. GNU GPL v3 or later.
#include <metal_stdlib>
using namespace metal;

#ifndef G2S_ECHO_METAL_ABI_H
#include "EchoMetalABI.h"
#endif

struct Key {
    uint mismatches, tie, index;
};

// Same permutation as g2s::es::mix in include/echoDeterminism.hpp.
inline uint tieKey(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline Key better(Key a, Key b) {
    if (a.mismatches != b.mismatches) return a.mismatches < b.mismatches ? a : b;
    if (a.tie != b.tie) return a.tie < b.tie ? a : b;
    return a.index < b.index ? a : b;
}

// One 64-thread group for each nonempty, fully specified event. The producer
// filters each center against the feasible box on all axes before flattening.
kernel void esCategoricalTop8(constant EsBatch& batch [[buffer(0)]],
                             device const EsEvent* events [[buffer(1)]],
                             device const EsObservation* observations [[buffer(2)]],
                             device const uint* training [[buffer(3)]],
                             device const uint* candidates [[buffer(4)]],
                             device EsResult* results [[buffer(5)]],
                             uint eventId [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint groupSize [[threads_per_threadgroup]]) {
    if (eventId >= batch.events) return;
    const EsEvent e = events[eventId];
    // All lanes take the same exit before the first barrier.
    if (groupSize != esThreads || e.observationCount == 0 || e.observationCount > esMaxNeighbors ||
        e.candidateCount > esMaxCandidates || e.firstCandidate > batch.candidates ||
        e.candidateCount > batch.candidates - e.firstCandidate ||
        e.firstObservation > batch.observations ||
        e.observationCount > batch.observations - e.firstObservation ||
        batch.trainingCells > 0x7fffffffu) {
        if (lane == 0) for (uint r = 0; r < esKeep; ++r) results[eventId].index[r] = esMissing;
        return;
    }

    constexpr uint items = (esMaxCandidates + esThreads - 1) / esThreads;
    const Key empty = {esMissing, esMissing, esMissing};
    Key local[items];
    for (uint i = 0; i < items; ++i) {
        local[i] = empty;
        const uint j = lane + i * esThreads;
        if (j >= e.candidateCount) continue;
        const uint p = candidates[e.firstCandidate + j];
        if (p >= batch.trainingCells) continue;  // Also skips esMissing.
        uint score = 0;
        for (uint k = 0; k < e.observationCount; ++k) {
            const EsObservation h = observations[e.firstObservation + k];
            // Unsigned addition maps negative flattened positions out of bounds.
            const uint q = p + uint(h.offset);
            if (q >= batch.trainingCells) { score = esMissing; break; }
            score += uint(training[q] != h.category);
        }
        if (score != esMissing) local[i] = Key{score, tieKey(p ^ e.salt), p};
    }

    threadgroup Key scratch[esThreads];
    for (uint r = 0; r < esKeep; ++r) {
        Key best = empty;
        for (uint i = 0; i < items; ++i) best = better(best, local[i]);
        scratch[lane] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = esThreads / 2; stride; stride /= 2) {
            if (lane < stride) scratch[lane] = better(scratch[lane], scratch[lane + stride]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint winner = scratch[0].index;
        threadgroup_barrier(mem_flags::mem_threadgroup); // Finish reads before scratch reuse.
        if (lane == 0) results[eventId].index[r] = winner;
        for (uint i = 0; i < items; ++i)
            if (local[i].index == winner) local[i] = empty;  // Remove every copy.
    }
}
