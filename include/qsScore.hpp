#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <vector>
#include "OperationMatrix.hpp"

namespace g2s {

// TI layers are reversed on the padded FFT grid. Undo the pattern translation
// on each source axis separately, before flattening (minimum can be negative).
inline unsigned qsPositionToIndex(unsigned position, const std::vector<unsigned>& src,
                                  const std::vector<unsigned>& fft, const std::vector<int>& minimum) {
    unsigned index = 0, stride = 1;
    for (size_t d = 0; d < src.size(); ++d) {
        const unsigned x = position % src[d];
        const unsigned shift = unsigned(-minimum[d]) % src[d];
        index += (fft[d] - 1 - (x + src[d] - shift) % src[d]) * stride;
        position /= src[d];
        stride *= fft[d];
    }
    return index;
}

// Only needed when a user-supplied pattern spans a full period or more.
// Offsets that alias on the TI must add their already weighted powers, rather
// than racing to overwrite a single entry in the scatter kernel.
inline void qsFoldPattern(const std::vector<unsigned>& dims,
                          const std::vector<std::vector<int>>& offsets,
                          const std::vector<std::vector<float>>& values,
                          std::vector<std::vector<int>>& folded,
                          std::vector<std::vector<float>>& sums) {
    std::map<std::vector<int>, size_t> positions;
    for (size_t j = 0; j < offsets.size(); ++j) {
        auto key = offsets[j];
        for (size_t d = 0; d < dims.size(); ++d) {
            key[d] %= int(dims[d]);
            if (key[d] < 0) key[d] += dims[d];
        }
        auto slot = positions.emplace(key, folded.size());
        if (slot.second) {
            folded.push_back(key);
            sums.push_back(values[j]);
        } else {
            auto& row = sums[slot.first->second];
            for (size_t k = 0; k < row.size(); ++k) row[k] += values[j][k];
        }
    }
}

// The overlap layer uses one P0 column per original variable. Zero support
// acquires FFT noise. With nonnegative weights any real overlap is at least
// the smallest positive weight. Also guard the float noise floor for very
// disparate weights, where tiny overlaps cannot be resolved reliably.
inline float qsSupportFloor(OperationMatrix& cross, const std::vector<std::vector<float>>& pattern) {
    float smallest = INFINITY, total = 0.f;
    for (unsigned j = 0; j < cross.getNumberOfVariable(); ++j) {
        if (!cross.needVariableAlongB(j)) continue;
        for (const auto& row : pattern) {
            if (row[j] > 0) smallest = std::min(smallest, row[j]);
            total += std::abs(row[j]);
        }
    }
    return std::max(.5f * smallest, 16.f * std::numeric_limits<float>::epsilon() * total);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline float qsCrossScore(float raw, float overlap, unsigned volume, float floor) {
    // Both unnormalised inverse transforms carry N. Forming (N*W)^4 in
    // float can overflow, and would bias comparisons across TIs by N^-3.
    const double w = double(overlap) / volume;
    if (!(w > floor) || !std::isfinite(w) || !std::isfinite(raw)) return -INFINITY;
    const double w2 = w*w;
    const float score = float(-std::abs(double(raw) / volume) / (w2*w2));
    return std::isfinite(score) ? score : -INFINITY;
}

} // namespace g2s
