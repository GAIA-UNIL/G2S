#pragma once

#include <climits>
#include <cmath>

#ifdef __CUDACC__
#define G2S_QS_HD __host__ __device__
#else
#define G2S_QS_HD
#endif

namespace g2s {
namespace cuda_selection {

// Every stage uses the same strict order. The integer finalizer is a permutation
// of the index and only affects exact ties, never near-equal FFT scores.
struct QsCandidate {
	float score;
	unsigned index;

	G2S_QS_HD unsigned tie(unsigned seed) const {
		unsigned x = index ^ seed;
		x = (x ^ (x >> 16)) * 0x7feb352du;
		x = (x ^ (x >> 15)) * 0x846ca68bu;
		return x ^ (x >> 16);
	}
	G2S_QS_HD bool better(const QsCandidate& other, unsigned seed) const {
		return score > other.score || (score == other.score && tie(seed) > other.tie(seed));
	}
};

template<unsigned K>
struct Best {
	QsCandidate entries[K];

	G2S_QS_HD void clear() {
		#pragma unroll
		for (unsigned j = 0; j < K; ++j) entries[j] = {-INFINITY, UINT_MAX};
	}
	G2S_QS_HD void insert(QsCandidate x, unsigned seed) {
		if (!std::isfinite(x.score)) return;
		#pragma unroll
		for (unsigned j = 0; j < K; ++j) {
			if (x.better(entries[j], seed)) {
				const QsCandidate displaced = entries[j];
				entries[j] = x;
				x = displaced;
			}
		}
	}
};

template<unsigned K>
struct MergeBest {
	unsigned seed;
	G2S_QS_HD Best<K> operator()(Best<K> a, const Best<K>& b) const {
		#pragma unroll
		for (unsigned j = 0; j < K; ++j) a.insert(b.entries[j], seed);
		return a;
	}
};

} // namespace cuda_selection
} // namespace g2s

#undef G2S_QS_HD
