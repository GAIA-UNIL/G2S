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

#ifndef TYPE_DEFINE_HPP
#define TYPE_DEFINE_HPP

namespace g2s {
enum class GzipLevel { Default, Fastest, Stored };

struct GzipOptions {
	GzipLevel level;
	unsigned bufferBytes; // Zero keeps zlib's default buffer.

	constexpr GzipOptions(GzipLevel level=GzipLevel::Default, unsigned bufferBytes=0)
		: level(level), bufferBytes(bufferBytes) {}
};
}


#include <cmath>

// How one neighbor value v (with its kernel weight w) is turned into one channel that is
// cross-correlated with the matching training-image channel:
//   P0 -> w          P1 -> w*v          P2 -> w*v*v            (L2 and categorical decompositions)
//   Cos -> w*cos(angularFrequency*(clamp(v)-lowerBound))        (L1 cosine expansion)
//   Sin -> w*sin(angularFrequency*(clamp(v)-lowerBound))
// The same object converts the training image (with w=1), so both sides always share the
// same normalisation. It behaves as the former plain enum: conversionType::P0, switch(...), ...
struct conversionType{
	enum Kind{
		MinMinus1=-1,
		P0,
		P1,
		P2,
		Cos,
		Sin,
		MaxPlus1
	};

	Kind kind;
	// only used by Cos and Sin
	float lowerBound;
	float upperBound;
	float angularFrequency;

	conversionType(Kind k=P0, float lower=0.f, float upper=1.f, float omega=0.f):
		kind(k), lowerBound(lower), upperBound(upper), angularFrequency(omega){}

	operator Kind() const { return kind; }

	// false for the two sentinels, which produce no channel
	inline bool isChannel() const { return kind>MinMinus1 && kind<MaxPlus1; }

	inline float phase(float value) const {
		// values outside the normalisation range are clamped to it
		const float clamped=(value<lowerBound ? lowerBound : (value>upperBound ? upperBound : value));
		return angularFrequency*(clamped-lowerBound);
	}

	// w and v must not be NaN
	inline float apply(float weight, float value) const {
		switch(kind){
			case P0: return weight*1.f;
			case P1: return weight*value;
			case P2: return weight*value*value;
			case Cos: return weight*std::cos(phase(value));
			case Sin: return weight*std::sin(phase(value));
			default: return 0.f;
		}
	}
};

#endif // TYPE_DEFINE_HPP
