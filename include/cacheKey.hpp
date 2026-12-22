#ifndef G2S_CACHE_KEY_HPP
#define G2S_CACHE_KEY_HPP

#include <array>
#include <cstddef>
#include <cstring>
#include "picosha2.h"

#define XXH_INLINE_ALL
#include "third_party/xxhash/xxhash.h"
#undef XXH_INLINE_ALL

namespace g2s {
namespace cache {

// The wire field has 64 bytes. The extra byte terminates even a full SHA key.
constexpr std::size_t keySize=64;
using Key=std::array<char,keySize+1>;
enum class Algorithm { SHA256, XXH3_128 };
constexpr char prefix[]="xxh3_";

inline void hex(char* dest, const unsigned char* bytes, std::size_t count){
	const char digits[]="0123456789abcdef";
	for(std::size_t i=0;i<count;++i){
		dest[2*i]=digits[bytes[i]>>4];
		dest[2*i+1]=digits[bytes[i]&15];
	}
}

inline Key contentKey(const void* data, std::size_t size, Algorithm algorithm){
	Key key{};
	if(algorithm==Algorithm::XXH3_128){
		XXH128_canonical_t digest;
		XXH128_canonicalFromHash(&digest,XXH3_128bits(data,size));
		std::memcpy(key.data(),prefix,sizeof(prefix)-1);
		hex(key.data()+sizeof(prefix)-1,digest.digest,sizeof(digest.digest));
	}else{
		const auto* bytes=static_cast<const unsigned char*>(data);
		std::array<unsigned char,32> digest;
		picosha2::hash256(bytes,bytes+size,digest.begin(),digest.end());
		hex(key.data(),digest.data(),digest.size());
	}
	return key;
}

// Check the entire field, including zero padding. Never use an uploaded name
// as a path until it matches the recomputed canonical key.
inline bool matches(const char* field, const void* data, std::size_t size){
	const bool fast=std::memcmp(field,prefix,sizeof(prefix)-1)==0;
	if(!fast){
		for(std::size_t i=0;i<keySize;++i){
			const char c=field[i];
			if(!(('0'<=c && c<='9') || ('a'<=c && c<='f'))) return false;
		}
	}
	const Key expected=contentKey(data,size,fast ? Algorithm::XXH3_128 : Algorithm::SHA256);
	return std::memcmp(field,expected.data(),keySize)==0;
}

} // namespace cache
} // namespace g2s
#endif
