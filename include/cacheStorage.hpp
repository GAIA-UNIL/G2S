#ifndef G2S_CACHE_STORAGE_HPP
#define G2S_CACHE_STORAGE_HPP

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
#include "typeDefine.hpp"

namespace g2s {
namespace cache {

// The server expires cache objects by access time. A hit should renew the
// object without changing the modification time or recompressing its bytes.
inline bool reusePayload(const char* path){
	struct stat info;
	if(lstat(path,&info)!=0 || !S_ISREG(info.st_mode)) return false;
	const timespec times[2]={{0,UTIME_NOW},{0,UTIME_OMIT}};
	return utimensat(AT_FDCWD,path,times,AT_SYMLINK_NOFOLLOW)==0;
}

// Called with validated, size-bounded payloads. Return 0 for a new file,
// 1 for a cache hit and -1 for an error, matching the UPLOAD protocol.
inline int storePayload(const char* path, const char* data, size_t size, bool force, bool compressed,
                        GzipOptions gzip={}){
	if(!force && reusePayload(path)) return 1;
	char temp[]="/tmp/G2S/data/.payload.XXXXXX";
	const int fd=mkstemp(temp);
	if(fd<0) return -1;

	bool ok=false;
	if(compressed){
		// Level zero keeps the gzip framing, checksum and existing cache names.
		const char* mode=gzip.level==GzipLevel::Stored ? "wb0" :
		                 gzip.level==GzipLevel::Fastest ? "wb1" : "wb";
		gzFile file=gzdopen(fd,mode);
		if(file){
			ok=!gzip.bufferBytes || gzbuffer(file,gzip.bufferBytes)==0;
			if(ok) ok=gzwrite(file,data,static_cast<unsigned>(size))==static_cast<int>(size);
			ok=gzclose(file)==Z_OK && ok;
		}else close(fd);
	}else{
		FILE* file=fdopen(fd,"wb");
		if(file){
			ok=fwrite(data,1,size,file)==size;
			ok=fclose(file)==0 && ok;
		}else close(fd);
	}

	// Publish only complete payloads. A concurrent writer may finish first.
	int result=-1;
	if(ok){
		if(force && rename(temp,path)==0) return 0;
		if(!force){
			if(link(temp,path)==0) result=0;
			else if(errno==EEXIST && reusePayload(path)) result=1;
		}
	}
	unlink(temp);
	return result;
}

} // namespace cache
} // namespace g2s
#endif
