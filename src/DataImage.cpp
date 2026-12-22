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

#include "DataImage.hpp"
#ifndef G2S_BROWSER_BUILD
#include "cacheKey.hpp"
#ifndef _WIN32
#include "cacheStorage.hpp"
#endif
#endif
#include <cerrno>
#include <sys/stat.h>
#include <vector>
#if defined(_WIN32)
  #include <io.h>
  #include <process.h>
#else
  #include <unistd.h>
#endif
#ifndef _WIN32
	#include "zlib.h"
#endif

namespace {
const size_t MaxRawPayloadSize = g2s::DataImage::MaxSerializedBytes;

#ifndef _WIN32
bool readCompressedFile(const char* filename, std::vector<char>& output){
	gzFile dataFile=gzopen(filename,"rb");
	if(!dataFile) return false;

	output.clear();
	char buffer[16384];
	bool ok=true;
	while(true){
		int bytesRead=gzread(dataFile, buffer, sizeof(buffer));
		if(bytesRead > 0){
			if(output.size()+size_t(bytesRead) > MaxRawPayloadSize){
				ok=false;
				break;
			}
			output.insert(output.end(), buffer, buffer+bytesRead);
			continue;
		}
		if(bytesRead == 0) break;
		ok=false;
		break;
	}
	gzclose(dataFile);
	return ok;
}
#endif

bool readPlainFile(const char* filename, std::vector<char>& output){
	FILE* dataFile=fopen(filename,"rb");
	if(!dataFile) return false;
	if(fseek(dataFile, 0L, SEEK_END) != 0){
		fclose(dataFile);
		return false;
	}
	long fileSize=ftell(dataFile);
	if(fileSize < 0 || size_t(fileSize) > MaxRawPayloadSize){
		fclose(dataFile);
		return false;
	}
	rewind(dataFile);
	output.resize(size_t(fileSize));
	if(!output.empty() && fread(output.data(), 1, output.size(), dataFile) != output.size()){
		fclose(dataFile);
		output.clear();
		return false;
	}
	fclose(dataFile);
	return true;
}

char* copyValidatedRaw(const std::vector<char>& data, size_t* outSize){
	if(!g2s::DataImage::validateSerializedData(data.data(), data.size())) return nullptr;
	char* ptr=(char*)malloc(data.size());
	if(!ptr) return nullptr;
	memcpy(ptr, data.data(), data.size());
	if(outSize) *outSize=data.size();
	return ptr;
}
}

#ifndef G2S_BROWSER_BUILD
bool createLink(const std::string& target, const std::string& name){
#ifndef _WIN32
	if(name==target || symlink(target.c_str(),name.c_str())==0) return true;
	// Repeated CLI job IDs and autosave names may already point to an older
	// result. Replace links only, never a regular payload.
	struct stat info;
	if(errno==EEXIST && lstat(name.c_str(),&info)==0 && S_ISLNK(info.st_mode)){
		const std::string temp=name+".tmp."+std::to_string(getpid());
		if(symlink(target.c_str(),temp.c_str())==0){
			if(rename(temp.c_str(),name.c_str())==0) return true;
			unlink(temp.c_str());
		}
	}
	fprintf(stderr,"unable to link output '%s': %s\n",name.c_str(),strerror(errno));
#endif
	return false;
}

#endif

char* loadRawData(const char * hash, size_t* outSize){
	char filename[4096];
	if(outSize) *outSize=0;
	std::vector<char> data;

	//fprintf(stderr, "look For File %s \n",hash);

	#ifndef _WIN32
	snprintf(filename,4096,"/tmp/G2S/data/%s.bgrid.gz",hash);
	if(g2s::file_exist(filename) && readCompressedFile(filename, data)){
		char* raw=copyValidatedRaw(data, outSize);
		if(raw) return raw;
	}
	#endif
	snprintf(filename,4096,"/tmp/G2S/data/%s.bgrid",hash);
	//fprintf(stderr, "%s\n",filename );
	if(g2s::file_exist(filename) && readPlainFile(filename, data)){
		char* raw=copyValidatedRaw(data, outSize);
		if(raw) return raw;
	}

	fprintf(stderr, "file not found or invalid\n");
	return nullptr;
}

#ifndef G2S_BROWSER_BUILD
char* writeRawData(char* data, bool compressed, g2s::GzipOptions gzip){
	if(!data) return nullptr;
	const size_t fullSize=*reinterpret_cast<const size_t*>(data);
	if(!g2s::DataImage::validateSerializedData(data,fullSize)) return nullptr;
	const auto key=g2s::cache::contentKey(data,fullSize,g2s::cache::Algorithm::XXH3_128);
	const std::string base=std::string("/tmp/G2S/data/")+key.data()+".bgrid";
#ifndef _WIN32
	const std::string path=base+(compressed ? ".gz" : "");
	if(g2s::cache::storePayload(path.c_str(),data,fullSize,false,compressed,gzip)<0){
		fprintf(stderr,"unable to store image '%s'\n",path.c_str());
		return nullptr;
	}
	return strdup(key.data());
#else
	FILE* file=fopen(base.c_str(),"wb");
	if(!file) return nullptr;
	const bool ok=fwrite(data,1,fullSize,file)==fullSize;
	return fclose(file)==0 && ok ? _strdup(key.data()) : nullptr;
#endif
}
#endif
