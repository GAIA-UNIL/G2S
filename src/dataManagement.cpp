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

#include "dataManagement.hpp"
#include "cacheKey.hpp"
#include "cacheStorage.hpp"
#include "jobReporting.hpp"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <unistd.h>
#include <vector>

inline bool fileExist (char* name);

namespace {
const size_t HashSize = g2s::cache::keySize;
const size_t MaxPayloadSize = g2s::DataImage::MaxSerializedBytes;

bool copySafeDataName(char* output, const char* data, size_t size){
	if(!output || !data || size < HashSize) return false;

	size_t nameSize=0;
	while(nameSize < HashSize && data[nameSize] != '\0') nameSize++;
	if(nameSize == 0) return false;

	for(size_t i = 0; i < nameSize; ++i){
		unsigned char c=static_cast<unsigned char>(data[i]);
		if(!std::isalnum(c) && c != '_' && c != '-' && c != '.') return false;
	}
	for(size_t i = nameSize; i < HashSize; ++i){
		if(data[i] != '\0') return false;
	}
	memcpy(output, data, nameSize);
	output[nameSize]='\0';
	return true;
}

bool readCompressedFile(const char* filename, std::vector<char>& output, size_t maxSize){
	gzFile dataFile=gzopen(filename,"rb");
	if(!dataFile) return false;

	output.clear();
	char buffer[16384];
	bool ok=true;
	while(true){
		int bytesRead=gzread(dataFile, buffer, sizeof(buffer));
		if(bytesRead > 0){
			if(output.size()+size_t(bytesRead) > maxSize){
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

bool readPlainFile(const char* filename, std::vector<char>& output, size_t maxSize){
	FILE* dataFile=fopen(filename,"rb");
	if(!dataFile) return false;
	if(fseek(dataFile, 0L, SEEK_END) != 0){
		fclose(dataFile);
		return false;
	}
	long fileSize=ftell(dataFile);
	if(fileSize < 0 || size_t(fileSize) > maxSize){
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

zmq::message_t makeReply(const std::vector<char>& data){
	zmq::message_t reply(data.size());
	if(!data.empty()) memcpy(reply.data(), data.data(), data.size());
	return reply;
}

bool readNamedPayload(const char* hash, const char* extension, bool compressed, std::vector<char>& data, size_t maxSize){
	char filename[4096];
	snprintf(filename,4096,"/tmp/G2S/data/%s.%s%s",hash,extension,compressed ? ".gz" : "");
	if(!fileExist(filename)) return false;
	return compressed ? readCompressedFile(filename, data, maxSize) : readPlainFile(filename, data, maxSize);
}

bool readStructuredTextArtifact(const char* name, std::vector<char>& data, size_t maxSize){
	if(!name) return false;
	unsigned jobId=0;
	char suffix[64]={0};
	char filename[4096]={0};

	if(sscanf(name, "warning_%u%63s", &jobId, suffix)==1){
		snprintf(filename,sizeof(filename),"%s",g2s::reporting::warningPath(jobId).c_str());
		return readPlainFile(filename, data, maxSize);
	}
	if(sscanf(name, "error_%u%63s", &jobId, suffix)==1){
		snprintf(filename,sizeof(filename),"%s",g2s::reporting::errorPath(jobId).c_str());
		return readPlainFile(filename, data, maxSize);
	}
	if(sscanf(name, "progress_%u%63s", &jobId, suffix)==1){
		snprintf(filename,sizeof(filename),"%s",g2s::reporting::progressPath(jobId).c_str());
		return readPlainFile(filename, data, maxSize);
	}
	if(sscanf(name, "meta_%u%63s", &jobId, suffix)==1){
		snprintf(filename,sizeof(filename),"%s",g2s::reporting::metaPath(jobId).c_str());
		return readPlainFile(filename, data, maxSize);
	}
	if(sscanf(name, "log_%u%63s", &jobId, suffix)==1){
		snprintf(filename,sizeof(filename),"%s",g2s::reporting::logPath(jobId).c_str());
		return readPlainFile(filename, data, maxSize);
	}
	return false;
}

int structuredTextArtifactPresent(const char* name){
	if(!name) return 0;
	unsigned jobId=0;
	char suffix[64]={0};
	if(sscanf(name, "warning_%u%63s", &jobId, suffix)==1){
		return access(g2s::reporting::warningPath(jobId).c_str(), F_OK)==0 ? 3 : 0;
	}
	if(sscanf(name, "error_%u%63s", &jobId, suffix)==1){
		return access(g2s::reporting::errorPath(jobId).c_str(), F_OK)==0 ? 3 : 0;
	}
	if(sscanf(name, "progress_%u%63s", &jobId, suffix)==1){
		return access(g2s::reporting::progressPath(jobId).c_str(), F_OK)==0 ? 3 : 0;
	}
	if(sscanf(name, "meta_%u%63s", &jobId, suffix)==1){
		return access(g2s::reporting::metaPath(jobId).c_str(), F_OK)==0 ? 3 : 0;
	}
	if(sscanf(name, "log_%u%63s", &jobId, suffix)==1){
		return access(g2s::reporting::logPath(jobId).c_str(), F_OK)==0 ? 3 : 0;
	}
	return 0;
}
}

inline bool fileExist (char* name) {
    if (FILE *file = fopen(name, "r")) {
        fclose(file);
        return true;
    } else {
        return false;
    }   
}


int storeData(char* data, size_t sizeBuffer, bool force, bool compressed=true){
	if(!data || sizeBuffer<HashSize+sizeof(size_t)) return -1;
	const char* payload=data+HashSize;
	const size_t size=sizeBuffer-HashSize;
	if(!g2s::DataImage::validateSerializedData(payload, size)) return -1;
	if(!g2s::cache::matches(data,payload,size)) return -1;
	char filename[4096];
	snprintf(filename,sizeof(filename),"/tmp/G2S/data/%.*s.bgrid%s",int(HashSize),data,compressed ? ".gz" : "");
	return g2s::cache::storePayload(filename,payload,size,force,compressed);
}

zmq::message_t sendData( char* dataName){
	
	char hash[65]={0};
	if(!copySafeDataName(hash, dataName, HashSize)) return zmq::message_t(0);
	std::vector<char> buffer;

	//fprintf(stderr, "look For File %s \n",hash);

	if(readNamedPayload(hash, "bgrid", true, buffer, MaxPayloadSize) &&
		g2s::DataImage::validateSerializedData(buffer.data(), buffer.size())){
		return makeReply(buffer);
	}
	if(readNamedPayload(hash, "bgrid", false, buffer, MaxPayloadSize) &&
		g2s::DataImage::validateSerializedData(buffer.data(), buffer.size())){
		return makeReply(buffer);
	}

	fprintf(stderr, "file not found or invalid\n");
	return zmq::message_t(0);
}

int storeJson(char* data, size_t sizeBuffer, bool force, bool compressed=true){
	if(!data || sizeBuffer<=HashSize || sizeBuffer-HashSize>MaxPayloadSize) return -1;
	const char* payload=data+HashSize;
	const size_t size=sizeBuffer-HashSize;
	if(!g2s::cache::matches(data,payload,size)) return -1;
	char filename[4096];
	snprintf(filename,sizeof(filename),"/tmp/G2S/data/%.*s.json%s",int(HashSize),data,compressed ? ".gz" : "");
	return g2s::cache::storePayload(filename,payload,size,force,compressed);
}

zmq::message_t sendJson( char* dataName){
	
	char hash[65]={0};
	if(!copySafeDataName(hash, dataName, HashSize)) return zmq::message_t(0);
	std::vector<char> buffer;

	//fprintf(stderr, "look For File %s \n",hash);

	if(readNamedPayload(hash, "json", true, buffer, MaxPayloadSize)) return makeReply(buffer);
	if(readNamedPayload(hash, "json", false, buffer, MaxPayloadSize)) return makeReply(buffer);
	fprintf(stderr, "file not found or invalid\n");
	return zmq::message_t(0);
}


zmq::message_t sendText( char* dataName){
	
	char hash[65]={0};
	if(!copySafeDataName(hash, dataName, HashSize)) return zmq::message_t(0);
	std::vector<char> buffer;

	//fprintf(stderr, "look For File %s \n",hash);

	if(readStructuredTextArtifact(hash, buffer, MaxPayloadSize)) return makeReply(buffer);
	if(readNamedPayload(hash, "txt", true, buffer, MaxPayloadSize)) return makeReply(buffer);
	if(readNamedPayload(hash, "txt", false, buffer, MaxPayloadSize)) return makeReply(buffer);
	fprintf(stderr, "file not found or invalid\n");
	return zmq::message_t(0);
}

int dataIsPresent(char* dataName){
	char hash[65]={0};
	if(!copySafeDataName(hash, dataName, HashSize)) return 0;
	int isPresent=0;
	char filename[4096];
	snprintf(filename,4096,"/tmp/G2S/data/%s.bgrid.gz",hash);
	if(fileExist(filename)) isPresent=1;
	snprintf(filename,4096,"/tmp/G2S/data/%s.bgrid",hash);
	if(fileExist(filename)) isPresent=1;
	snprintf(filename,4096,"/tmp/G2S/data/%s.json.gz",hash);
	if(fileExist(filename)) isPresent=2;
	snprintf(filename,4096,"/tmp/G2S/data/%s.json",hash);
	if(fileExist(filename)) isPresent=2;
	isPresent=std::max(isPresent, structuredTextArtifactPresent(hash));
	snprintf(filename,4096,"/tmp/G2S/data/%s.txt.gz",hash);
	if(fileExist(filename)) isPresent=3;
	snprintf(filename,4096,"/tmp/G2S/data/%s.txt",hash);
	if(fileExist(filename)) isPresent=3;
	return isPresent;
}
