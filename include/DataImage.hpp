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

#ifndef DATA_IMAGE_HPP
#define DATA_IMAGE_HPP

#include <array>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <cstring>
#include <limits>
#include <new>
#include <vector>
#include "utils.hpp"
#include "typeDefine.hpp"
#include "l1Expansion.hpp"
#include "OperationMatrix.hpp"

char* loadRawData(const char * hash, size_t* outSize=nullptr);
char* writeRawData(char* data, bool compressed=false, g2s::GzipOptions gzip={});
bool createLink(const std::string& target, const std::string& name);

namespace g2s{

inline bool isSafeDataImageName(const std::string &filename){
	if(filename.empty()) return false;
	for (size_t i = 0; i < filename.size(); ++i)
	{
		const unsigned char c=static_cast<unsigned char>(filename[i]);
		if(!(std::isalnum(c) || c=='_' || c=='.' || c=='-')) return false;
	}
	return true;
}

class DataImage{
	public:
	enum VariableType{
		Continuous,
		Categorical
	};

	enum EncodingType{
		Float,
		Integer,
		UInteger
	};

	public:
	float* _data=nullptr;
	std::vector<unsigned> _dims;
	unsigned _nbVariable;
	std::vector<VariableType> _types;
	EncodingType _encodingType=EncodingType::Float;

	static const size_t MaxSerializedBytes = size_t(1) << 30;
	static const unsigned MaxDimensions = 16;
	static const unsigned MaxVariables = 4096;

	inline DataImage()
	{
		_nbVariable=0;
		_data=nullptr;
	}

	inline bool isEmpty(){
		return _types.size()==0;
	}

	inline DataImage(unsigned nbDim,unsigned sizes[],unsigned nbVariable)
	{
		_nbVariable=nbVariable;
		unsigned arraySize=nbVariable;
		for (unsigned int i = 0; i < nbDim; ++i)
		{
			_dims.push_back(sizes[i]);
			arraySize*=sizes[i];
		}
		_data=(float*)malloc(sizeof(float)*arraySize);
		memset(_data,0,sizeof(float)*arraySize);
		_types.resize(nbVariable,VariableType::Continuous);
	}

	static DataImage createFromFile(std::string filename)
	{
		size_t rawSize=0;
		char *raw=loadRawData((const char *) filename.c_str(), &rawSize);
		if(!raw) return DataImage();
		DataImage toReturn(raw, rawSize);
		free(raw);
		return toReturn; 
	}

	/*inline DataImage(const DataImage& o){
		_dims=o._dims;
		_nbVariable=o._nbVariable;
		_data=(float*)malloc(sizeof(float)*dataSize());
		memcpy(_data,o._data,sizeof(float)*dataSize());

		fprintf(stderr, "%s\n", "use copy constructor");
	}*/

	inline DataImage(DataImage&& o)
	{
		_dims=o._dims;
		_nbVariable=o._nbVariable;
		_types=o._types;
		_data=o._data;
		o._data=nullptr;
		o._nbVariable=0;
		o._dims.clear();
		//fprintf(stderr, "%s\n", "use  move constructor ");
	}

	/*DataImage& operator=(const DataImage& other)
    {
    	*this=std::move(other);
        return *this;
    }*/
	
	/**
	raw:
		- full size (full size included)
		- number of dim
		- size of each dim
		- number of variable
		- type of variable
		- data
	**/

	char* serialize(){

		size_t fullSize=sizeof(fullSize)+sizeof(unsigned)*(1+_dims.size()+1+_types.size()+1)+dataSize()*sizeof(float);
		char* raw=(char*)malloc(fullSize);
		if(!raw) throw std::bad_alloc();
		size_t index=0;
		*((size_t*)(raw+4*index))=fullSize;
		index+=sizeof(fullSize)/4;
		*((unsigned*)(raw+4*index))=_dims.size();
		index++;
		for (size_t i = 0; i < _dims.size(); ++i)
		{
			*((unsigned*)(raw+4*index))=_dims[i];
			index++;
		}
		*((unsigned*)(raw+4*index))=_types.size();
		index++;
		for (size_t i = 0; i < _types.size(); ++i)
		{
			*((VariableType*)(raw+4*index))=_types[i];
			index++;
		}
		*((EncodingType*)(raw+4*index))=_encodingType;
		index++;
		memcpy(raw+4*index,_data,fullSize-4*index);

		return raw;

	}

	static inline bool validateSerializedData(const char* raw, size_t rawSize){
		if(!raw || rawSize < sizeof(size_t)+sizeof(unsigned)*3 || rawSize > MaxSerializedBytes) return false;

		size_t index=0;
		size_t fullSize=0;
		memcpy(&fullSize, raw+4*index, sizeof(fullSize));
		if(fullSize != rawSize || fullSize < sizeof(size_t)+sizeof(unsigned)*3 || fullSize > MaxSerializedBytes) return false;
		index+=sizeof(fullSize)/4;

		if(4*index+sizeof(unsigned) > rawSize) return false;
		unsigned nbDim=0;
		memcpy(&nbDim, raw+4*index, sizeof(nbDim));
		if(nbDim == 0 || nbDim > MaxDimensions) return false;
		index++;

		size_t cellCount=1;
		for (unsigned i = 0; i < nbDim; ++i)
		{
			if(4*index+sizeof(unsigned) > rawSize) return false;
			unsigned dim=0;
			memcpy(&dim, raw+4*index, sizeof(dim));
			if(dim == 0 || cellCount > std::numeric_limits<size_t>::max() / dim) return false;
			cellCount*=dim;
			index++;
		}

		if(4*index+sizeof(unsigned) > rawSize) return false;
		unsigned nbVariable=0;
		memcpy(&nbVariable, raw+4*index, sizeof(nbVariable));
		if(nbVariable == 0 || nbVariable > MaxVariables) return false;
		if(cellCount > std::numeric_limits<size_t>::max() / nbVariable) return false;
		cellCount*=nbVariable;
		index++;

		for (unsigned i = 0; i < nbVariable; ++i)
		{
			if(4*index+sizeof(VariableType) > rawSize) return false;
			VariableType type;
			memcpy(&type, raw+4*index, sizeof(type));
			if(type != Continuous && type != Categorical) return false;
			index++;
		}

		if(4*index+sizeof(EncodingType) > rawSize) return false;
		EncodingType encodingType;
		memcpy(&encodingType, raw+4*index, sizeof(encodingType));
		if(encodingType != Float && encodingType != Integer && encodingType != UInteger) return false;
		index++;

		if(cellCount > MaxSerializedBytes / sizeof(float)) return false;
		size_t expectedDataBytes=cellCount*sizeof(float);
		return 4*index <= rawSize && expectedDataBytes == rawSize-4*index;
	}

	inline DataImage(char* raw, size_t rawSize){
		if(!validateSerializedData(raw, rawSize)){
			_nbVariable=0;
			_data=nullptr;
			return;
		}
		size_t index=0;
		size_t fullSize=*((size_t*)(raw+4*index));
		index+=sizeof(fullSize)/4;
		_dims.resize(*((unsigned*)(raw+4*index)));
		index++;
		for (size_t i = 0; i < _dims.size(); ++i)
		{
			_dims[i]=*((unsigned*)(raw+4*index));
			index++;
		}
		_types.resize(*((unsigned*)(raw+4*index)));
		index++;
		for (size_t i = 0; i < _types.size(); ++i)
		{
			_types[i]=*((VariableType*)(raw+4*index));
			index++;
		}
		_nbVariable=_types.size();
		_encodingType=*((EncodingType*)(raw+4*index));
		index++;
		_data=(float*)malloc(fullSize-4*index);
		memcpy(_data,raw+4*index,fullSize-4*index);
		
	}

	inline DataImage(char* raw) : DataImage(raw, raw ? *((size_t*)raw) : 0) {}

	inline DataImage& operator=(DataImage&& o)
	{
		_dims=o._dims;
		_nbVariable=o._nbVariable;
		_data=o._data;
		_types=o._types;
		o._data=nullptr;
		o._nbVariable=0;
		o._dims.clear();
		o._types.clear();
		return *this;
	}

	inline DataImage* ptr(){
		return this;
	}

	inline ~DataImage(){
		if(_data)free(_data);
		_data=nullptr;		
	}

	inline bool write(const std::string& filename, bool compressed=true, const std::string& alias="",
	                  GzipOptions gzip={}){
		if(!isSafeDataImageName(filename)){
			fprintf(stderr, "invalid DataImage name '%s': use only letters, digits, '_', '.', or '-'\n",filename.c_str());
			return false;
		}
#ifdef G2S_BROWSER_BUILD
		// MEMFS is private to the Web Worker. Write an uncompressed temporary
		// bgrid so repeated jobs can remove it instead of retaining hashed copies.
		(void)compressed;
		(void)alias;
		(void)gzip;
		char* raw=serialize();
		const size_t fullSize=*reinterpret_cast<size_t*>(raw);
		char fullFilename[2048];
		snprintf(fullFilename,sizeof(fullFilename),"/tmp/G2S/data/%s.bgrid",filename.c_str());
		FILE* output=fopen(fullFilename,"wb");
		bool ok=false;
		if(output){
			ok=fwrite(raw,1,fullSize,output)==fullSize;
			ok=fclose(output)==0 && ok;
		}else{
			fprintf(stderr,"unable to write DataImage '%s'\n",fullFilename);
		}
		free(raw);
		return ok;
#else
		char* raw=serialize();
		char* outputName=writeRawData(raw,compressed,gzip);
		free(raw);
		if(!outputName) return false;
		const std::string suffix=compressed ? ".bgrid.gz" : ".bgrid";
		const std::string target=std::string("/tmp/G2S/data/")+outputName+suffix;
		free(outputName);
		if(!createLink(target, "/tmp/G2S/data/"+filename+suffix)) return false;
		if(!alias.empty() && alias!=filename){
			if(isSafeDataImageName(alias)) return createLink(target, "/tmp/G2S/data/"+alias+suffix);
			fprintf(stderr, "invalid DataImage alias '%s'\n",alias.c_str());
			return false;
		}
		return true;
#endif
	}

	inline DataImage emptyCopy(bool singleVariableOnly=false){
		return DataImage(_dims.size(),_dims.data(),( singleVariableOnly ? 1 : _nbVariable));
	}

	inline void setEncoding(EncodingType enc){
		_encodingType=enc;
	}

	inline unsigned dataSize(){
		unsigned result= _nbVariable;
		for (size_t i = 0; i < _dims.size(); ++i)
		{
			result*=_dims[i];
		}
		return result;
	}

	// Non-circular lookup. Decode a valid centre once, for lags bounded by
	// reach. Coordinates are in image order (first axis varies fastest).
	using AxisSizes=std::array<unsigned,MaxDimensions>;
	struct DeltaOrigin {
		AxisSizes coordinates;
		unsigned cell;
		bool interior;
	};
	DeltaOrigin deltaOrigin(unsigned cell,const AxisSizes& reach) const {
		DeltaOrigin origin{{},cell,true};
		for(size_t d=0;d<_dims.size();++d) {
			const unsigned size=_dims[d];
			const unsigned x=cell%size;
			cell/=size;
			origin.coordinates[d]=x;
			origin.interior &= x>=reach[d] && size-x>reach[d];
		}
		return origin;
	}

	// h contains one signed component per image axis. A rejected neighbour
	// leaves location untouched. Circular callers use the wrapping overload.
	bool indexWithDelta(unsigned& location,const DeltaOrigin& c,const int* h) const {
		if(!c.interior) {
			for(size_t d=0;d<_dims.size();++d)
				if(c.coordinates[d]+unsigned(h[d])>=_dims[d]) return false;
		}
		// Unsigned arithmetic handles negative displacements modulo the index
		// range. For a valid neighbour the sum is its exact in-grid cell index.
		unsigned delta=0;
		for(size_t d=_dims.size();d-- > 0;) delta=delta*_dims[d]+unsigned(h[d]);
		location=c.cell+delta;
		return true;
	}

	inline bool indexWithDelta(unsigned &location, unsigned position, const std::vector<int> &deltaVect, int* externalMemory=nullptr){
		unsigned finalValue=0;

		bool isOk=true;
		int *val=nullptr;
		if(!externalMemory){
			val=new int[_dims.size()];
		}else{
			val=externalMemory;
		}

		for (size_t i = 0; i < _dims.size(); ++i)
		{
			finalValue*=_dims[i];
			val[i]=position%_dims[i]+deltaVect[i];
			isOk &= (val[i]>=0) && (val[i] < int(_dims[i]));
			const int dim=int(_dims[i]);
			val[i] = ((val[i] % dim) + dim) % dim;
			position/=_dims[i];
		}

		for (int i = int(_dims.size()-1); i >= 0; i--)
		{
			finalValue*=_dims[i];
			finalValue+=val[i];
		}

		location=finalValue;
		if(!externalMemory){
			delete[] val;
		}

		return isOk;
	}

	inline bool indexWithDelta(unsigned &location, unsigned position, const std::vector<int> &deltaVect, std::vector<int> combi){
		unsigned finalValue=0;

		bool isOk=true;

		std::vector<int> val(_dims.size());
		int deltaVectoridx=0;
		for (size_t i = 0; i < _dims.size(); ++i)
		{
			finalValue*=_dims[i];
			val[i]=position%_dims[i]+( combi[i] ? deltaVect[deltaVectoridx++] : 0);
			isOk &= (val[i]>=0) && (val[i] < int(_dims[i]));
			const int dim=int(_dims[i]);
			val[i] = ((val[i] % dim) + dim) % dim;
			position/=_dims[i];
		}

		for (int i = int(_dims.size()-1); i >= 0; i--)
		{
			finalValue*=_dims[i];
			finalValue+=val[i];
		}

		location=finalValue;

		return isOk;
	}

	inline DataImage convertLastDimInVariable(){
		DataImage result(_dims.size()-1,_dims.data(),_dims.back());
		unsigned newVariableSize=_dims.back();
		unsigned newDataSizeProLayer=dataSize()/newVariableSize;
		for (unsigned int i = 0; i < dataSize(); ++i)
		{
			result._data[(i%newDataSizeProLayer)*newVariableSize+i/newDataSizeProLayer]=_data[i];
		}
		return result;
	}

	inline void convertFirstDimInVariable(){
		_nbVariable=_dims.front();
		_dims.erase(_dims.begin());
		_types=std::vector<VariableType>(_nbVariable, _types[0]);
	}


	inline DataImage flipDataDimensions(){
		DataImage result(_dims.size(),_dims.data(),_dims.back());
		for (unsigned int i = 0; i < dataSize(); ++i)
		{
			result._data[i]=_data[flippedCoordinates(i)];
		}
		return result;
	}

	static inline DataImage genearteKernel(std::vector<g2s::KernelType> kernelsTypeForGeneration,std::vector<unsigned> maxSize, std::vector<float> variableWeight, std::vector<float> alphas){

		constexpr double pi=3.14159265358979323846;
		DataImage kernel(maxSize.size(), maxSize.data(), variableWeight.size());
		
		for (size_t j = 0; j < variableWeight.size(); ++j)
		{
			switch(kernelsTypeForGeneration[j]) {
				case  UNIFORM:
					for (unsigned int i = 0; i < kernel.dataSize()/kernel._nbVariable; ++i)
					{
						kernel._data[i*kernel._nbVariable+j]=variableWeight[j];
					}
					break;
				case  EXPONENTIAL:
					for (unsigned int i = 0; i < kernel.dataSize()/kernel._nbVariable; ++i)
					{
						float dist=sqrt(kernel.distance2ToCenter(i));
						kernel._data[i*kernel._nbVariable+j]=exp(-alphas[j]*dist);
					}
					break;
				case  GAUSSIAN:
					for (unsigned int i = 0; i < kernel.dataSize()/kernel._nbVariable; ++i)
					{
						float dist2=kernel.distance2ToCenter(i)*alphas[j]*alphas[j];
						kernel._data[i*kernel._nbVariable+j]=1/sqrt(2*pi)*exp(-dist2/2.f);
					}
					break;
						
				case TRIANGULAR :
				case EPANECHNIKOV :
				case QUARTIC :
				case TRIWEIGHT :
				case TRICUBE :
				case COSINE :
				case LOGISTIC :
				case SIGMOID :
				case SILVERMAN :
					break;
			}
		}
		/*
	enum KernelType{
		UNIFORM,
		TRIANGULAR,
		EXPONENTIAL,
		EPANECHNIKOV,
		QUARTIC,
		TRIWEIGHT,
		TRICUBE,
		GAUSSIAN,
		COSINE,
		LOGISTIC,
		SIGMOID,
		SILVERMAN
	};
	*/
		return kernel;
	};

	static inline DataImage offsetKernel4categories(DataImage &currentKernel, std::vector<unsigned> factor, bool needXMeasurement=false){

		unsigned cumulated=0;
		for (size_t i = 0; i < factor.size(); ++i)
		{
			cumulated+=factor[i]+( (factor[i]>1) && needXMeasurement );
		}


		DataImage kernel=DataImage(currentKernel._dims.size(),currentKernel._dims.data(),cumulated);
		
		unsigned currentPosition=0;
		for (size_t i = 0; i < factor.size(); ++i)
		{
			for (unsigned int j = 0; j < factor[i]+((factor[i]>1) && needXMeasurement); ++j)
			{
				for (unsigned int k = 0; k < currentKernel.dataSize()/currentKernel._nbVariable; ++k)
				{
					kernel._data[k*kernel._nbVariable+currentPosition]=currentKernel._data[k*currentKernel._nbVariable+(i%currentKernel._nbVariable)];
				}
				currentPosition++;
			}

		}
		
		return kernel;
	};

	public:
		float distance2ToCenter(unsigned index){
			std::vector<int> dists(_dims.size());
			int val=index;
			for (size_t i = 0; i < _dims.size(); ++i)
			{
				dists[i]=abs(int(val%_dims[i])-(int(_dims[i])-1)/2);
				val/=_dims[i];
			}

			float value=0.f;
			for (size_t i = 0; i < _dims.size(); ++i)
			{
				value+=dists[i]*dists[i];
			}
			return value;
		}

		// l1Expansions: one entry per variable, the continuous variables with an active expansion are
		// compared with the L1 cosine expansion instead of L2 (see l1Expansion.hpp)
		std::vector<std::vector<g2s::DataImage> > convertInput4Xcorr( std::vector<unsigned> fftSize, bool needCrossMeasurement, std::vector<std::vector<float> > categoriesValues,
				const std::vector<g2s::L1Expansion> &l1Expansions=std::vector<g2s::L1Expansion>()){
			std::vector<std::vector<g2s::DataImage> > output;
			unsigned categoriesValuesIndex=0;
			for (unsigned int i = 0; i < _nbVariable; ++i)
			{
				const bool isL1=(_types[i]==Continuous) && (i<l1Expansions.size()) && l1Expansions[i].active();
				if(isL1){
					// one cos and one sin channel per harmonic, in the order of generateCoefMatrix4Xcorr
					output.push_back(std::vector<g2s::DataImage>());
					for (unsigned int m = 0; m < l1Expansions[i].numberOfHarmonics(); ++m)
					{
						for (int sine = 0; sine < 2; ++sine)
						{
							const conversionType channel=l1Expansions[i].channel(m,sine);
							output[i].push_back(g2s::DataImage(fftSize.size(),fftSize.data(),1));
							g2s::DataImage &image=output[i].back();
							memset(image._data,0,sizeof(float) * image.dataSize());
							for (unsigned int j = i; j < dataSize(); j+=_nbVariable)
							{
								unsigned newIndex=image.dataSize()-1-image.corrd2Index(index2Corrd(j/_nbVariable));
								image._data[newIndex] = (std::isnan( _data[j] ) ? 0.f : channel.apply(1.f,_data[j]));
							}
						}
					}
				}

				if(_types[i]==Continuous && !isL1){
					output.push_back(std::vector<g2s::DataImage>());
					output[i].push_back(g2s::DataImage(fftSize.size(),fftSize.data(),1));
					output[i].push_back(g2s::DataImage(fftSize.size(),fftSize.data(),1));
					//output[i].push_back(g2s::DataImage(fftSize.size(),fftSize.data(),1));
					memset(output[i][0]._data,0,sizeof(float) * output[i][0].dataSize());
					memset(output[i][1]._data,0,sizeof(float) * output[i][1].dataSize());
					//memset(output[i][2]._data,0,sizeof(float) * output[i][2].dataSize());

					for (unsigned int j = i; j < dataSize(); j+=_nbVariable)
					{
						unsigned newIndex=output[i][0].dataSize()-1-output[i][0].corrd2Index(index2Corrd(j/_nbVariable));
						output[i][0]._data[newIndex] = _data[j] * _data[j];
						if(std::isnan( _data[j] ))output[i][0]._data[newIndex] = 0.f;
						output[i][1]._data[newIndex] = _data[j];
						if(std::isnan( _data[j] ))output[i][1]._data[newIndex] = 0.f;
						//output[i][2]._data[newIndex] = (!std::isnan( _data[j] ));
					}	
				}

				if(_types[i]==Categorical){
					output.push_back(std::vector<g2s::DataImage>());
					unsigned numberOfCategorie=categoriesValues[categoriesValuesIndex].size();
					for (unsigned int k = 0; k < numberOfCategorie; ++k)
					{
						output[i].push_back(g2s::DataImage(fftSize.size(),fftSize.data(),1));
						memset(output[i][k]._data,0,sizeof(float) * output[i][k].dataSize());
					}

					for (unsigned int j = i; j < dataSize(); j+=_nbVariable)
					{
						unsigned newIndex=output[i][0].dataSize()-1-output[i][0].corrd2Index(index2Corrd(j/_nbVariable));
						for (unsigned int k = 0; k < numberOfCategorie; ++k)
						{
							//output[i][k]._data[newIndex] = (_data[j] != categoriesValues[categoriesValuesIndex][k])/float(numberOfCategorie);
							output[i][k]._data[newIndex] = (_data[j] == categoriesValues[categoriesValuesIndex][k]);
						}
					}
					++categoriesValuesIndex;
				}
				if(needCrossMeasurement){
					output[i].push_back(g2s::DataImage(fftSize.size(),fftSize.data(),1));
					int lastPosition=output[i].size()-1;
					//std::fill(output[i][lastPosition]._data, output[i][lastPosition]._data+output[i][lastPosition].dataSize(),1.f);
					for (unsigned int j = i; j < dataSize(); j+=_nbVariable)
					{
						unsigned newIndex=output[i][0].dataSize()-1-output[i][0].corrd2Index(index2Corrd(j/_nbVariable));
						if(std::isnan(_data[j])){
							output[i][lastPosition]._data[newIndex] = 0.f;
						}else{
							output[i][lastPosition]._data[newIndex] = 1.f;
						}
					}
				}
			}

			return output;
		}

		std::vector<std::vector<unsigned> > computeMagninals(  std::vector<std::vector<float> > categoriesValues){
			std::vector<std::vector<unsigned> > marginal;
			unsigned categoriesValuesIndex=0;
			for (unsigned int i = 0; i < _nbVariable; ++i)
			{
				if(_types[i]==Continuous){
					marginal.push_back(std::vector<unsigned>());
				}

				if(_types[i]==Categorical){
					unsigned numberOfCategorie=categoriesValues[categoriesValuesIndex].size();
					marginal.push_back(std::vector<unsigned>(numberOfCategorie,0));
					for (unsigned int j = i; j < dataSize(); j+=_nbVariable)
					{
						for (unsigned int k = 0; k < numberOfCategorie; ++k)
						{
							marginal[i][k]+=(_data[j] == categoriesValues[categoriesValuesIndex][k]);
						}
					}
					++categoriesValuesIndex;
				}
			}

			return marginal;
		}

		void generateCoefMatrix4Xcorr(std::vector<g2s::OperationMatrix> &coefficientMatrix, std::vector<std::vector<conversionType> > &conversionTypeVectorMainVector,
				 std::vector<std::vector<std::vector<conversionType> > > &conversionTypeVectorConstVector, std::vector<std::vector<std::vector<float> > > &conversionCoefVectorConstVector,
				  bool forXMeasurement, std::vector<std::vector<float> > categoriesValues,
				  const std::vector<g2s::L1Expansion> &l1Expansions=std::vector<g2s::L1Expansion>()){
			unsigned categoriesValuesIndex=0;
			int numberOfSubVariable=0;
			// The neighbor values reach the sampling module with one column per continuous variable and
			// one column per category (see simulation.hpp). The terms that are the same for every
			// candidate are listed per column, like the channels of conversionTypeVectorMainVector.
			unsigned numberOfNeighborColumn=_nbVariable;

			for (unsigned int i = 0; i < _nbVariable; ++i)
			{
				if(_types[i]==Continuous){
					if((i<l1Expansions.size()) && l1Expansions[i].active())
						numberOfSubVariable+=2*l1Expansions[i].numberOfHarmonics();
					else
						numberOfSubVariable+=2;
				}

				if(_types[i]==Categorical){
					numberOfSubVariable+=categoriesValues[categoriesValuesIndex].size();
					numberOfNeighborColumn+=categoriesValues[categoriesValuesIndex].size()-1;
					categoriesValuesIndex++;
				}
				numberOfSubVariable+=forXMeasurement;
			}

			g2s::OperationMatrix regular(numberOfSubVariable);
			g2s::OperationMatrix XMeasurement(numberOfSubVariable);

			std::vector<std::vector<conversionType> > conversionTypeVectorConstRegular(numberOfNeighborColumn);
			std::vector<std::vector<float> > conversionCoefVectorConstRegular(numberOfNeighborColumn);
			std::vector<std::vector<conversionType> > conversionTypeVectorConstXMeasurement(_nbVariable);
			std::vector<std::vector<float> > conversionCoefVectorConstXMeasurement(_nbVariable);

			categoriesValuesIndex=0;
			int subVariablePosition=0;
			unsigned neighborColumn=0;
			for (unsigned int i = 0; i < _nbVariable; ++i)
			{
				//conversionTypeVectorConstXMeasurement[i].push_back(conversionType::P0);
				//conversionCoefVectorConstXMeasurement[i].push_back(1.f);

				const bool isL1=(_types[i]==Continuous) && (i<l1Expansions.size()) && l1Expansions[i].active();
				if(isL1){
					// -w|T-S| ~ -range*constant*w + range*sum_m a_m ( cos_m(T) w cos_m(S) + sin_m(T) w sin_m(S) )
					// in data units, like L2. The constant term plays the role of S^2 in L2: a per-node
					// constant if the TI is complete, a correlation with the TI mask otherwise.
					const g2s::L1Expansion &expansion=l1Expansions[i];
					std::vector<conversionType> convType;
					for (unsigned int m = 0; m < expansion.numberOfHarmonics(); ++m)
					{
						for (int sine = 0; sine < 2; ++sine)
						{
							convType.push_back(expansion.channel(m,sine));
							regular.setVariableAt(subVariablePosition,subVariablePosition,expansion.range()*expansion.weights[m]);
							subVariablePosition+=1;
						}
					}
					if(forXMeasurement){
						convType.push_back(conversionType::P0);
						regular.setVariableAt(subVariablePosition,subVariablePosition,-expansion.range()*expansion.constant);
						XMeasurement.setVariableAt(subVariablePosition,subVariablePosition,1.f);
						subVariablePosition+=1;
					}else{
						conversionTypeVectorConstRegular[neighborColumn].push_back(conversionType::P0);
						conversionCoefVectorConstRegular[neighborColumn].push_back(-expansion.range()*expansion.constant);
					}
					conversionTypeVectorMainVector.push_back(convType);
				}

				if(_types[i]==Continuous && !isL1){
					std::vector<conversionType> convType;
					convType.push_back(conversionType::P0);
					regular.setVariableAt(subVariablePosition,subVariablePosition,-1.f);
					subVariablePosition+=1;
					convType.push_back(conversionType::P1);
					regular.setVariableAt(subVariablePosition,subVariablePosition,2.f);
					subVariablePosition+=1;
					if(forXMeasurement){
						convType.push_back(conversionType::P2);
						regular.setVariableAt(subVariablePosition,subVariablePosition,-1.f);
						XMeasurement.setVariableAt(subVariablePosition,subVariablePosition-2,1.f);
						subVariablePosition+=1;
					}else{
						conversionTypeVectorConstRegular[neighborColumn].push_back(conversionType::P2);
						conversionCoefVectorConstRegular[neighborColumn].push_back(-1.f);
					}
					conversionTypeVectorMainVector.push_back(convType);
				}

				if(_types[i]==Continuous) neighborColumn+=1;

				if(_types[i]==Categorical){
					unsigned numberOfCategorie=categoriesValues[categoriesValuesIndex].size();
					for (unsigned int k = 0; k < numberOfCategorie; ++k)
					{
						std::vector<conversionType> convType;
						convType.push_back(conversionType::P1);
						regular.setVariableAt(subVariablePosition,subVariablePosition,1.f);
						subVariablePosition+=1;
						conversionTypeVectorMainVector.push_back(convType);
					}
					if(forXMeasurement){
						// The mask is another power of the last indicator, not an
						// extra input column. All indicators share the same validity.
						conversionTypeVectorMainVector.back().push_back(conversionType::P0);
						regular.setVariableAt(subVariablePosition,subVariablePosition,-1.f);
						XMeasurement.setVariableAt(subVariablePosition,subVariablePosition,1.f);
						subVariablePosition+=1;
					}
					neighborColumn+=numberOfCategorie;
					categoriesValuesIndex++;
				}
			}
			coefficientMatrix.push_back(regular);
			if(forXMeasurement)coefficientMatrix.push_back(XMeasurement);

			conversionTypeVectorConstRegular.resize(conversionTypeVectorMainVector.size());
			conversionCoefVectorConstRegular.resize(conversionTypeVectorMainVector.size());
			conversionTypeVectorConstVector.push_back(conversionTypeVectorConstRegular);
			//conversionTypeVectorConstVector.push_back(std::vector<std::vector<conversionType> >(_nbVariable));
			//conversionTypeVectorConstVector.push_back(conversionTypeVectorConstXMeasurement);
			conversionCoefVectorConstVector.push_back(conversionCoefVectorConstRegular);
			//conversionCoefVectorConstVector.push_back(std::vector<std::vector<float> >(_nbVariable));
			//conversionCoefVectorConstVector.push_back(conversionCoefVectorConstXMeasurement);
		}

		/*void generateCoef4Xcorr(std::vector<std::vector<float> > &variablesCoefficientMainVector, std::vector<std::vector<conversionType> > &conversionTypeVectorMainVector, bool needCrossMeasurement, std::vector<std::vector<float> > categoriesValues){
			unsigned categoriesValuesIndex=0;

			for (int i = 0; i < _nbVariable; ++i)
			{

				if(_types[i]==Continuous){
					std::vector<float> coef;
					std::vector<conversionType> convType;
					coef.push_back(-1.f);
					convType.push_back(conversionType::P0);
					coef.push_back(2.f);
					convType.push_back(conversionType::P1);
					coef.push_back(-1.f);
					if(needCrossMeasurement)convType.push_back(conversionType::P2);
					variablesCoefficientMainVector.push_back(coef);
					conversionTypeVectorMainVector.push_back(convType);
				}

				if(_types[i]==Categorical){
					unsigned numberOfCategorie=categoriesValues[categoriesValuesIndex].size();
					for (int k = 0; k < numberOfCategorie; ++k)
					{
						std::vector<float> coef;
						std::vector<conversionType> convType;
						coef.push_back(1);
						convType.push_back(conversionType::P1);
						variablesCoefficientMainVector.push_back(coef);
						conversionTypeVectorMainVector.push_back(convType);
					}
					categoriesValuesIndex++;
				}
				
			}
		}*/

	protected:
		std::vector<unsigned> index2Corrd(unsigned index){
			std::vector<unsigned> result(_dims.size());
			for (size_t i = 0; i < _dims.size(); ++i)
			{
				result[i]=index%_dims[i];
				index/=_dims[i];
			}
			return result;
		}

		unsigned corrd2Index(std::vector<unsigned> coord){
			unsigned result=0;

			for (int i = std::min(_dims.size(),coord.size())-1; i >=0 ; i--)
			{
				result*=_dims[i];
				result+=coord[i];
			}
			return result;
		}

	public:
		unsigned flippedCoordinates(unsigned index){
			unsigned result=0;

			std::vector<unsigned> localDim=_dims;
			localDim.insert(localDim.begin(),_nbVariable);
			for (size_t i = 0; i < localDim.size(); ++i)
			{
				result*=localDim[i];
				result+=(index%localDim[i]);
				index/=localDim[i];
			}
			return result;
		}

	public:
		inline static DataImage readSGEMS(const char * fileName){

			FILE *file;
			file = fopen(fileName, "r");
			if (!file) DataImage();

			unsigned sizes[3];
			float offset;
			fscanf(file,"%d %d %d",sizes+0, sizes+1, sizes+2);
			fscanf(file,"%f %f %f",&offset, &offset, &offset);
			fscanf(file,"%f %f %f",&offset, &offset, &offset);
			unsigned nbDim=(sizes[0]>1)+(sizes[1]>1)+(sizes[2]>1);
			unsigned nbVariable;
			fscanf(file,"%d",&nbVariable);
			DataImage result=g2s::DataImage(nbDim, sizes, nbVariable);

			for (unsigned int i = 0; i < nbVariable; ++i)
			{
				int id;
				char variableName[1024];
				fscanf(file, "%s_%d", variableName, &id);
				if(strcmp("Continuous",variableName)==0){
					result._types[i]=Continuous;
				}
				if(strcmp("Categorical",variableName)==0){
					result._types[i]=Categorical;
				}
			}
			float* dataPtr=result._data;
			for (unsigned int i = 0; i < result.dataSize(); ++i)
			{
				fscanf(file,"%f", dataPtr+i);
			}
			fclose(file);
			return result;
		}

		inline void writeSGEMS(const char * fileName){
			FILE *file;
			file = fopen(fileName, "w");
			if (file) {
				fprintf(file,"%d %d %d 1.0 1.0 1.0 0.0 0.0 0.0\n",_dims[0], _dims.size()>1 ? _dims[1] : 1, _dims.size()>2 ? _dims[2] : 1);
				fprintf(file,"%lu\n",_types.size());
				for (size_t i = 0; i < _types.size(); ++i)
				{
					std::string startName;
					switch(_types[i]){
						case Continuous:
							startName="Continuous";
							break;
						case Categorical:
							startName="Categorical";
							break;
						default :
							startName="unkown";
					}
					fprintf(file,"%s_%zu ",startName.c_str(), i);
				}
				int nbVariable=_types.size();
				for (unsigned int i = 0; i < dataSize(); ++i)
				{
					if( i%(nbVariable)==0 ) fprintf(file,"\n");  //start new line for each position
					fprintf(file,"%f ", _data[i]);
					
				}
				fclose(file);
			}
		}

};


}

#endif // DATA_IMAGE_HPP
