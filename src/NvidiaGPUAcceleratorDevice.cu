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

#include <cstring>
#include <cub/block/block_reduce.cuh>
#include "qsScore.hpp"
#include "NvidiaGPUAcceleratorDevice.hpp"
using g2s::cuda_selection::QsCandidate;
#include "sharedMemoryManager.hpp"
#include "utils.hpp"
#include <algorithm>

extern "C"{
// QS v2 ranks signed scores and normalizes overlap before reduction.
int g2s_cudaQsScoreVersion() { return 2; }

void g2s_cudaGetDeviceCount ( int* count ){
	cudaGetDeviceCount (count );
}

#if CUDART_VERSION >= 10000
int g2s_cudaGetDeviceUUID(int ordinal, unsigned char* bytes) {
	cudaDeviceProp properties;
	if(cudaGetDeviceProperties(&properties, ordinal) != cudaSuccess) return 0;
	std::memcpy(bytes, properties.uuid.bytes, 16);
	return 1;
}
#endif
}

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
//#define gpuErrchk(ans) { (ans); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
	if (code != cudaSuccess) 
	{
		fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
		if (abort) exit(code);
	}
}

static const char *_cudaGetErrorEnum(cufftResult error)
{
	switch (error)
	{
		case CUFFT_SUCCESS:
			return "CUFFT_SUCCESS";

		case CUFFT_INVALID_PLAN:
			return "CUFFT_INVALID_PLAN";

		case CUFFT_ALLOC_FAILED:
			return "CUFFT_ALLOC_FAILED";

		case CUFFT_INVALID_TYPE:
			return "CUFFT_INVALID_TYPE";

		case CUFFT_INVALID_VALUE:
			return "CUFFT_INVALID_VALUE";

		case CUFFT_INTERNAL_ERROR:
			return "CUFFT_INTERNAL_ERROR";

		case CUFFT_EXEC_FAILED:
			return "CUFFT_EXEC_FAILED";

		case CUFFT_SETUP_FAILED:
			return "CUFFT_SETUP_FAILED";

		case CUFFT_INVALID_SIZE:
			return "CUFFT_INVALID_SIZE";

		case CUFFT_UNALIGNED_DATA:
			return "CUFFT_UNALIGNED_DATA";
	}

	return "<unknown>";
}

inline void gpuAssert(cufftResult code, const char *file, int line, bool abort=true)
{
	if (code != CUFFT_SUCCESS) 
	{
		fprintf(stderr,"GPUassert: %s %s %d\n", _cudaGetErrorEnum(code), file, line);
		if (abort) exit(code);
	}
}


/* ------------- start kernels -----------------*/

__host__ __device__ static __inline__  cuComplex cuCfmafAlpha( cuComplex x, cuComplex y, cuComplex d, float alpha)
{
	float real_res;
	float imag_res;
	
	real_res = (cuCrealf(x) *  cuCrealf(y))*alpha + cuCrealf(d);
	imag_res = (cuCrealf(x) *  cuCimagf(y))*alpha + cuCimagf(d);
			
	real_res = -(cuCimagf(x) * cuCimagf(y))*alpha  + real_res;  
	imag_res =  (cuCimagf(x) *  cuCrealf(y))*alpha + imag_res;          
	 
	return make_cuComplex(real_res, imag_res);
}

__global__ void complexAddAlphaxCxD(cuFloatComplex* dst, const cuFloatComplex* C, const cuFloatComplex* D, const float alpha, const unsigned int size){

	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < size) dst[i]=cuCfmafAlpha(C[i],D[i],dst[i],alpha);
}

__global__ void removeBorder(float* dst, const unsigned int size, const unsigned int delta, const unsigned int blockSize, const float remplace){

	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int blockId = blockIdx.y * blockDim.y + threadIdx.y;
	int pos = i * delta + blockId;
	if (pos < size && blockId < blockSize){
		dst[pos]=remplace;
	}
}

__global__ void removeBorderGridFlipd(float* dst, const unsigned int size, const unsigned int delta, const unsigned int blockSize, const float remplace){

	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int blockId = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned pos = i + blockId * delta;
	if (pos < size && i < blockSize){
		dst[pos]=remplace;
	}
}

__global__ void fma(float* realSpace, const unsigned int size,  const float alpha,  const float delta){
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < size)
		realSpace[i]=fmaf(realSpace[i],alpha,delta);
}

__global__ void updateMask(float* overlap, const float* mask, unsigned size, int delta,
                           const unsigned* dims, const int* minimum, unsigned rank) {
	const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= size || !isfinite(overlap[i])) return;
	unsigned centre = i + delta; // a valid bounded pattern never wraps
	if (rank) {
		centre = 0;
		unsigned stride = 1;
		for (unsigned d = 0; d < rank; ++d) {
			const unsigned n = dims[d];
			centre += ((i/stride%n+n-unsigned(-minimum[d])%n)%n)*stride;
			stride *= n;
		}
	}
	if (!mask[centre]) overlap[i] = 0.f;
}

__global__ void compensateMissingDatakernel(float* scores, const float* overlap, unsigned size, float floor) {
	const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < size) scores[i] = g2s::qsCrossScore(scores[i], overlap[i], size, floor);
}

__global__ void setScore(float* scores, unsigned index, float value) {
	scores[index] = value;
}

__global__ void maskRadius(float* scores, unsigned size, unsigned position, float value, float radius2,
                           const unsigned* dims, unsigned rank, bool circular) {
	const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= size) return;
	float distance2 = 0;
	unsigned stride = 1;
	for (unsigned d = 0; d < rank; ++d) {
		const unsigned n = dims[d];
		unsigned dx = abs(int(i/stride%n) - int(position/stride%n));
		if (circular) dx = min(dx, n-dx);
		distance2 += float(dx)*dx;
		stride *= n;
	}
	if (distance2 <= radius2) scores[i] = value;
}

namespace {
using g2s::cuda_selection::Best;
using g2s::cuda_selection::MergeBest;
constexpr unsigned threads = 256;
constexpr unsigned batch = 4;

// The first pass partitions indices disjointly. A single block then merges
// the sorted short lists. No atomics or host round-trip between ranks.
template<unsigned K, bool finalPass>
__global__ void selectBest(float* scores, unsigned size, QsCandidate* partial,
                           QsCandidate* result, unsigned count, unsigned seed) {
	Best<K> local;
	local.clear();
	for (unsigned i = blockIdx.x*blockDim.x + threadIdx.x; i < size; i += gridDim.x*blockDim.x) {
		QsCandidate candidate = finalPass ? partial[i] : QsCandidate{scores[i], i};
		local.insert(candidate, seed);
	}
	using Reduce = cub::BlockReduce<Best<K>, threads>;
	__shared__ typename Reduce::TempStorage storage;
	const Best<K> best = Reduce(storage).Reduce(local, MergeBest<K>{seed});
	if (threadIdx.x == 0) {
		for (unsigned j = 0; j < count; ++j) {
			const auto winner = best.entries[j];
			if (finalPass) {
				result[j] = winner;
				if (winner.index != UINT_MAX) scores[winner.index] = -INFINITY;
			} else {
				partial[blockIdx.x*K + j] = winner;
			}
		}
	}
}

template<unsigned K>
void selectBatch(float* scores, unsigned size, QsCandidate* partial, unsigned blocks,
                 QsCandidate* result, unsigned count, unsigned seed, cudaStream_t stream) {
	selectBest<K,false><<<blocks, threads, 0, stream>>>(scores, size, partial, nullptr, K, seed);
	gpuErrchk(cudaPeekAtLastError());
	selectBest<K,true><<<1, threads, 0, stream>>>(scores, blocks*K, partial, result, count, seed);
	gpuErrchk(cudaPeekAtLastError());
}
} // namespace

__global__ void setConditionement(unsigned size, unsigned* listIndex, float* listValueAtIndex, float* realSpaceArray, unsigned nbVar, unsigned var){
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j < size)
	{	
		realSpaceArray[listIndex[j]]=listValueAtIndex[j*nbVar+var];
	}
}

/* ------------- end kernels -----------------*/


#define cufftPlan(p, rank, n, type) cufftPlanMany(p, rank, n, 0, 1, 1,  0, 1, 1, type, 1)
extern "C"{
AcceleratorDevice* c_NvidiaGPUAcceleratorDevice(int deviceId, SharedMemoryManager* sharedMemoryManager,std::vector<g2s::OperationMatrix> coefficientMatrix, unsigned int threadRatio, bool withCrossMeasurement, bool circularTI){
	return new NvidiaGPUAcceleratorDevice(deviceId, sharedMemoryManager, coefficientMatrix, threadRatio, withCrossMeasurement, circularTI);
}
}
NvidiaGPUAcceleratorDevice::NvidiaGPUAcceleratorDevice(int deviceId, SharedMemoryManager* sharedMemoryManager,std::vector<g2s::OperationMatrix> coefficientMatrix,
	unsigned int threadRatio, bool withCrossMeasurement, bool circularTI)
	:AcceleratorDevice( sharedMemoryManager, coefficientMatrix, threadRatio, withCrossMeasurement, circularTI)
{
	_deviceType=DT_gpuCuda;
	_deviceID=deviceId; // the loader already resolved and validated the selector
	gpuErrchk(cudaSetDevice(_deviceID));
	gpuErrchk(cudaStreamCreate(&_cudaLocalStream));
	#pragma omp critical (createDevices)
	{
		_sharedMemoryManager->addDevice(this);
	}
	initDim();
	_blocks = std::min(1024u, (_realSpaceSize+threads-1)/threads);
	gpuErrchk(cudaMalloc(&_partial, batch*_blocks*sizeof(QsCandidate)));
	gpuErrchk(cudaMalloc(&_dims, _fftSize.size()*sizeof(unsigned)));
	gpuErrchk(cudaMalloc(&_minimum, _fftSize.size()*sizeof(int)));
	gpuErrchk(cudaMemcpyAsync(_dims, _fftSize.data(), _fftSize.size()*sizeof(unsigned), cudaMemcpyHostToDevice, _cudaLocalStream));

	gpuErrchk( cudaMalloc(&_frenquencySpaceInput,_fftSpaceSize * sizeof(cufftComplex)));

	for (size_t i = 0; i < _coefficientMatrix.size(); ++i)
	{
		cufftComplex* ptrCplx;
		gpuErrchk( cudaMalloc(&ptrCplx,_fftSpaceSize * sizeof(cufftComplex)));
		_frenquencySpaceOutputArray.push_back(ptrCplx);
		float* ptrReal;
		gpuErrchk( cudaMalloc(&ptrReal,_realSpaceSize* sizeof(dataType_g2s)));
		_realSpaceArray.push_back(ptrReal);
	}

	std::vector<int> reverseFftSize(_fftSize.begin(),_fftSize.end());
	std::reverse(reverseFftSize.begin(),reverseFftSize.end());
	{
		gpuErrchk(cufftPlan(&_pInv,reverseFftSize.size(), reverseFftSize.data(),CUFFT_C2R));
		gpuErrchk(cufftSetStream(_pInv,_cudaLocalStream));

		gpuErrchk(cufftPlan(&_p,reverseFftSize.size(), reverseFftSize.data(),CUFFT_R2C));
		gpuErrchk(cufftSetStream(_p,_cudaLocalStream));
	}
	gpuErrchk(cudaStreamSynchronize(_cudaLocalStream));
}


NvidiaGPUAcceleratorDevice::~NvidiaGPUAcceleratorDevice(){
	gpuErrchk(cudaSetDevice(_deviceID));
	_sharedMemoryManager->removeDevice(this);
	gpuErrchk(cufftDestroy(_pInv));
	gpuErrchk(cufftDestroy(_p));

	gpuErrchk(cudaFree(_frenquencySpaceInput));
	for (size_t i = 0; i < _frenquencySpaceOutputArray.size(); ++i)
	{
		gpuErrchk(cudaFree(_frenquencySpaceOutputArray[i]));
		_frenquencySpaceOutputArray[i]=nullptr;
	}
	for (size_t i = 0; i < _realSpaceArray.size(); ++i)
	{
		gpuErrchk(cudaFree(_realSpaceArray[i]));
		_realSpaceArray[i]=nullptr;
	}

	gpuErrchk(cudaFree(_dims));
	gpuErrchk(cudaFree(_minimum));
	gpuErrchk(cudaFree(_partial));
	if(_result){
		gpuErrchk(cudaFree(_result));
		gpuErrchk(cudaFreeHost(_hostResult));
	}

	if(_listValueAtIndex_d){
		gpuErrchk(cudaFree(_listValueAtIndex_d));
		gpuErrchk(cudaFree(_listIndex_d));
	}

	if(_cudaLocalStream!=0)
		gpuErrchk(cudaStreamDestroy(_cudaLocalStream));
}

std::vector<g2s::spaceFrequencyMemoryAddress> NvidiaGPUAcceleratorDevice::allocAndInitSharedMemory(std::vector<void* > srcMemoryAddress, std::vector<unsigned> srcSize, std::vector<unsigned> fftSize){
	
	//fprintf(stderr, "alloc shared memory CPU\n");

	unsigned fftSpaceSize=1;
	unsigned realSpaceSize=1;

	fftSpaceSize*=fftSize.front()/2+1;
	realSpaceSize*=fftSize.front();

	for (size_t i = 1; i < fftSize.size(); ++i)
	{
		fftSpaceSize*=fftSize[i];
		realSpaceSize*=fftSize[i];
	}

	std::vector<int> reverseFftSize(fftSize.begin(),fftSize.end());
	std::reverse(reverseFftSize.begin(),reverseFftSize.end());

	std::vector<g2s::spaceFrequencyMemoryAddress> sharedMemory;
	for (size_t i = 0; i < srcMemoryAddress.size(); ++i)
	{
		g2s::spaceFrequencyMemoryAddress sharedMemoryAddress;
		gpuErrchk(cudaMalloc(&sharedMemoryAddress.space, realSpaceSize * sizeof(dataType_g2s)));
		gpuErrchk(cudaMemcpyAsync(sharedMemoryAddress.space, srcMemoryAddress[i], realSpaceSize * sizeof(dataType_g2s), cudaMemcpyHostToDevice, _cudaLocalStream));
		gpuErrchk(cudaMalloc(&sharedMemoryAddress.fft, fftSpaceSize * sizeof(cufftComplex)));
		
		sharedMemory.push_back(sharedMemoryAddress);

		cufftHandle p;
			

		gpuErrchk(cufftPlan(&p,reverseFftSize.size(), reverseFftSize.data(),CUFFT_R2C));
		gpuErrchk(cufftSetStream(p,_cudaLocalStream));
		//FFTW_PRECISION(plan_dft_r2c)(reverseFftSize.size(), reverseFftSize.data(), (dataType_g2s*)sharedMemoryAddress.space, (cufftComplex*)sharedMemoryAddress.fft, FFTW_ESTIMATE);
		gpuErrchk(cufftExecR2C(p, (dataType_g2s*)sharedMemoryAddress.space, (cufftComplex*)sharedMemoryAddress.fft));
		gpuErrchk(cufftDestroy(p));
	}
	// Other workers on the same GPU may use these transforms on their own streams.
	gpuErrchk(cudaStreamSynchronize(_cudaLocalStream));
	return sharedMemory;

}

std::vector<g2s::spaceFrequencyMemoryAddress> NvidiaGPUAcceleratorDevice::freeSharedMemory(std::vector<g2s::spaceFrequencyMemoryAddress> sharedMemoryAddress){
	for (size_t i = 0; i < sharedMemoryAddress.size(); ++i)
	{
		gpuErrchk(cudaFree(sharedMemoryAddress[i].space));
		gpuErrchk(cudaFree(sharedMemoryAddress[i].fft));
	}
	sharedMemoryAddress.clear();
	return sharedMemoryAddress;
}

//compute function

unsigned NvidiaGPUAcceleratorDevice::getArraySize(){
	return _realSpaceSize;
}

float NvidiaGPUAcceleratorDevice::getValueAtPosition(unsigned arrayIndex, unsigned index){
	gpuErrchk(cudaSetDevice(_deviceID));
	float tmp;
	gpuErrchk(cudaMemcpyAsync(&tmp, _realSpaceArray[arrayIndex]+index, sizeof(float), cudaMemcpyDeviceToHost, _cudaLocalStream));
	gpuErrchk(cudaStreamSynchronize(_cudaLocalStream));
	return tmp;
}

float NvidiaGPUAcceleratorDevice::getErrorAtPosition(unsigned index){
	return getValueAtPosition(0,index);
}

float NvidiaGPUAcceleratorDevice::getCrossErrorAtPosition(unsigned index){
	return getValueAtPosition(_realSpaceArray.size()-1,index);
}

unsigned NvidiaGPUAcceleratorDevice::getErrorsArraySize(){
	return _realSpaceSize;
}

unsigned NvidiaGPUAcceleratorDevice::cvtIndexToPosition(unsigned index){
	
	unsigned position=0;
	unsigned divFactor=_realSpaceSize;
	for (int i = int(_fftSize.size()-1); i>=0; --i)
	{
		divFactor/=_fftSize[i];
		position=position*_srcSize[i] + ((_fftSize[i]-(index/(divFactor))%_fftSize[i]-_min[i]-1)+_srcSize[i])%_srcSize[i];
	}

	return position;
}

unsigned NvidiaGPUAcceleratorDevice::cvtPositionToIndex(unsigned position){
	return g2s::qsPositionToIndex(position, _srcSize, _fftSize, _min);
}

void NvidiaGPUAcceleratorDevice::zerosFrenquencySpaceOutputArray(unsigned layer){
	gpuErrchk(cudaSetDevice(_deviceID));
	gpuErrchk(cudaMemsetAsync(_frenquencySpaceOutputArray[layer], 0, _fftSpaceSize * sizeof(cufftComplex), _cudaLocalStream ));
}

void NvidiaGPUAcceleratorDevice::computeFreqMismatchMap(std::vector<std::vector<int> > neighborArray, std::vector<std::vector<float> >  &neighborValueArrayVector){
	
	const unsigned count=neighborValueArrayVector.size();
	const unsigned nbVar=_coefficientMatrix[0].getNumberOfVariable();
	if(_crossMeasurement) _supportFloor=g2s::qsSupportFloor(_coefficientMatrix[1], neighborValueArrayVector);

	if(_listIndexSize<neighborValueArrayVector.size()){
		if(_listValueAtIndex_d){
			gpuErrchk(cudaFree(_listValueAtIndex_d));
			gpuErrchk(cudaFree(_listIndex_d));
			_listValueAtIndex_d=nullptr;
			_listIndex_d=nullptr;
			_listIndexSize=0;
		}

		_listIndexSize=neighborValueArrayVector.size();
		gpuErrchk(cudaMalloc(&_listIndex_d,_listIndexSize*sizeof(unsigned)));
		gpuErrchk(cudaMalloc(&_listValueAtIndex_d,_listIndexSize*nbVar*sizeof(float)));
		_neighborValueArrayVectorFlatted.resize(_listIndexSize*nbVar);
		_neighborArrayFlatted.resize(_listIndexSize);
	}

	
	for (int i = 0; i < neighborValueArrayVector.size(); ++i)
	{
		_neighborArrayFlatted[i]=index(neighborArray[i]);
		for (unsigned int var = 0; var < nbVar; ++var)
		{
			_neighborValueArrayVectorFlatted[nbVar*i+var]=neighborValueArrayVector[i][var];
		}
	}

	gpuErrchk(cudaMemcpyAsync(_listIndex_d, _neighborArrayFlatted.data(), sizeof(unsigned) * count, cudaMemcpyHostToDevice, _cudaLocalStream));
	gpuErrchk(cudaMemcpyAsync(_listValueAtIndex_d, _neighborValueArrayVectorFlatted.data(), sizeof(float) * count * nbVar, cudaMemcpyHostToDevice, _cudaLocalStream));

	for (unsigned int var = 0; var <_coefficientMatrix[0].getNumberOfVariable() ; ++var)
	{

		bool needToBeComputed=false;
		for (size_t dataArrayIndex = 0; dataArrayIndex < _coefficientMatrix.size(); ++dataArrayIndex)
		{
			needToBeComputed|=_coefficientMatrix[dataArrayIndex].needVariableAlongB(var);
		}
		if(!needToBeComputed) continue;

		gpuErrchk(cudaMemsetAsync(_realSpaceArray[0],0,sizeof(dataType_g2s) * _realSpaceSize, _cudaLocalStream ));
		setConditionement<<<(count+255)/256, 256,0, _cudaLocalStream >>>(count, _listIndex_d, _listValueAtIndex_d, _realSpaceArray[0], nbVar, var);
		gpuErrchk(cudaPeekAtLastError());
		gpuErrchk(cufftExecR2C(_p, _realSpaceArray[0], _frenquencySpaceInput));

		for (size_t dataArrayIndex = 0; dataArrayIndex < _coefficientMatrix.size(); ++dataArrayIndex)
		{
			for (unsigned int varA = 0; varA < _coefficientMatrix[dataArrayIndex].getNumberOfVariable(); ++varA)
			{
				float localCoef=_coefficientMatrix[dataArrayIndex].getVariableAt(varA,var);
				if (localCoef!=0.f)
				{
					complexAddAlphaxCxD<<<(_fftSpaceSize+255)/256, 256,0, _cudaLocalStream >>>(_frenquencySpaceOutputArray[dataArrayIndex],(const cuFloatComplex *)_srcCplx[varA].fft, (const cuFloatComplex *)_frenquencySpaceInput, localCoef, _fftSpaceSize);
					gpuErrchk(cudaPeekAtLastError());
				}
			}
		}
	}
}


void NvidiaGPUAcceleratorDevice::computeRealMissmatchAndRemoveWrongPattern(float* delta0)
{
	const short chunk=32;
	for (size_t dataArrayIndex = 0; dataArrayIndex < _coefficientMatrix.size(); ++dataArrayIndex)
	{
		
		gpuErrchk(cufftExecC2R(_pInv, _frenquencySpaceOutputArray[dataArrayIndex], _realSpaceArray[dataArrayIndex]));

		dataType_g2s* realSpace= _realSpaceArray[dataArrayIndex];

		//Remove forbidden/wrong value
		if (!_circularTI)
		{
			for (size_t i = 0; i < _fftSize.size(); ++i)
			{

				unsigned blockSize=1;
				for (size_t j = 0; j < i; ++j)
				{
					blockSize*=_fftSize[j];
				}
				blockSize*=_fftSize[i]-(_srcSize[i]-(_max[i]-_min[i]));

				unsigned delta=1;
				for (size_t j = 0; j <= i; ++j)
				{
					delta*=_fftSize[j];
				}

				dim3 grid((_realSpaceSize/delta+(chunk-1))/chunk, (blockSize+(chunk-1))/chunk, 1);
				dim3 gridFliped((blockSize+(chunk-1))/chunk, (_realSpaceSize/delta+(chunk-1))/chunk, 1);
				dim3 block(chunk,chunk,1);
				
				//fprintf(stderr, "blockSize ==> %d, %d ==> %d, %d \n", (_realSpaceSize/delta+(chunk-1))/chunk, (blockSize+(chunk-1))/chunk, delta, blockSize );

				if(blockSize!=0){
					if(grid.x>=grid.y)
						removeBorder<<<grid, block, 0, _cudaLocalStream >>>(realSpace,_realSpaceSize,delta,blockSize,-INFINITY);
					else
						removeBorderGridFlipd<<<gridFliped, block, 0, _cudaLocalStream >>>(realSpace,_realSpaceSize,delta,blockSize,-INFINITY);
				}
				gpuErrchk(cudaPeekAtLastError());
			}
		}

		if(_trueMismatch && !_crossMeasurement) // correct value needed
		{
			fma<<<(_realSpaceSize+255)/256, 256, 0, _cudaLocalStream >>>(realSpace, _realSpaceSize, 1./_realSpaceSize, delta0[dataArrayIndex]);
			gpuErrchk(cudaPeekAtLastError());
		}
	}
}


void NvidiaGPUAcceleratorDevice::maskLayerWithVariable(unsigned layer, unsigned variable){
	gpuErrchk(cudaSetDevice(_deviceID));
	int deltaCross=0;
	for (int k = int(_min.size())-1; k >=0; k--)
	{
		deltaCross=deltaCross*_fftSize[k]+_min[k];
	}
	int convertedVariable=0;
	int tmp=variable;
	for (unsigned int var = 0; var <_coefficientMatrix[1].getNumberOfVariable() ; ++var)
	{
		tmp-=_coefficientMatrix[1].needVariableAlongA(var);
		if(tmp<0)
		{
			convertedVariable=var;
			break;
		}
	}

	if (_circularTI)
		gpuErrchk(cudaMemcpyAsync(_minimum, _min.data(), _min.size()*sizeof(int), cudaMemcpyHostToDevice, _cudaLocalStream));
	updateMask<<<(_realSpaceSize+255)/256, 256, 0, _cudaLocalStream >>>(_realSpaceArray[layer],
		static_cast<const float*>(_srcCplx[convertedVariable].space), _realSpaceSize, deltaCross,
		_dims, _minimum, _circularTI ? _fftSize.size() : 0);
	gpuErrchk(cudaPeekAtLastError());
}

void NvidiaGPUAcceleratorDevice::setValueInErrorArrayWithRadius(unsigned position, float value, float radius){
	gpuErrchk(cudaSetDevice(_deviceID));
	maskRadius<<<(_realSpaceSize+255)/256, 256, 0, _cudaLocalStream>>>(_realSpaceArray.front(), _realSpaceSize,
		position, value, radius*radius, _dims, _fftSize.size(), _circularTI);
	gpuErrchk(cudaPeekAtLastError());
}

void NvidiaGPUAcceleratorDevice::setValueInErrorArray(unsigned position, float value){
	gpuErrchk(cudaSetDevice(_deviceID));
	if(position>=_realSpaceSize) return;
	setScore<<<1,1,0,_cudaLocalStream>>>(_realSpaceArray.front(), position, value);
	gpuErrchk(cudaPeekAtLastError());
}

void NvidiaGPUAcceleratorDevice::compensateMissingData(){
	gpuErrchk(cudaSetDevice(_deviceID));
	compensateMissingDatakernel<<<(_realSpaceSize+255)/256, 256, 0, _cudaLocalStream >>>(
		_realSpaceArray.front(), _realSpaceArray.back(), _realSpaceSize, _supportFloor);
	gpuErrchk(cudaPeekAtLastError());
}

void NvidiaGPUAcceleratorDevice::searchKBiggest(float* errors, unsigned* encodedPosition, unsigned extendK, float seed){
	gpuErrchk(cudaSetDevice(_deviceID));
	if(!extendK) return;
	if(_resultCapacity < extendK){
		if(_result){
			gpuErrchk(cudaFree(_result));
			gpuErrchk(cudaFreeHost(_hostResult));
		}
		gpuErrchk(cudaMalloc(&_result, extendK*sizeof(QsCandidate)));
		gpuErrchk(cudaMallocHost(&_hostResult, extendK*sizeof(QsCandidate)));
		_resultCapacity=extendK;
	}
	unsigned key;
	std::memcpy(&key, &seed, sizeof(key));
	for(unsigned offset=0; offset<extendK; offset+=batch){
		const unsigned count=std::min(batch,extendK-offset);
		if(count<=2)
			selectBatch<2>(_realSpaceArray.front(),_realSpaceSize,_partial,_blocks,_result+offset,count,key,_cudaLocalStream);
		else
			selectBatch<batch>(_realSpaceArray.front(),_realSpaceSize,_partial,_blocks,_result+offset,count,key,_cudaLocalStream);
	}
	gpuErrchk(cudaMemcpyAsync(_hostResult, _result, extendK*sizeof(QsCandidate), cudaMemcpyDeviceToHost, _cudaLocalStream));
	gpuErrchk(cudaStreamSynchronize(_cudaLocalStream));
	for(unsigned i=0; i<extendK; ++i){
		errors[i]=_hostResult[i].score;
		encodedPosition[i]=_hostResult[i].index;
	}
}
