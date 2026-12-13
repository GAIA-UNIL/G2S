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

//To use only for debugging purpose

#ifndef NVIDIA_GPU_ACCELERATOR_DEVICE_HPP
#define NVIDIA_GPU_ACCELERATOR_DEVICE_HPP

#include "AcceleratorDevice.hpp"
#include <cuda_runtime.h>

#include "qsCudaSelection.hpp"
#include <cufft.h>

//#if PRECISION == 1
 #define FFTW_PRECISION(Name) fftwf_##Name
 #define dataType_g2s float
/*#else
 #define FFTW_PRECISION(Name) fftw_##Name
 #define dataType_g2s double
#endif*/


class NvidiaGPUAcceleratorDevice : public AcceleratorDevice
{
public:
	NvidiaGPUAcceleratorDevice(int deviceId, SharedMemoryManager* sharedMemoryManager,std::vector<g2s::OperationMatrix> coefficientMatrix, unsigned int threadRatio=1, bool withCrossMeasurement=false, bool circularTI=false);
	~NvidiaGPUAcceleratorDevice();

	std::vector<g2s::spaceFrequencyMemoryAddress> allocAndInitSharedMemory(std::vector<void* > srcMemoryAddress, std::vector<unsigned> srcSize, std::vector<unsigned> fftSize);
	std::vector<g2s::spaceFrequencyMemoryAddress> freeSharedMemory(std::vector<g2s::spaceFrequencyMemoryAddress> sharedMemoryAddress);

	unsigned getErrorsArraySize();
	unsigned getArraySize();
	float getErrorAtPosition(unsigned);
	float getValueAtPosition(unsigned, unsigned);
	float getCrossErrorAtPosition(unsigned);
	unsigned cvtIndexToPosition(unsigned);
	unsigned cvtPositionToIndex(unsigned);

	void maskLayerWithVariable(unsigned, unsigned );

	void setValueInErrorArray(unsigned position, float value);
	void setValueInErrorArrayWithRadius(unsigned position, float value, float radius);
	void compensateMissingData();
	void searchKBiggest(float* errors,unsigned *encodedPosition, unsigned extendK, float seed);

	void zerosFrenquencySpaceOutputArray(unsigned layer);
	void computeFreqMismatchMap(std::vector<std::vector<int> > neighborArray, std::vector<std::vector<float> >  &neighborValueArrayVector);
	void computeRealMissmatchAndRemoveWrongPattern(float* delta0);

private:
	using QsCandidate = g2s::cuda_selection::QsCandidate;
	cufftComplex* _frenquencySpaceInput=nullptr;
	std::vector<cufftComplex*> _frenquencySpaceOutputArray;

	cufftHandle _pInv;
	cufftHandle _p;


	inline unsigned index( std::vector<int> &deltaVect){
		unsigned finalValue=deltaVect.back();
		for (int i = deltaVect.size()-2; i >=0; i--)
		{
			finalValue*=_fftSize[i];
			finalValue+=deltaVect[i];
		}
		return finalValue;
	}

	cudaStream_t _cudaLocalStream=0;
	unsigned _blocks=0, _resultCapacity=0;
	QsCandidate* _partial=nullptr;
	QsCandidate* _result=nullptr;
	QsCandidate* _hostResult=nullptr;
	unsigned* _dims=nullptr;
	int* _minimum=nullptr;
	float _supportFloor=0.f;

	std::vector<float> _neighborValueArrayVectorFlatted;
	std::vector<unsigned> _neighborArrayFlatted;
	float *_listValueAtIndex_d=nullptr;
	unsigned *_listIndex_d=nullptr;
	unsigned _listIndexSize=0;

};

#endif