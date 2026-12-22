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

#ifndef SAMPLING_MODULE_HPP
#define SAMPLING_MODULE_HPP

#include <functional>
#include <cstddef>
#include <cmath>
#include <vector>
#include "typeDefine.hpp"
#include "pathIndexType.hpp"

class SamplingModule {
public:
	struct matchLocation{
		unsigned TI;
		unsigned index;
	};

	struct narrownessMeasurment{
		matchLocation candidate;
		float narrowness;
	};

	struct simValues{
		unsigned index;
		std::vector<float> values;
	};

	struct SampleContext{
		unsigned currentCell=0;
		g2s_path_index_t pathIndex=0;
		unsigned variableOfInterest=0;
		unsigned globalSeed=0;
		const std::vector<int>* kernelFlatIndexVector=nullptr;
		bool fullSimulation=false;
	};


protected:
	std::vector<ComputeDeviceModule*> *_cdmV;
	g2s::DataImage* _kernel;
	std::function<float(float*, unsigned int *, unsigned int * , unsigned int )> _narrownessFunction;
public:
	SamplingModule(std::vector<ComputeDeviceModule *> *cdmV, g2s::DataImage *kernel){
		_cdmV=cdmV;
		_kernel=kernel;
	};
	~SamplingModule(){};

	void setNarrownessFunction(std::function<float(float*, unsigned int *, unsigned int * , unsigned int )> narrownessFunction){
		_narrownessFunction=narrownessFunction;
	}

	// Turns the neighborhood into what the compute devices expect:
	//  - convertedNeighborValueArrayVector: for each neighbor, one kernel-weighted value per channel
	//    (see conversionType), 0 where the neighbor is outside the kernel or not informed;
	//  - delta: for each output of the devices, the part of the mismatch that is the same for every candidate.
	// The channels (conversionTypeVector) and the constant terms (conversionTypeVectorConstVector, with their
	// coefficients) are indexed by column of the neighbor values: one per continuous variable, one per category.
	static inline void convertNeighborhood(g2s::DataImage* kernel, const std::vector<std::vector<conversionType> >& conversionTypeVector,
		const std::vector<std::vector<std::vector<conversionType> > >& conversionTypeVectorConstVector, const std::vector<std::vector<std::vector<float> > >& conversionCoefVectorConstVector,
		const std::vector<std::vector<int>>& neighborArrayVector, const std::vector<std::vector<float> >& neighborValueArrayVector,
		std::vector<std::vector<float> >& convertedNeighborValueArrayVector, std::vector<float>& delta){

		unsigned indexCenter=0;
		for (int i =  int(kernel->_dims.size()-1); i>=0 ; i--)
		{
			indexCenter=indexCenter*kernel->_dims[i]+kernel->_dims[i]/2;
		}

		// kernel weight of neighbor k for variable i, false if the neighbor does not contribute
		auto weightOf=[&](size_t k, size_t i, float &weight){
			unsigned indexInKernel=indexCenter;
			if(kernel->indexWithDelta(indexInKernel, indexCenter, neighborArrayVector[k]) && !std::isnan(neighborValueArrayVector[k][i])){
				weight=kernel->_data[indexInKernel*kernel->_nbVariable+(i%kernel->_nbVariable)];
				return true;
			}
			return false;
		};

		for (size_t i = 0; i < conversionTypeVector.size(); ++i)
		{
			for (size_t j = 0; j < conversionTypeVector[i].size(); ++j)
			{
				const conversionType &conversion=conversionTypeVector[i][j];
				if(!conversion.isChannel()) continue;
				for (size_t k = 0; k < neighborArrayVector.size(); ++k)
				{
					float weight=0.f;
					convertedNeighborValueArrayVector[k].push_back(weightOf(k,i,weight) ? conversion.apply(weight,neighborValueArrayVector[k][i]) : 0.f);
				}
			}
		}

		for (size_t p = 0; p < conversionTypeVectorConstVector.size(); ++p)
		{
			float sum=0;
			for (size_t i = 0; i < conversionTypeVectorConstVector[p].size(); ++i)
			{
				for (size_t j = 0; j < conversionTypeVectorConstVector[p][i].size(); ++j)
				{
					const conversionType &conversion=conversionTypeVectorConstVector[p][i][j];
					if(!conversion.isChannel()) continue;
					for (size_t k = 0; k < neighborArrayVector.size(); ++k)
					{
						float weight=0.f;
						if(weightOf(k,i,weight))
							sum+=conversionCoefVectorConstVector[p][i][j]*conversion.apply(weight,neighborValueArrayVector[k][i]);
					}
				}
			}
			delta.push_back(sum);
		}
	}


	virtual bool useRawNeighborValues() const { return false; }
	virtual bool strictInformedNeighbors() const { return false; }
	// Vector samplers with per-cell state may also need to handle the marginal draw.
	virtual bool sampleEmptyNeighborhood() const { return false; }
	virtual int resolveTiId(float rawValue, unsigned tiCount) const {
		(void)tiCount;
		return int(rawValue);
	}
	virtual void setSampleContext(const SampleContext& context){
		(void)context;
	}

	virtual matchLocation sample(std::vector<std::vector<int>> neighborArrayVector, std::vector<std::vector<float> > neighborValueArrayVector,float seed, matchLocation verbatimRecord, unsigned moduleID=0, bool fullStationary=false, unsigned variableOfInterest=0, float localk=0.f, int idTI4Sampling=-1, g2s::DataImage* localKernel=nullptr)=0;
	virtual narrownessMeasurment narrowness(std::vector<std::vector<int>> neighborArrayVector, std::vector<std::vector<float> > neighborValueArrayVector,float seed, unsigned moduleID=0, bool fullStationary=false)=0;
};

#endif // SAMPLING_MODULE_HPP
