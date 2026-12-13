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

#ifndef SIMULATION_AUGMENTED_DIMENTIONALITY_HPP
#define SIMULATION_AUGMENTED_DIMENTIONALITY_HPP

#include "computeDeviceModule.hpp"
#include "samplingModule.hpp"
#include "quantileSamplingModule.hpp"
#include "fKst.hpp"
#include "pathIndexType.hpp"
#include "simulationUpdateCallback.hpp"
#include <thread>

unsigned nChoosek( unsigned n, unsigned k )
{
	if (k > n) return 0;
	if (k * 2 > n) /*return*/ k = n-k;  //remove the commented section
	if (k == 0) return 1;
 
	int result = n;
	for( unsigned int i = 2; i <= k; ++i ) {
		result *= (n-i+1);
		result /= i;
	}
	return result;
}


void simulationAD(FILE *logFile,g2s::DataImage &di, std::vector<g2s::DataImage> &TIs, std::vector<g2s::DataImage> &kernels, QuantileSamplingModule &samplingModule,
 std::vector<std::vector<std::vector<int> > > &pathPositionArray, g2s_path_index_t* solvingPath, g2s_path_index_t numberOfPointToSimulate, g2s::DataImage *ii, g2s::DataImage *kii, float* seedArray, unsigned* importDataIndex, std::vector<unsigned> numberNeighbor, g2s::DataImage *nii,g2s::DataImage *kvi,
  std::vector<std::vector<float> > categoriesValues, unsigned nbThreads=1, unsigned nbThreadsLv2=1, bool fullStationary=false, bool circularSim=false, bool forceSimulation=false, g2s_path_index_t* inputPosteriorPath=nullptr,
  g2s_simulation_update_callback_t updateCallback=nullptr, void* updateCallbackUserData=nullptr){
	
	std::vector<std::vector<std::vector<unsigned> > > marginals;
	for (size_t i = 0; i < TIs.size(); ++i)
	{
		marginals.push_back(TIs[i].computeMagninals(categoriesValues));
	}

	bool localPosteriorPathAllocated=false;
	g2s_path_index_t* posteriorPath=inputPosteriorPath;
	if(posteriorPath==nullptr){
		localPosteriorPathAllocated=true;
		posteriorPath=(g2s_path_index_t*)malloc( sizeof(g2s_path_index_t) * di.dataSize()/di._nbVariable);
		memset(posteriorPath,255,sizeof(g2s_path_index_t) * di.dataSize()/di._nbVariable);
		for (unsigned int i = 0; i < di.dataSize()/di._nbVariable; ++i)
		{
			bool withNan=false;
			for (unsigned int j = 0; j < di._nbVariable; ++j)
			{
				withNan|=std::isnan(di._data[i*di._nbVariable+j]);
			}
			if(!withNan)
				posteriorPath[i]=0;
		}
		for (g2s_path_index_t i = 0; i < numberOfPointToSimulate; ++i)
		{
			posteriorPath[solvingPath[i]]=i;
		}
	}
	const bool useExternalPosteriorPath=!localPosteriorPathAllocated;
	unsigned numberOfVariable=di._nbVariable;
	for (unsigned int i = 0; i < categoriesValues.size(); ++i)
	{
		numberOfVariable+=categoriesValues[i].size()-1;
	}

	int combinatory=nChoosek(di._dims.size(),TIs[0]._dims.size());

	#pragma omp parallel for num_threads(nbThreads) schedule(monotonic:dynamic,1) default(none) firstprivate(forceSimulation, kvi, nii, kii, std::placeholders::_1,combinatory, nbThreadsLv2, marginals, circularSim, fullStationary, numberOfVariable,categoriesValues,numberOfPointToSimulate,\
		posteriorPath, solvingPath, seedArray, numberNeighbor, importDataIndex, logFile, ii, useExternalPosteriorPath, updateCallback, updateCallbackUserData) shared( pathPositionArray, di, samplingModule, TIs, kernels)
	for (g2s_path_index_t indexPath = 0; indexPath < numberOfPointToSimulate; ++indexPath){
		
		// if(indexPath<TIs[0].dataSize()/TIs[0]._nbVariable-1000){
		// 	unsigned currentCell=solvingPath[indexPath];
		// 	memcpy(di._data+currentCell*di._nbVariable,TIs[0]._data+currentCell*TIs[0]._nbVariable,TIs[0]._nbVariable*sizeof(float));
		// 	continue;
		// }

		unsigned moduleID=0;
		#if _OPENMP
			moduleID=omp_get_thread_num();
		#endif
		unsigned currentCell=solvingPath[indexPath];
		float localSeed=seedArray[indexPath];
		const g2s_path_index_t currentPathOrder=useExternalPosteriorPath ? posteriorPath[currentCell] : indexPath;

		bool withDataInCenter=false;
		bool withOnlyData=true;

		for (unsigned int i = 0; i < di._nbVariable; ++i)
		{
			withDataInCenter|=!std::isnan(di._data[currentCell*di._nbVariable+i]);
			withOnlyData&=!std::isnan(di._data[currentCell*di._nbVariable+i]);
		}

		if(withOnlyData && !forceSimulation) continue;

		if(nii){
			numberNeighbor.clear();
			for (int i = 0; i < nii->_nbVariable; ++i)
			{
				numberNeighbor.push_back(int(nii->_data[currentCell*nii->_nbVariable+i]));
			}
		}

		int kernelImageIndex=-1;

		std::vector<std::vector<int> > pathPosition=pathPositionArray[0];
		if(kii){
			kernelImageIndex=int(kii->_data[currentCell*kii->_nbVariable+0]);
			pathPosition=pathPositionArray[kernelImageIndex];
		}

		float localk=0.f;

		if(kvi){
			localk=kvi->_data[currentCell*kii->_nbVariable+0];
		}

		std::vector<int> combi(TIs[0]._dims.size(),1);
		combi.resize(di._dims.size());

		std::vector<std::vector<int> > combiArray(combinatory);
		for (int i = 0; i < combinatory; ++i)
		{
			combiArray[i]=combi;
			std::next_permutation(combi.begin(),combi.end(),[](const int &a, const int &b){return (a!=0)<(b!=0);});
		}

		std::vector<int> radius4EachDim(combinatory);
		std::vector<int> numberElement4EachDim(combinatory);
		std::vector<float> distFrist4EachDim(combinatory,INFINITY);
		std::vector<std::vector<SamplingModule::matchLocation> > importIndexs4EachDim(combinatory);

		#pragma omp parallel for num_threads(nbThreadsLv2) default(none) firstprivate(localk, kernelImageIndex, kii, logFile, combinatory, numberNeighbor, currentCell, circularSim, \
			posteriorPath, currentPathOrder, numberOfVariable, categoriesValues, importDataIndex, fullStationary, moduleID, localSeed, withDataInCenter) \
			shared(combiArray, importIndexs4EachDim, di, samplingModule, TIs, kernels, combi, pathPosition, numberElement4EachDim, radius4EachDim)
		for (int combinatoryIdx = 0; combinatoryIdx < combinatory; ++combinatoryIdx)
		{
			
			std::vector<unsigned> numberOfNeighborsProVariable(di._nbVariable);
			std::vector<std::vector<int> > neighborArrayVector;
			std::vector<std::vector<float> > neighborValueArrayVector;

			std::vector<int> localCombi=combiArray[combinatoryIdx];
			/*
			for (int i = 0; i < localCombi.size(); ++i)
			{
				fprintf(logFile, "%d, ",localCombi[i] );
			}
			fprintf(logFile, "\n");*/

			{
				unsigned positionSearch=0;
				while((numberNeighbor.size()>1||(neighborArrayVector.size()<numberNeighbor[0]))&&(positionSearch<pathPosition.size())){
					unsigned dataIndex;
					std::vector<int> vectorInDi=pathPosition[positionSearch];
					vectorInDi.resize(di._dims.size(),0);
					if(di.indexWithDelta(dataIndex, currentCell, vectorInDi, localCombi) || circularSim)
					{
						//add for
						if(posteriorPath[dataIndex]<=currentPathOrder){
							unsigned numberOfNaN=0;
							float val;
							while(true) {
								numberOfNaN=0;
								for (unsigned int i = 0; i < di._nbVariable; ++i)
								{
									#pragma omp atomic read seq_cst
									val=di._data[dataIndex*di._nbVariable+i];
									numberOfNaN+=(numberOfNeighborsProVariable[i]<numberNeighbor[i%numberNeighbor.size()]) && std::isnan(val);
								}
								if((numberOfNaN==0)||(posteriorPath[dataIndex]==currentPathOrder))break;
								std::this_thread::sleep_for(std::chrono::microseconds(250));
							}

							std::vector<float> data(di._nbVariable);
							unsigned cpt=0;
							for (unsigned int i = 0; i < di._nbVariable; ++i)
							{
								if((numberOfNeighborsProVariable[i]<numberNeighbor[i%numberNeighbor.size()]))
								{
									#pragma omp atomic read seq_cst
									val=di._data[dataIndex*di._nbVariable+i];
									data[i]=val;
									cpt++;
									numberOfNeighborsProVariable[i]++;
								}else{
									data[i]=std::nanf("0");
								}
							}
							neighborValueArrayVector.push_back(data);
							neighborArrayVector.push_back(pathPosition[positionSearch]);
							if(cpt==0) break;
						}
					}
					positionSearch++;
				}
				radius4EachDim[combinatoryIdx]=positionSearch;
			}
			// conversion from one variable to many
			for (size_t j = 0; j < neighborValueArrayVector.size(); ++j)
			{
				std::vector<float> data(numberOfVariable);
				unsigned id=0;
				unsigned idCategorie=0;
				for (unsigned int i = 0; i < di._nbVariable; ++i)
				{
					if(di._types[i]==g2s::DataImage::Continuous){
						
						data[id]=neighborValueArrayVector[j][i];
						id++;
					}
					if(di._types[i]==g2s::DataImage::Categorical){
						for (size_t k = 0; k < categoriesValues[idCategorie].size(); ++k)
						{
							data[id] = std::isnan(neighborValueArrayVector[j][i]) ? NAN : float(neighborValueArrayVector[j][i] == categoriesValues[idCategorie][k]);
							id++;
						}
						idCategorie++;
					}
				}
				neighborValueArrayVector[j]=data;
			}

			std::vector<SamplingModule::matchLocation> importIndexs;
			numberElement4EachDim[combinatoryIdx]=neighborArrayVector.size();

			if(neighborArrayVector.size()>1){
				unsigned dataIndex;
				std::vector<int> vectorInDi=neighborArrayVector[1];
				vectorInDi.resize(di._dims.size(),0);
				di.indexWithDelta(dataIndex, currentCell, vectorInDi);
				unsigned verbatimIndex;
				#pragma omp atomic read seq_cst
				verbatimIndex=importDataIndex[dataIndex];
				SamplingModule::matchLocation verbatimRecord;
				verbatimRecord.TI=verbatimIndex%TIs.size();
				std::vector<int> reverseVector=neighborArrayVector[1];
				for (size_t i = 0; i < reverseVector.size(); ++i)
				{
					reverseVector[i]*=-1;
				}
				TIs[verbatimRecord.TI].indexWithDelta(verbatimRecord.index, verbatimIndex/TIs.size(), reverseVector);
				importIndexs=samplingModule.distribution(neighborArrayVector,neighborValueArrayVector,localSeed,verbatimRecord, 0.f, moduleID,fullStationary,0, localk, combinatoryIdx % TIs.size(),(kii ? &(kernels[kernelImageIndex]):nullptr));
			}else if(withDataInCenter){
				SamplingModule::matchLocation verbatimRecord;
				verbatimRecord.TI=TIs.size();
				importIndexs=samplingModule.distribution(neighborArrayVector,neighborValueArrayVector,localSeed,verbatimRecord, 0.f, moduleID,fullStationary,0, localk, combinatoryIdx % TIs.size(),(kii ? &(kernels[kernelImageIndex]):nullptr));
			}
			importIndexs4EachDim[combinatoryIdx]=importIndexs;
		}

		//int sumElement=0;
		std::vector<float> avergaeOverDim(categoriesValues[0].size(),0);
		std::vector<float> avergaeMarginal(categoriesValues[0].size(),0);
		
		int numberOfDim=0;
		float minDist=*(std::min_element(distFrist4EachDim.begin(),distFrist4EachDim.end()));
		for (int i = 0; i <importIndexs4EachDim.size() ; ++i)
		{
			//if(distFrist4EachDim[i]>minDist)continue;
			numberOfDim+=importIndexs4EachDim[i].size()>0;
			for (int j = 0; j < importIndexs4EachDim[i].size(); ++j)
			{
				SamplingModule::matchLocation importIndex=importIndexs4EachDim[i][j];
				float val=TIs[importIndex.TI]._data[importIndex.index];
				
				for (int k = 0; k < categoriesValues[0].size(); ++k)
				{
					avergaeOverDim[k]+=(val==categoriesValues[0][k]);
				}
				//sumElement+=1;
			}
		}

		for (int i = 0; i <marginals.size() ; ++i)
		{
			for (int k = 0; k < categoriesValues[0].size(); ++k)
			{
				avergaeMarginal[k]+=marginals[i][0][k];
			}
		}

		if(numberOfDim==0){
			avergaeOverDim=avergaeMarginal;
		}
		
		for (int i = 0; i < avergaeOverDim.size(); ++i)
		{
			avergaeOverDim[i]=sqrt(pow(avergaeOverDim[i]/avergaeMarginal[i],3.0))*avergaeMarginal[i];
			//avergaeOverDim[i]=avergaeOverDim[i]/avergaeMarginal[i];
		}

		std::transform(avergaeOverDim.begin(), avergaeOverDim.end(), avergaeOverDim.begin(),
			std::bind(std::divides<float>(), std::placeholders::_1, std::accumulate(avergaeOverDim.begin(), avergaeOverDim.end(),0.f)));


		//Sample

		float cumulate=0.f;
		int classIndex=0;
		for (int i = 0; i < avergaeOverDim.size(); ++i)
		{
			cumulate+=avergaeOverDim[i];
			classIndex+=(cumulate<localSeed);
		}

		if(std::isnan(di._data[currentCell])||forceSimulation){
			#pragma omp atomic write seq_cst
			di._data[currentCell]=categoriesValues[0][classIndex];
			if(updateCallback){
				updateCallback(g2s_simulation_update_kind::Full, static_cast<g2s_path_index_t>(currentCell), 0, updateCallbackUserData);
			}
		}

		if(indexPath%(numberOfPointToSimulate/100)==0)fprintf(logFile, "progress : %.2f%%\n",float(indexPath)/numberOfPointToSimulate*100);
	}

	if(localPosteriorPathAllocated){
		free(posteriorPath);
	}
}


#endif // SIMULATION_AUGMENTED_DIMENTIONALITY_HPP
