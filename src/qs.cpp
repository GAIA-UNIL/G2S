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

#include <iostream>
#include <cmath>
#include <random>
#include <algorithm>
#include <limits>

#include <thread>
#include <atomic>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <cstdint>
#include <cstring>

#include "utils.hpp"
#include "DataImage.hpp"
#ifndef G2S_BROWSER_BUILD
#include "jobManager.hpp"
#else
typedef unsigned jobIdType;
#endif
#include "qsCore.hpp"

#include "sharedMemoryManager.hpp"
#include "CPUThreadDevice.hpp"
#ifdef WITH_OPENCL
#include "OpenCLGPUDevice.hpp"
#endif
// #ifdef WITH_CUDA
// 	#include <cuda_runtime.h>
// 	#include "NvidiaGPUAcceleratorDevice.hpp"
// #endif // WITH_CUDA
#include <dlfcn.h>


#include "CPUThreadAcceleratorDevice.hpp"

#include "simulation.hpp"
#include "simulationAugmentedDim.hpp"
#include "quantileSamplingModule.hpp"
#include "jobReporting.hpp"
#include "qsDistributedUtils.hpp"
#include "qsPaddingUtils.hpp"
#include "qsTransformUtils.hpp"
#ifdef G2S_QS_DISTRIBUTED
#include <zmq.hpp>
#endif

enum simType
{
	vectorSim,
	fullSim,
	augmentedDimSim
};

#ifdef G2S_QS_DISTRIBUTED
struct QsDistributedSendContext{
	g2s::DataImage* di=nullptr;
	g2s_path_index_t* posteriorPath=nullptr;
	size_t posteriorPathSize=0;
	jobIdType jobId=jobIdType(-1);
	FILE* reportFile=nullptr;
	unsigned long long progressTotal=0ULL;
	std::atomic<unsigned long long> progressCompleted;
	std::atomic<int> progressLastPrintedPercent;
	std::mutex queueMutex;
	std::condition_variable queueCv;
	std::deque<std::vector<unsigned char> > queue;
	QsDistributedSendContext():
		progressCompleted(0ULL),
		progressLastPrintedPercent(-1){}
};

struct QsDistributedReceiveStats{
	std::atomic<unsigned long long> vectorMessageCount;
	std::atomic<unsigned long long> fullMessageCount;
	std::atomic<unsigned long long> invalidMessageCount;
	QsDistributedReceiveStats():
		vectorMessageCount(0),
		fullMessageCount(0),
		invalidMessageCount(0){}
};

struct QsDistributedGlobalToLocalEntry{
	g2s_path_index_t globalPathIndex=g2s_path_index_t(0);
	g2s_path_index_t localIndex=g2s_path_index_t(0);
};

struct QsDistributedLookupState{
	size_t ownerCount=0;
	std::vector<std::vector<QsDistributedGlobalToLocalEntry> > vectorTableByOwner;
	std::vector<std::vector<QsDistributedGlobalToLocalEntry> > fullTableByOwner;
	std::vector<size_t> vectorCursorByOwner;
	std::vector<size_t> fullCursorByOwner;
};

template<typename TValue>
inline void appendRawBytes(std::vector<unsigned char>& payload, const TValue& value){
	const unsigned char* rawValue=reinterpret_cast<const unsigned char*>(&value);
	payload.insert(payload.end(),rawValue,rawValue+sizeof(TValue));
}

template<typename TValue>
inline bool readRawBytes(const unsigned char* rawData, size_t rawSize, size_t& offset, TValue& outValue){
	if(offset+sizeof(TValue)>rawSize){
		return false;
	}
	memcpy(&outValue,rawData+offset,sizeof(TValue));
	offset+=sizeof(TValue);
	return true;
}

inline bool findLookupEntryWithCursor(
	const std::vector<QsDistributedGlobalToLocalEntry>& table,
	size_t& cursor,
	g2s_path_index_t globalPathIndex,
	g2s_path_index_t& localIndexOut){
	if(table.empty()){
		return false;
	}
	if(cursor>=table.size()){
		cursor=table.size()-1;
	}

	size_t index=cursor;
	if(table[index].globalPathIndex<=globalPathIndex){
		while(index+1<table.size() && table[index].globalPathIndex<globalPathIndex){
			++index;
		}
		if(table[index].globalPathIndex==globalPathIndex){
			cursor=index;
			localIndexOut=table[index].localIndex;
			return true;
		}
		if(index>0){
			while(index>0 && table[index].globalPathIndex>globalPathIndex){
				--index;
			}
			if(table[index].globalPathIndex==globalPathIndex){
				cursor=index;
				localIndexOut=table[index].localIndex;
				return true;
			}
		}
		return false;
	}

	while(index>0 && table[index].globalPathIndex>globalPathIndex){
		--index;
	}
	if(table[index].globalPathIndex==globalPathIndex){
		cursor=index;
		localIndexOut=table[index].localIndex;
		return true;
	}
	return false;
}

inline bool isPaddedCellIndex(unsigned cellIndex,
	const std::vector<unsigned>& paddedDims,
	const std::vector<unsigned>& spatialPadding,
	const std::vector<unsigned>& outputDims){
	const std::vector<unsigned> coord=qs_padding_utils::indexToCoord(cellIndex,paddedDims);
	for (size_t dim = 0; dim < coord.size(); ++dim)
	{
		const unsigned centerBegin=spatialPadding[dim];
		const unsigned centerEnd=spatialPadding[dim]+outputDims[dim];
		if(coord[dim]<centerBegin || coord[dim]>=centerEnd){
			return true;
		}
	}
	return false;
}

inline void buildDistributedLookupTables(g2s::DataImage& di,
	const std::vector<g2s_path_index_t>& posteriorPath,
	bool fullSimulation,
	bool usePaddedDomain,
	const std::vector<unsigned>& spatialPadding,
	const std::vector<unsigned>& outputDims,
	bool forceSimulation,
	size_t ownerCount,
	QsDistributedLookupState& lookupState){
	lookupState.ownerCount=ownerCount;
	lookupState.vectorTableByOwner.clear();
	lookupState.fullTableByOwner.clear();
	lookupState.vectorCursorByOwner.clear();
	lookupState.fullCursorByOwner.clear();
	if(ownerCount==0 || !usePaddedDomain){
		return;
	}
	if(di._dims.size()!=spatialPadding.size() || di._dims.size()!=outputDims.size()){
		return;
	}
	lookupState.vectorTableByOwner.resize(ownerCount);
	lookupState.fullTableByOwner.resize(ownerCount);

	const g2s_path_index_t maxPosteriorValue=std::numeric_limits<g2s_path_index_t>::max();
	const unsigned cellCount=di.dataSize()/di._nbVariable;

	if(fullSimulation){
		if(posteriorPath.size()!=di.dataSize()){
			return;
		}
		for (unsigned cell = 0; cell < cellCount; ++cell)
		{
			if(!isPaddedCellIndex(cell,di._dims,spatialPadding,outputDims)){
				continue;
			}
			for (unsigned variable = 0; variable < di._nbVariable; ++variable)
			{
				const unsigned scalarIndex=cell*di._nbVariable+variable;
				// Do not classify hard data from path value alone: in distributed mode,
				// globalPathIndex==0 can be a valid simulated index (owner 0, first rank).
				// Filter hard data from DI content instead.
				if(!forceSimulation && !std::isnan(di._data[scalarIndex])){
					continue;
				}
				const g2s_path_index_t globalPathIndex=posteriorPath[scalarIndex];
				if(globalPathIndex==maxPosteriorValue){
					continue;
				}
				const size_t owner=static_cast<size_t>(globalPathIndex%g2s_path_index_t(ownerCount));
				lookupState.fullTableByOwner[owner].push_back({globalPathIndex,static_cast<g2s_path_index_t>(scalarIndex)});
			}
		}
	}else{
		if(posteriorPath.size()!=cellCount){
			return;
		}
		for (unsigned cell = 0; cell < cellCount; ++cell)
		{
			if(!isPaddedCellIndex(cell,di._dims,spatialPadding,outputDims)){
				continue;
			}
			// Same rule as full-sim: skip hard-data cells based on DI, not on
			// global path value, to avoid dropping valid global index 0 updates.
			if(!forceSimulation){
				bool withNan=false;
				for (unsigned variable = 0; variable < di._nbVariable; ++variable)
				{
					withNan|=std::isnan(di._data[cell*di._nbVariable+variable]);
				}
				if(!withNan){
					continue;
				}
			}
			const g2s_path_index_t globalPathIndex=posteriorPath[cell];
			if(globalPathIndex==maxPosteriorValue){
				continue;
			}
			const size_t owner=static_cast<size_t>(globalPathIndex%g2s_path_index_t(ownerCount));
			lookupState.vectorTableByOwner[owner].push_back({globalPathIndex,static_cast<g2s_path_index_t>(cell)});
		}
	}

	auto sortAndUnique=[](std::vector<std::vector<QsDistributedGlobalToLocalEntry> >& tableByOwner){
		for (size_t owner = 0; owner < tableByOwner.size(); ++owner)
		{
			std::vector<QsDistributedGlobalToLocalEntry>& table=tableByOwner[owner];
			std::sort(table.begin(),table.end(),[](const QsDistributedGlobalToLocalEntry& left,
				const QsDistributedGlobalToLocalEntry& right){
				return left.globalPathIndex<right.globalPathIndex;
			});
			table.erase(std::unique(table.begin(),table.end(),[](const QsDistributedGlobalToLocalEntry& left,
				const QsDistributedGlobalToLocalEntry& right){
				return left.globalPathIndex==right.globalPathIndex;
			}),table.end());
		}
	};

	sortAndUnique(lookupState.vectorTableByOwner);
	sortAndUnique(lookupState.fullTableByOwner);
	lookupState.vectorCursorByOwner.assign(ownerCount,0);
	lookupState.fullCursorByOwner.assign(ownerCount,0);
}

static void enqueueDistributedSimulationUpdate(g2s_simulation_update_kind kind,
	g2s_path_index_t localIndex, unsigned variableIndex, void* userData){
	(void)variableIndex;
	QsDistributedSendContext* sendContext=static_cast<QsDistributedSendContext*>(userData);
	if(sendContext==nullptr || sendContext->di==nullptr || sendContext->posteriorPath==nullptr){
		return;
	}
	if(static_cast<size_t>(localIndex)>=sendContext->posteriorPathSize){
		return;
	}

	const g2s_path_index_t globalPathIndex=sendContext->posteriorPath[localIndex];
	if(globalPathIndex==std::numeric_limits<g2s_path_index_t>::max()){
		return;
	}

	std::vector<unsigned char> payload;
	payload.reserve(1+sizeof(g2s_path_index_t)+sizeof(uint32_t)+sendContext->di->_nbVariable*sizeof(float));
	payload.push_back(static_cast<unsigned char>(kind));
	appendRawBytes(payload,globalPathIndex);

	if(kind==g2s_simulation_update_kind::Vector){
		const uint32_t valueCount=static_cast<uint32_t>(sendContext->di->_nbVariable);
		appendRawBytes(payload,valueCount);
		const float* valuePtr=sendContext->di->_data+static_cast<size_t>(localIndex)*sendContext->di->_nbVariable;
		const unsigned char* rawValues=reinterpret_cast<const unsigned char*>(valuePtr);
		payload.insert(payload.end(),rawValues,rawValues+sizeof(float)*valueCount);
	}else{
		const float value=sendContext->di->_data[localIndex];
		appendRawBytes(payload,value);
	}

	{
		std::lock_guard<std::mutex> queueLock(sendContext->queueMutex);
		sendContext->queue.push_back(std::move(payload));
	}
	sendContext->queueCv.notify_one();

	if(sendContext->reportFile!=nullptr && sendContext->progressTotal>0ULL){
		unsigned long long completed=sendContext->progressCompleted.fetch_add(1ULL,std::memory_order_relaxed)+1ULL;
		if(completed>sendContext->progressTotal){
			completed=sendContext->progressTotal;
		}
		const int progressPercent=static_cast<int>((100.0*static_cast<double>(completed))/static_cast<double>(sendContext->progressTotal));
		int previousPercent=sendContext->progressLastPrintedPercent.load(std::memory_order_relaxed);
		while(progressPercent>previousPercent &&
			!sendContext->progressLastPrintedPercent.compare_exchange_weak(previousPercent,progressPercent,std::memory_order_relaxed)){
		}
		if(progressPercent>previousPercent){
			fprintf(sendContext->reportFile, "progress : %.2f%%\n",
				100.0*static_cast<double>(completed)/static_cast<double>(sendContext->progressTotal));
		}
	}
}
#endif


void printHelp(){
	printf ("QuickSampling (qs)\n");
	printf ("Required: -ti <training image> -di <destination image> -dt <types> -k <candidates> -n <neighbors>\n");
	printf ("Common: -ki <kernel> -sp <path> -s <seed> -j <threads> -fs --forceSimulation -cti -csim\n");
	printf ("Mismatch of continuous variables (one value for all variables, or one per variable):\n");
	printf ("  -norm <1|2 ...>      2: squared difference, L2 (default); 1: absolute difference, L1, as a cosine expansion\n");
	printf ("  -l1k <K ...>         number of harmonics of the L1 expansion (default 3); cost: 2K FFTs per node instead of 2\n");
	printf ("  -l1w <fourier|minimax ...>  weights of the harmonics: fourier (default, lower bound of L1) or minimax (smallest maximum error)\n");
	printf ("  -l1r <min:max|auto ...>     range normalised to [0,1] (default auto: TI and conditioning data); values outside are clamped;\n");
	printf ("                       write a negative minimum with a leading colon, e.g. :-2.5:4\n");
	printf ("Local controls: -ii <ti index map> -ni <neighbor-count map> -kii <kernel-index map> -kvi <candidate-count map>\n");
	printf ("Deterministic search-pattern transforms, CPU only:\n");
	printf ("  -rmi <rotation map>  2D: 1 channel angle in radians; 3D: 4 channels quaternion (qx,qy,qz,qw)\n");
	printf ("  -smi <scale map>     1 channel strictly positive isotropic scale; invalid node values use identity scale\n");
	printf ("Transforms are applied to neighborhood offsets before candidate search: scale, rotate, nearest-neighbor rounding.\n");
}

int g2sQsProgramMain(int argc, char const *argv[]) {

	std::multimap<std::string, std::string> arg=g2s::argumentReader(argc,argv);

	char logFileName[2048]={0};
	std::vector<std::string> sourceFileNameVector;
	std::string targetFileName;
	std::vector<std::string> kernelFileName;
	std::string simulationPathFileName;
	std::string idImagePathFileName;

	std::string numberOfNeigboursFileName;
	std::string kernelIndexImageFileName;
	std::string kValueImageFileName;
	std::string rotationMapFileName;
	std::string scaleMapFileName;

	std::string outputFilename;
	std::string outputIndexFilename;


	jobIdType uniqueID=-1;
	bool run=true;
	QsDistributedOptions distributedOptions;
	g2s_simulation_update_callback_t simulationUpdateCallback=nullptr;
	void* simulationUpdateCallbackUserData=nullptr;
#ifdef G2S_QS_DISTRIBUTED
	std::unique_ptr<zmq::context_t> distributedContext;
	std::unique_ptr<zmq::socket_t> distributedXpubSocket;
	std::unique_ptr<zmq::socket_t> distributedSubSocket;
	std::thread distributedPublisherThread;
	std::thread distributedNeighborReceiverThread;
	std::atomic<bool> distributedPublisherStop(false);
	std::atomic<bool> distributedNeighborReceiverStop(false);
	QsDistributedSendContext distributedSendContext;
	QsDistributedReceiveStats distributedReceiveStats;
	QsDistributedLookupState distributedLookupState;
#endif


	// manage report file
	FILE *reportFile=NULL;
	if (arg.count("-r") > 1)
	{
		fprintf(stderr,"only one rapport file is possible\n");
		run=false;
	}else{
		if(arg.count("-r") ==1){
			strcpy(logFileName,(arg.find("-r")->second).c_str());
			reportFile=g2s::reporting::openReportFile((arg.find("-r")->second).c_str(), uniqueID);
			if (reportFile==NULL){
				fprintf(stderr,"Impossible to open the rapport file\n");
				run=false;
			}
		}
	}
	arg.erase("-r");
	if(reportFile==NULL){
		reportFile=stderr;
	}

	if ((arg.count("-h") == 1)|| (arg.count("--help") == 1))
	{
		printHelp();
		return 0;
	}

	if (arg.count("-id") == 1)
	{
		const long parsedId=atol((arg.find("-id")->second).c_str());
		if(parsedId>=0){
			uniqueID=static_cast<jobIdType>(parsedId);
		}
	}
	arg.erase("-id");
	if(reportFile!=nullptr){
		g2s::reporting::markStarted(reportFile, "qs");
	}

	for (int i = 0; i < argc; ++i)
	{
		fprintf(reportFile,"%s ",argv[i]);
	}
	fprintf(reportFile,"\n");

	// LOOK FOR STANDARD PARAMETER

	unsigned nbThreads=1;
	unsigned nbThreadsOverTi=1;
	unsigned nbThreadsLastLevel=1;
	unsigned totalNumberOfThreadVailable=1;
	bool verbose=false;


	#if _OPENMP
	totalNumberOfThreadVailable=omp_get_max_threads();
	#endif	

	if (arg.count("-j") >= 1)
	{
		std::multimap<std::string, std::string>::iterator jobsString=arg.lower_bound("-j");

		if(jobsString!=arg.upper_bound("-j")){
			float nbThreadsLoc=atof((jobsString->second).c_str());
			if(std::roundf(nbThreadsLoc) != nbThreadsLoc){
				nbThreadsLoc=std::max(std::floor(nbThreadsLoc*totalNumberOfThreadVailable),1.f);
			}
			nbThreads=(int)(nbThreadsLoc);
			++jobsString;
		}
		if(jobsString!=arg.upper_bound("-j")){
			float nbThreadsOverTiLoc=atof((jobsString->second).c_str());
			if(std::roundf(nbThreadsOverTiLoc) != nbThreadsOverTiLoc){
				nbThreadsOverTiLoc=std::max(std::floor(nbThreadsOverTiLoc*totalNumberOfThreadVailable),1.f);
			}
			nbThreadsOverTi=(int)(nbThreadsOverTiLoc);
			++jobsString;
		}
		if(jobsString!=arg.upper_bound("-j")){
			float nbThreadsLastLevelLoc=atof((jobsString->second).c_str());
			if(std::roundf(nbThreadsLastLevelLoc) != nbThreadsLastLevelLoc){
				nbThreadsLastLevelLoc=std::max(std::floor(nbThreadsLastLevelLoc*totalNumberOfThreadVailable),1.f);
			}
			nbThreadsLastLevel=(int)(nbThreadsLastLevelLoc);
			++jobsString;
		}
	}
	arg.erase("-j");

	if (arg.count("--jobs") >= 1)
	{
		std::multimap<std::string, std::string>::iterator jobsString=arg.lower_bound("--jobs");
		if(jobsString!=arg.upper_bound("--jobs")){
			float nbThreadsLoc=atof((jobsString->second).c_str());
			if(std::roundf(nbThreadsLoc) != nbThreadsLoc){
				nbThreadsLoc=std::max(std::floor(nbThreadsLoc*totalNumberOfThreadVailable),1.f);
			}
			nbThreads=(int)(nbThreadsLoc);
			++jobsString;
		}
		if(jobsString!=arg.upper_bound("--jobs")){
			float nbThreadsOverTiLoc=atof((jobsString->second).c_str());
			if(std::roundf(nbThreadsOverTiLoc) != nbThreadsOverTiLoc){
				nbThreadsOverTiLoc=std::max(std::floor(nbThreadsOverTiLoc*totalNumberOfThreadVailable),1.f);
			}
			nbThreadsOverTi=(int)(nbThreadsOverTiLoc);
			++jobsString;
		}
		if(jobsString!=arg.upper_bound("--jobs")){
			float nbThreadsLastLevelLoc=atof((jobsString->second).c_str());
			if(std::roundf(nbThreadsLastLevelLoc) != nbThreadsLastLevelLoc){
				nbThreadsLastLevelLoc=std::max(std::floor(nbThreadsLastLevelLoc*totalNumberOfThreadVailable),1.f);
			}
			nbThreadsLastLevel=(int)(nbThreadsLastLevelLoc);
			++jobsString;
		}
	}
	arg.erase("--jobs");

	if(nbThreads<1)
	#if _OPENMP
		nbThreads=totalNumberOfThreadVailable;
	#else
	nbThreads=1;
	#endif

	if ((arg.count("-h") == 1)|| (arg.count("--help") == 1))
	{
		printHelp();
		return 0;
	}
	arg.erase("-h");

	if ((arg.count("-v") == 1) || (arg.count("--verbose") == 1))
	{
		verbose=true;
	}
	arg.erase("--verbose");






	// LOOK FOR DATA FILES
	//look for training images
	if (arg.count("-ti") > 0)
	{
		std::multimap<std::string, std::string>::iterator it;
		for (it=arg.equal_range("-ti").first; it!=arg.equal_range("-ti").second; ++it)
		{
			sourceFileNameVector.push_back(it->second);
		}
	}else{	
		fprintf(reportFile,"error source\n");
		run=false;
	}
	arg.erase("-ti");

	//look for destination images (hard data)
	if (arg.count("-di") ==1)
	{
		targetFileName=arg.find("-di")->second;
	}else{	
		fprintf(reportFile,"error target\n");
		run=false;
	}
	arg.erase("-di");

	//look for -ki			: kernel image 
	if (arg.count("-ki") > 0)
	{
		std::multimap<std::string, std::string>::iterator it;
		for (it=arg.equal_range("-ki").first; it!=arg.equal_range("-ki").second; ++it)
		{
			kernelFileName.push_back(it->second);
		}
	}else{	
		fprintf(reportFile,"non critical error : no kernel \n");
	}
	arg.erase("-ki");

	//look for -sp			: simulation path 
	if (arg.count("-sp") ==1)
	{
		simulationPathFileName=arg.find("-sp")->second;
	}else{	
		fprintf(reportFile,"non critical error : no simulation path\n");
	}
	arg.erase("-sp");

	bool useUniqueTI4Sampling=false;
	//look for -ii			: image of training index
	if (arg.count("-ii") ==1)
	{
		idImagePathFileName=arg.find("-ii")->second;
		useUniqueTI4Sampling=true;
	}
	arg.erase("-ii");

	//look for -ni			: image of neigbours
	if (arg.count("-ni") ==1)
	{
		numberOfNeigboursFileName=arg.find("-ni")->second;
	}
	arg.erase("-ni");

	//look for -ni			: image of neigbours
	if (arg.count("-kii") ==1)
	{
		kernelIndexImageFileName=arg.find("-kii")->second;
	}
	arg.erase("-kii");

	//look for -ni			: image of neigbours
	if (arg.count("-kvi") ==1)
	{
		kValueImageFileName=arg.find("-kvi")->second;
	}
	arg.erase("-kvi");

	if (arg.count("-rmi") >1)
	{
		fprintf(reportFile,"only one rotation map input (-rmi) is possible\n");
		run=false;
	}else if (arg.count("-rmi") ==1)
	{
		rotationMapFileName=arg.find("-rmi")->second;
		if(rotationMapFileName.empty()){
			fprintf(reportFile,"transform map error: -rmi requires a rotation map value\n");
			run=false;
		}
	}
	arg.erase("-rmi");

	if (arg.count("-smi") >1)
	{
		fprintf(reportFile,"only one scale map input (-smi) is possible\n");
		run=false;
	}else if (arg.count("-smi") ==1)
	{
		scaleMapFileName=arg.find("-smi")->second;
		if(scaleMapFileName.empty()){
			fprintf(reportFile,"transform map error: -smi requires a scale map value\n");
			run=false;
		}
	}
	arg.erase("-smi");
	parseDistributedCliArgs(arg, distributedOptions);



	// LOOK FOR OUTPUT
	if (arg.count("-o") ==1)
	{
		outputFilename=arg.find("-o")->second;
		run=false;
	}else{
		outputFilename=std::to_string(uniqueID);
		outputIndexFilename=std::string("id_")+std::to_string(uniqueID);
	}
	arg.erase("-o");

	if (arg.count("-oi") ==1)
	{
		outputIndexFilename=arg.find("-oi")->second;
	}
	arg.erase("-oi");

	

	// autoSave
	unsigned interval=0;
	jobIdType previousID=0;
	if (arg.count("-as") >0)
	{
		std::multimap<std::string, std::string>::iterator autoSaveParam=arg.lower_bound("-as");
		if(autoSaveParam!=arg.upper_bound("-as")){
			interval=atoi((autoSaveParam->second).c_str());
			++autoSaveParam;
		}
		if(autoSaveParam!=arg.upper_bound("-as")){
			previousID=atol((autoSaveParam->second).c_str());
			++autoSaveParam;
		}
	}
	arg.erase("-as");


	// LOOK FOR SETINGS
	bool noVerbatim=false;
	bool fullStationary=false;
	
	std::vector<unsigned> nbNeighbors;						// number of nighbors QS, DS ...
	float mer=std::nanf("0");				// maximum exploration ratio, called f in ds
	float nbCandidate=std::nanf("0");		// 1/f for QS
	unsigned seed=std::chrono::high_resolution_clock::now().time_since_epoch().count();
	unsigned baseSeed=seed;
	g2s::DistanceType searchDistance=g2s::EUCLIDIEN;
	bool requestFullSimulation=false;
	bool considerTiAsCircular=false;
	bool circularSimulation=false;
	bool augmentedDimensionSimulation=false;
	bool forceSimulation=false;
	bool maxNK=false;
	bool withPathOptim=false;

	if (arg.count("-nV") == 1)
	{
		noVerbatim=true;
	}
	arg.erase("-nV");

	if (arg.count("-fs") == 1)
	{
		requestFullSimulation=true;
	}
	arg.erase("-fs");

	if (arg.count("-f") == 1)
	{
		mer=atof((arg.find("-f")->second).c_str());
	}
	arg.erase("-f");

	if (arg.count("-mer") == 1)
	{
		mer=atof((arg.find("-mer")->second).c_str());
	}
	arg.erase("-mer");

	if (arg.count("-k") == 1)
	{
		nbCandidate=atof((arg.find("-k")->second).c_str());
	}
	arg.erase("-k");

	if (arg.count("-n") >= 1)
	{
		for (auto val=arg.lower_bound("-n"); val!=arg.upper_bound("-n"); val++){
			nbNeighbors.push_back(atoi((val->second).c_str()));
		}
	}
	arg.erase("-n");

	if (arg.count("-s") == 1)
	{
		seed=atoi((arg.find("-s")->second).c_str());
	}
	arg.erase("-s");
	baseSeed=seed;

	if (arg.count("--forceSimulation") == 1)
	{
		forceSimulation=true;
	}
	arg.erase("--forceSimulation");

	if (arg.count("-wd") == 1)
	{
		searchDistance=g2s::KERNEL;
	}
	arg.erase("-wd");

	if (arg.count("-ed") == 1)
	{
		searchDistance=g2s::EUCLIDIEN;
	}
	arg.erase("-ed");

	if (arg.count("-md") == 1)
	{
		searchDistance=g2s::MANAHTTAN;
	}
	arg.erase("-md");

	if (arg.count("-fastAndRisky") == 1)
	{
		fullStationary=true;
	}
	arg.erase("-fastAndRisky");
	if (arg.count("-far") == 1)
	{
		fullStationary=true;
	}
	arg.erase("-far");

	if (arg.count("-cti") == 1)
	{
		considerTiAsCircular=true;
	}
	arg.erase("-cti");

	if (arg.count("-csim") == 1)
	{
		circularSimulation=true;
	}
	arg.erase("-csim");

	if (arg.count("-adsim") == 1)
	{
		augmentedDimensionSimulation=true;
	}
	arg.erase("-adsim");

	if (arg.count("-maxNK") == 1)
	{
		maxNK=true;
	}
	arg.erase("-maxNK");

	if (arg.count("-wPO") == 1)
	{
		withPathOptim=true;
	}
	arg.erase("-wPO");

	// mismatch of the continuous variables: -norm, with the settings of the L1 cosine expansion
	// each of them takes one value for all the variables, or one value per variable
	std::vector<bool> l1RequestVector;				// -norm : true -> L1, false -> L2
	std::vector<unsigned> l1HarmonicsVector;			// -l1k
	std::vector<g2s::L1WeightType> l1WeightTypeVector;	// -l1w
	std::vector<bool> l1RangeIsAutoVector;				// -l1r
	std::vector<std::pair<float,float> > l1RangeVector;

	for (auto val=arg.lower_bound("-norm"); val!=arg.upper_bound("-norm"); val++){
		std::string value=val->second;
		if(!value.empty() && (value[0]=='L' || value[0]=='l')) value=value.substr(1);
		char* endOfValue=nullptr;
		const float norm=strtof(value.c_str(),&endOfValue);
		if(value.empty() || *endOfValue!='\0' || (norm!=1.f && norm!=2.f)){
			fprintf(reportFile,"-norm : '%s' is not valid, use 1 (L1) or 2 (L2)\n",val->second.c_str());
			run=false;
			continue;
		}
		l1RequestVector.push_back(norm==1.f);
	}
	arg.erase("-norm");

	for (auto val=arg.lower_bound("-l1k"); val!=arg.upper_bound("-l1k"); val++){
		char* endOfValue=nullptr;
		const float numberOfHarmonics=strtof(val->second.c_str(),&endOfValue);
		if(val->second.empty() || *endOfValue!='\0' || numberOfHarmonics<1.f || numberOfHarmonics>1024.f || std::floor(numberOfHarmonics)!=numberOfHarmonics){
			fprintf(reportFile,"-l1k : '%s' is not valid, use an integer number of harmonics >= 1\n",val->second.c_str());
			run=false;
			continue;
		}
		l1HarmonicsVector.push_back(unsigned(numberOfHarmonics));
	}
	arg.erase("-l1k");

	for (auto val=arg.lower_bound("-l1w"); val!=arg.upper_bound("-l1w"); val++){
		if(val->second=="fourier"){
			l1WeightTypeVector.push_back(g2s::L1_FOURIER);
		}else if(val->second=="minimax"){
			l1WeightTypeVector.push_back(g2s::L1_MINIMAX);
		}else{
			fprintf(reportFile,"-l1w : '%s' is not valid, use fourier or minimax\n",val->second.c_str());
			run=false;
		}
	}
	arg.erase("-l1w");

	for (auto val=arg.lower_bound("-l1r"); val!=arg.upper_bound("-l1r"); val++){
		if(val->second=="auto"){
			l1RangeIsAutoVector.push_back(true);
			l1RangeVector.push_back(std::make_pair(0.f,1.f));
			continue;
		}
		// min:max, with an optional leading colon that protects a negative minimum from being read as a flag
		std::string value=val->second;
		if(!value.empty() && value[0]==':') value=value.substr(1);
		const size_t separator=value.find(':');
		char* endOfMin=nullptr;
		char* endOfMax=nullptr;
		float rangeMin=std::nanf("0");
		float rangeMax=std::nanf("0");
		if(separator!=std::string::npos && separator>0 && separator+1<value.size()){
			const std::string minString=value.substr(0,separator);
			const std::string maxString=value.substr(separator+1);
			rangeMin=strtof(minString.c_str(),&endOfMin);
			rangeMax=strtof(maxString.c_str(),&endOfMax);
			if(*endOfMin!='\0' || *endOfMax!='\0') rangeMin=std::nanf("0");
		}
		if(!std::isfinite(rangeMin) || !std::isfinite(rangeMax) || !(rangeMin<rangeMax)){
			fprintf(reportFile,"-l1r : '%s' is not valid, use min:max with min<max, or auto\n",val->second.c_str());
			run=false;
			continue;
		}
		l1RangeIsAutoVector.push_back(false);
		l1RangeVector.push_back(std::make_pair(rangeMin,rangeMax));
	}
	arg.erase("-l1r");

	//add extra paremetre here
	float alpha=0;
	g2s::KernelType kernelTypeForGeneration=g2s::UNIFORM;
	int kernelSize=-1;
	if (arg.count("-kernel") == 1)
	{
		//TODO implement the selecteur 
		// UNIFORM,
		// TRIANGULAR,
		// EXPONENTIAL,
		// EPANECHNIKOV,
		// QUARTIC,
		// TRIWEIGHT,
		// TRICUBE,
		// GAUSSIAN,
		// COSINE,
		// LOGISTIC,
		// SIGMOID,
		// SILVERMAN
	}
	arg.erase("-kernel");
	if (arg.count("-ks") == 1)
	{
		kernelSize=atof((arg.find("-ks")->second).c_str());
	}
	arg.erase("-ks");
	if (arg.count("-alpha") == 1)
	{
		alpha=atof((arg.find("-alpha")->second).c_str());
	}
	arg.erase("-alpha");


	bool withGPU=false;
	if (arg.count("-W_GPU") == 1)
	{
		withGPU=true;//atof((arg.find("-W_GPU")->second).c_str());
	}
	arg.erase("-W_GPU");

	bool withCUDA=false;
	bool cudaRequested=(arg.count("-W_CUDA") >= 1);
	std::vector<int> cudaDeviceList;

	typedef AcceleratorDevice* (*c_NvidiaGPUAcceleratorDevice_t)(int , SharedMemoryManager*, std::vector<g2s::OperationMatrix>, unsigned int, bool , bool );
	c_NvidiaGPUAcceleratorDevice_t NvidiaGPUAcceleratorDevice=nullptr;

	#ifdef WITH_CUDA
	void* g2s_cudaLibrary_handle=nullptr;

	if ((arg.count("-W_CUDA") >= 1))
	{
		g2s_cudaLibrary_handle = dlopen("./g2s_cuda.so", RTLD_LAZY);
		if(g2s_cudaLibrary_handle){
			withCUDA=true;
			typedef void (*g2s_cudaGetDeviceCount_t)(int *);
			g2s_cudaGetDeviceCount_t g2s_cudaGetDeviceCount = reinterpret_cast<g2s_cudaGetDeviceCount_t>(dlsym(g2s_cudaLibrary_handle, "g2s_cudaGetDeviceCount"));
			if(!g2s_cudaGetDeviceCount){
				fprintf(reportFile, "could not load g2s_cudaGetDeviceCount\n");
				withCUDA=false;
			}

			NvidiaGPUAcceleratorDevice = reinterpret_cast<c_NvidiaGPUAcceleratorDevice_t>(dlsym(g2s_cudaLibrary_handle, "c_NvidiaGPUAcceleratorDevice"));
			if(!NvidiaGPUAcceleratorDevice){
				fprintf(reportFile, "could not load NvidiaGPUAcceleratorDevice\n");
				withCUDA=false;
			}

			int cudaDeviceAvailable=0;
			if(g2s_cudaGetDeviceCount){
				g2s_cudaGetDeviceCount(&cudaDeviceAvailable);
			}
			std::multimap<std::string, std::string>::iterator deviceString=arg.lower_bound("-W_CUDA");
			if(deviceString==arg.upper_bound("-W_CUDA")){
				for (int i = 0; i < cudaDeviceAvailable; ++i)
				{
					cudaDeviceList.push_back(i);
				}
			}
			while(deviceString!=arg.upper_bound("-W_CUDA")){
				int deviceId=atoi((deviceString->second).c_str());
				cudaDeviceList.push_back(deviceId);
				deviceString++;
			}	
		}else{
			std::cout << "Could not load g2s_cuda.so" << '\n';
			fprintf(stderr, "dlopen failed: %s\n", dlerror());
		}
	}
	arg.erase("-W_CUDA");
	#endif


	// precheck | check what is mandatory

	if(nbNeighbors.size()<=0 && numberOfNeigboursFileName.empty()){
		run=false;
		fprintf(reportFile, "%s\n", "number of neighbor parameter not valid" );
	}
	/*if(std::isnan(threshold)){
		run=false;
		fprintf(reportFile, "%s\n", "threshold need to be seted" );
	}*/

	if(std::isnan(mer) && std::isnan(nbCandidate) && kValueImageFileName.empty()){
		run=false;
		fprintf(reportFile, "%s\n", "maximum exploration ratio or numer of candidate need to be seted" );
	}
	if(std::isnan(nbCandidate)){
		nbCandidate=1/mer;
	}
	/*if(std::isnan(narrowness)){
		run=false;
		fprintf(reportFile, "%s\n", "narrowness need to be seted" );
	}*/

#ifndef G2S_QS_DISTRIBUTED
	if(!distributedOptions.jobGridPayload.empty()){
		fprintf(reportFile, "distributed mode error: this build does not support distributed memory. Recompile with make G2S_QS_DISTRIBUTED=1\n");
		run=false;
	}
#else
	if(run && !resolveDistributedJobPosition(reportFile,uniqueID,distributedOptions)){
		run=false;
	}
	if(run && !distributedOptions.jobGridPayload.empty()){
		seed=baseSeed+static_cast<unsigned>(distributedOptions.rowMajorJobPosition);
		fprintf(reportFile, "distributed mode: seed=%u (base=%u + row-major-position=%zu)\n",
			seed,baseSeed,distributedOptions.rowMajorJobPosition);
	}
#endif

	// print all ignored parameters
	for (std::multimap<std::string, std::string>::iterator it=arg.begin(); it!=arg.end(); ++it){
		fprintf(reportFile, "%s %s <== ignored !\n", it->first.c_str(), it->second.c_str());
	}

	if(!run){
		fprintf(reportFile, "simulation interrupted !!\n");
		return 0;
	}

#if _OPENMP
	//omp_set_num_threads(nbThreads);
	//omp_set_nested(true);
	#ifndef G2S_BROWSER_BUILD
	fftwf_init_threads();
	#endif
	omp_set_max_active_levels(3);
	#ifdef WITH_MKL
	mkl_set_num_threads(nbThreadsLastLevel);
	mkl_set_dynamic(false);
	#endif
#endif
	std::mt19937 randomGenerator(seed);

	std::vector<g2s::DataImage > TIs;

	for (size_t i = 0; i < sourceFileNameVector.size(); ++i)
	{
		TIs.push_back(g2s::DataImage::createFromFile(sourceFileNameVector[i]));
		g2s::reporting::logInput(reportFile, "-ti["+std::to_string(i)+"]", sourceFileNameVector[i], TIs.back());
	}

	g2s::DataImage DI=g2s::DataImage::createFromFile(targetFileName);
	g2s::reporting::logInput(reportFile, "-di", targetFileName, DI);

	if(DI._dims.size()<=TIs[0]._dims.size()) // auto desactivate of the dimension augmentation, if the dimension is not good
		augmentedDimensionSimulation=false;
	
	g2s::DataImage simulationPath;
	g2s::DataImage idImage;
	g2s::DataImage numberOfNeigboursImage;
	g2s::DataImage kernelIndexImage;
	g2s::DataImage kValueImage;
	g2s::DataImage rotationMapImage;
	g2s::DataImage scaleMapImage;

	std::vector<g2s::DataImage > kernels;

	for (size_t i = 0; i < kernelFileName.size(); ++i)
	{
		kernels.push_back(g2s::DataImage::createFromFile(kernelFileName[i]));
		if(kernels[i]._dims.size()-1==TIs[0]._dims.size()){
			kernels[i].convertFirstDimInVariable();
		}
		g2s::reporting::logInput(reportFile, "-ki["+std::to_string(i)+"]", kernelFileName[i], kernels.back());
	}

	if(kernels.empty()) {
		std::vector<unsigned> maxSize=TIs[0]._dims;
		if(kernelSize!=-1){
			for (size_t i = 0; i < maxSize.size(); ++i)
			{
				maxSize[i]=kernelSize;
			}
		}else{
			for (size_t j = 0; j < TIs.size(); ++j)
			{
				for (size_t i = 0; i < maxSize.size(); ++i)
				{
					maxSize[i]=std::min(TIs[j]._dims[i]/2+1,maxSize[i]);
				}
			}
		}
		std::vector<float> variableWeight(TIs[0]._nbVariable);
		for (size_t i = 0; i < variableWeight.size(); ++i)
		{
			variableWeight[i]=1;
		}
		std::vector<float> alphas(TIs[0]._nbVariable);
		for (size_t i = 0; i < alphas.size(); ++i)
		{
			alphas[i]=alpha;
		}
		std::vector<g2s::KernelType> kernelsTypeFG(TIs[0]._nbVariable);
		for (size_t i = 0; i < kernelsTypeFG.size(); ++i)
		{
			kernelsTypeFG[i]=kernelTypeForGeneration;
		}
		kernels.push_back(g2s::DataImage::genearteKernel(kernelsTypeFG, maxSize, variableWeight, alphas));
	}

	std::vector<unsigned> outputDims=DI._dims;
	std::vector<unsigned> spatialPadding(outputDims.size(),0);
	for (size_t kernelIndex = 0; kernelIndex < kernels.size(); ++kernelIndex)
	{
		for (size_t dim = 0; dim < std::min(kernels[kernelIndex]._dims.size(),spatialPadding.size()); ++dim)
		{
			spatialPadding[dim]=std::max(spatialPadding[dim],kernels[kernelIndex]._dims[dim]/2);
		}
	}
	const bool usePaddedDomain=qs_padding_utils::hasPadding(spatialPadding);

	std::vector<std::vector<std::vector<int> > > pathPositionArray;
	for (int kernelIndex = 0; kernelIndex < kernels.size(); ++kernelIndex)
	{
		std::vector<std::vector<int> > localPathPosition;
		localPathPosition.push_back(std::vector<int>(0));
		for (size_t i = 0; i < kernels[kernelIndex]._dims.size(); ++i)
		{
			unsigned originalSize=localPathPosition.size();
			int sizeInThisDim=(kernels[kernelIndex]._dims[i]+1)/2;
			localPathPosition.resize(originalSize*(2*sizeInThisDim-1));
			for (unsigned int k = 0; k < originalSize; ++k)
			{
				localPathPosition[k].push_back(0);
			}
			for (int j = 1; j < sizeInThisDim; ++j)
			{
				std::copy ( localPathPosition.begin(), localPathPosition.begin()+originalSize, localPathPosition.begin()+originalSize*(-1+2*j+0) );
				std::copy ( localPathPosition.begin(), localPathPosition.begin()+originalSize, localPathPosition.begin()+originalSize*(-1+2*j+1) );
				for (unsigned int k = originalSize*(-1+2*j+0); k < originalSize*(-1+2*j+1); ++k)
				{
					localPathPosition[k][i]=j;
				}
				for (unsigned int k = originalSize*(-1+2*j+1); k < originalSize*(-1+2*j+2); ++k)
				{
					localPathPosition[k][i]=-j;
				}
			}
		}

		g2s::DataImage weightKernel=kernels[kernelIndex].emptyCopy(true);
		if(searchDistance==g2s::EUCLIDIEN){
			for (unsigned int i = 0; i < weightKernel.dataSize(); ++i)
			{
				weightKernel._data[i]=-weightKernel.distance2ToCenter(i);
			}
		}
		if(searchDistance==g2s::KERNEL){
			unsigned nbV=kernels[kernelIndex]._nbVariable;
			for (unsigned int i = 0; i < weightKernel.dataSize(); ++i)
			{
				for (unsigned int j = 0; j < nbV; ++j)
				{
					if(fabs(kernels[kernelIndex]._data[i*nbV+j])>weightKernel._data[i])weightKernel._data[i]=fabs(kernels[kernelIndex]._data[i*nbV+j]);
				}
			}
		}

		unsigned center=0;
		g2s::DataImage* weightKernelPtr=weightKernel.ptr();
		for (int i =  weightKernelPtr->_dims.size()-1; i>=0 ; i--)
		{
			center=center*weightKernelPtr->_dims[i]+(weightKernelPtr->_dims[i]-1)/2;
		}

		// kernel NaN cleaning, remove all non from neighours to explore.
		auto localKernel=&kernels[kernelIndex];
		#if __cplusplus >= 202002L
		std::erase_if(localPathPosition, [center, localKernel](std::vector<int> &v) {
			unsigned l1;
			unsigned nbV=localKernel->_nbVariable;
			localKernel->indexWithDelta(l1, center, v);
			return std::isnan(localKernel->_data[l1*nbV+0]);
		});
		#else

		auto it = std::remove_if(localPathPosition.begin(), localPathPosition.end(), [center, localKernel](std::vector<int> &v) {
			unsigned l1;
			unsigned nbV=localKernel->_nbVariable;
			localKernel->indexWithDelta(l1, center, v);
			return std::isnan(localKernel->_data[l1*nbV+0]);
		});
		localPathPosition.erase(it, localPathPosition.end());

		#endif

		std::sort(localPathPosition.begin(),localPathPosition.end(),[weightKernelPtr, center](std::vector<int> &a, std::vector<int> &b){
			unsigned l1,l2;
			weightKernelPtr->indexWithDelta(l1, center, a);
			weightKernelPtr->indexWithDelta(l2, center, b);
			return weightKernelPtr->_data[l1] > weightKernelPtr->_data[l2];
		});
		pathPositionArray.push_back(localPathPosition);
	}

	


	/*for (int i = 0; i < 10; ++i)
	{
		for (int k = 0; k < pathPosition[i].size(); ++k)
		{
			fprintf(stderr, "%d ", pathPosition[i][k]);
		}
		unsigned position;
		weightKernelPtr->indexWithDelta(position, center, pathPosition[i]);
		fprintf(stderr, " ==> %f\n",weightKernelPtr->_data[position]);
	}
	fprintf(stderr, "\n\n" );*/

	g2s_path_index_t simulationPathSize=0;
	g2s_path_index_t* simulationPathIndex=nullptr;
	g2s_path_index_t beginPath=0;
	bool fullSimulation=false;

	if(simulationPathFileName.empty()) {  //todo, need to be redesigned to handle augmentedDimensionSimulation
		//fprintf(stderr, "generate simulation path\n");
		if (requestFullSimulation)
		{
			simulationPathSize=DI.dataSize();
			fullSimulation=true;
		}else{
			simulationPathSize=DI.dataSize()/DI._nbVariable;
			fullSimulation=false;
		}
		simulationPathIndex=(g2s_path_index_t *)malloc(sizeof(g2s_path_index_t)*simulationPathSize);
		for (g2s_path_index_t i = 0; i < simulationPathSize; ++i)
		{
			simulationPathIndex[i]=i;
		}

		if (fullSimulation)
		{
			for (g2s_path_index_t i = 0; i < simulationPathSize; ++i)
			{
				if(!std::isnan(DI._data[i])){
					std::swap(simulationPathIndex[beginPath],simulationPathIndex[i]);
					beginPath++;
				}
			}

		}else{
			for (g2s_path_index_t i = 0; i < simulationPathSize; ++i)
			{
				bool valueSeted=true;
				for (unsigned int j = 0; j < DI._nbVariable; ++j)
				{
					if(std::isnan(DI._data[i*DI._nbVariable+j]))valueSeted=false;
				}
				if(valueSeted)
				{
					std::swap(simulationPathIndex[beginPath],simulationPathIndex[i]);
					beginPath++;
				}
			}
		}
		std::shuffle(simulationPathIndex+beginPath, simulationPathIndex + simulationPathSize, randomGenerator );
	}
	else {
		simulationPath=g2s::DataImage::createFromFile(simulationPathFileName);
		g2s::reporting::logInput(reportFile, "-sp", simulationPathFileName, simulationPath);
		simulationPathSize=simulationPath.dataSize();
		bool dimAgree=true;
		fullSimulation=false;
		if(simulationPath._dims.size()!=DI._dims.size()){
			if(simulationPath._dims.size()-1==DI._dims.size()){
				simulationPath.convertFirstDimInVariable();
				fullSimulation=true;
			}else dimAgree=false;
		}
		for (size_t i = 0; i < simulationPath._dims.size(); ++i)
		{
			if(simulationPath._dims[i]!=DI._dims[i])dimAgree=false;
		}
		if(!dimAgree){
			fprintf(reportFile, "%s\n", "dimension between simulation path and destination grid disagree");
			return 0;
		}

		simulationPathIndex=(g2s_path_index_t *)malloc(sizeof(g2s_path_index_t)*simulationPathSize);
		std::iota(simulationPathIndex,simulationPathIndex+simulationPathSize,0);
		float* simulationPathData=simulationPath._data;
		std::sort(simulationPathIndex, simulationPathIndex+simulationPathSize,
			[simulationPathData](g2s_path_index_t i1, g2s_path_index_t i2) {return simulationPathData[i1] < simulationPathData[i2];});

		//Search begin path
		for ( beginPath=0 ; beginPath < simulationPathSize; ++beginPath)
		{
			float value=simulationPathData[simulationPathIndex[beginPath]];
			if((!std::isinf(value))||(value>0)) break;
		}

	}

	g2s::DataImage id=g2s::DataImage::createFromFile(std::string("im_2_")+std::to_string(previousID)+std::string(".auto_bk"));

	if(id._dims.size()<1){
		id=DI.emptyCopy(!fullSimulation);
		id.setEncoding(g2s::DataImage::EncodingType::UInteger);
		memset(id._data,0,sizeof(unsigned)*simulationPathSize);
	}else{
		g2s::reporting::logInput(reportFile, "resume-id", std::string("im_2_")+std::to_string(previousID)+std::string(".auto_bk"), id, "resumed");
		DI=g2s::DataImage::createFromFile(std::string("im_1_")+std::to_string(previousID)+std::string(".auto_bk"));
		g2s::reporting::logInput(reportFile, "resume-di", std::string("im_1_")+std::to_string(previousID)+std::string(".auto_bk"), DI, "resumed");
	}
	
	unsigned* importDataIndex=nullptr;
	float* seedForIndex=( float* )malloc( sizeof(float) * simulationPathSize );
	std::uniform_real_distribution<float> uniformDitributionOverSource(0.f,1.f);

	for (g2s_path_index_t i = 0; i < simulationPathSize; ++i)
	{
		seedForIndex[i]=uniformDitributionOverSource(randomGenerator);
		if(seedForIndex[i]==1.f)seedForIndex[i]=uniformDitributionOverSource(randomGenerator);
	}


	// id Image

	if (!idImagePathFileName.empty())
	{
		idImage=g2s::DataImage::createFromFile(idImagePathFileName);
		g2s::reporting::logInput(reportFile, "-ii", idImagePathFileName, idImage);
	}

	if (!numberOfNeigboursFileName.empty())
	{
		numberOfNeigboursImage=g2s::DataImage::createFromFile(numberOfNeigboursFileName);
		g2s::reporting::logInput(reportFile, "-ni", numberOfNeigboursFileName, numberOfNeigboursImage);
	}

	if (!kernelIndexImageFileName.empty())
	{
		kernelIndexImage=g2s::DataImage::createFromFile(kernelIndexImageFileName);
		g2s::reporting::logInput(reportFile, "-kii", kernelIndexImageFileName, kernelIndexImage);
	}

	if (!kValueImageFileName.empty())
	{
		kValueImage=g2s::DataImage::createFromFile(kValueImageFileName);
		g2s::reporting::logInput(reportFile, "-kvi", kValueImageFileName, kValueImage);

		if(std::isnan(nbCandidate))
			nbCandidate=1.f;

		for (int i = 0; i < kValueImage.dataSize(); ++i)
		{
			nbCandidate=std::max(nbCandidate,kValueImage._data[i]);
		}
	}

	if (!rotationMapFileName.empty())
	{
		rotationMapImage=g2s::DataImage::createFromFile(rotationMapFileName);
		g2s::reporting::logInput(reportFile, "-rmi", rotationMapFileName, rotationMapImage);
	}

	if (!scaleMapFileName.empty())
	{
		scaleMapImage=g2s::DataImage::createFromFile(scaleMapFileName);
		g2s::reporting::logInput(reportFile, "-smi", scaleMapFileName, scaleMapImage);
	}

	outputDims=DI._dims;
	auto normalizeLeadingTransformVariable=[&](g2s::DataImage& image){
		if(!image.isEmpty() && image._nbVariable==1 && image._dims.size()==outputDims.size()+1){
			image.convertFirstDimInVariable();
		}
	};
	normalizeLeadingTransformVariable(rotationMapImage);
	normalizeLeadingTransformVariable(scaleMapImage);

	const bool useRotationMap=!rotationMapImage.isEmpty();
	const bool useScaleMap=!scaleMapImage.isEmpty();
	const bool useTransformMap=useRotationMap || useScaleMap;
	if(!rotationMapFileName.empty() && !useRotationMap){
		fprintf(reportFile, "transform map error: could not load -rmi rotation map\n");
		run=false;
	}
	if(!scaleMapFileName.empty() && !useScaleMap){
		fprintf(reportFile, "transform map error: could not load -smi scale map\n");
		run=false;
	}
	if(useTransformMap){
		const size_t simulationRank=outputDims.size();
		if(simulationRank!=2 && simulationRank!=3){
			fprintf(reportFile, "transform map error: -rmi/-smi are only supported for 2D and 3D simulations, got %zuD\n", simulationRank);
			run=false;
		}
		if(augmentedDimensionSimulation){
			fprintf(reportFile, "transform map error: -rmi/-smi are not supported with -adsim\n");
			run=false;
		}
		if(withGPU || cudaRequested){
			fprintf(reportFile, "transform map error: -rmi/-smi are CPU-only and cannot be combined with -W_GPU or -W_CUDA\n");
			run=false;
		}
		if(useRotationMap){
			if(rotationMapImage._dims!=outputDims){
				fprintf(reportFile, "transform map error: -rmi dimensions must match -di dimensions\n");
				run=false;
			}
			if(simulationRank==2 && rotationMapImage._nbVariable!=1){
				fprintf(reportFile, "transform map error: 2D -rmi requires exactly 1 channel containing radians\n");
				run=false;
			}
			if(simulationRank==3 && rotationMapImage._nbVariable!=4){
				fprintf(reportFile, "transform map error: 3D -rmi requires exactly 4 channels containing quaternion (qx,qy,qz,qw)\n");
				run=false;
			}
		}
		if(useScaleMap){
			if(scaleMapImage._dims!=outputDims){
				fprintf(reportFile, "transform map error: -smi dimensions must match -di dimensions\n");
				run=false;
			}
			if(scaleMapImage._nbVariable!=1){
				fprintf(reportFile, "transform map error: -smi requires exactly 1 channel containing positive isotropic scale values\n");
				run=false;
			}
		}
	}
	if(!run){
		fprintf(reportFile, "simulation interrupted !!\n");
		return 0;
	}
	if(usePaddedDomain){
		fprintf(reportFile,"use padded simulation domain with halos:");
		for (size_t dim = 0; dim < spatialPadding.size(); ++dim)
		{
			fprintf(reportFile," %u",spatialPadding[dim]);
		}
		fprintf(reportFile,"\n");

		DI=qs_padding_utils::padDataImageWithValue(DI,spatialPadding,std::nanf("0"));
		id=qs_padding_utils::padDataImageWithValue(id,spatialPadding,0.f);

		if (!idImage.isEmpty())
		{
			idImage=qs_padding_utils::padDataImageWithValue(idImage,spatialPadding,std::nanf("0"));
		}
		if (!numberOfNeigboursImage.isEmpty())
		{
			numberOfNeigboursImage=qs_padding_utils::padDataImageWithValue(numberOfNeigboursImage,spatialPadding,std::nanf("0"));
		}
		if (!kernelIndexImage.isEmpty())
		{
			kernelIndexImage=qs_padding_utils::padDataImageWithValue(kernelIndexImage,spatialPadding,std::nanf("0"));
		}
		if (!kValueImage.isEmpty())
		{
			kValueImage=qs_padding_utils::padDataImageWithValue(kValueImage,spatialPadding,std::nanf("0"));
		}
		if (!rotationMapImage.isEmpty())
		{
			rotationMapImage=qs_padding_utils::padDataImageWithValue(rotationMapImage,spatialPadding,std::nanf("0"));
		}
		if (!scaleMapImage.isEmpty())
		{
			scaleMapImage=qs_padding_utils::padDataImageWithValue(scaleMapImage,spatialPadding,std::nanf("0"));
		}

		qs_padding_utils::mapSimulationPathToPadded(simulationPathIndex,simulationPathSize,fullSimulation,DI._nbVariable,outputDims,spatialPadding);
	}

	g2s::reporting::logParameter(reportFile, "threads", std::to_string(nbThreads));
	g2s::reporting::logParameter(reportFile, "threads_over_ti", std::to_string(nbThreadsOverTi));
	g2s::reporting::logParameter(reportFile, "threads_last_level", std::to_string(nbThreadsLastLevel));
	g2s::reporting::logParameter(reportFile, "seed", std::to_string(seed));
	g2s::reporting::logParameter(reportFile, "simulation_mode", augmentedDimensionSimulation ? "augmented_dimension" : (fullSimulation ? "full" : "vector"));
	g2s::reporting::logParameter(reportFile, "full_stationary", g2s::reporting::boolString(fullStationary));
	g2s::reporting::logParameter(reportFile, "circular_simulation", g2s::reporting::boolString(circularSimulation));
	g2s::reporting::logParameter(reportFile, "force_simulation", g2s::reporting::boolString(forceSimulation));
	g2s::reporting::logParameter(reportFile, "path_optimization", g2s::reporting::boolString(withPathOptim));
	g2s::reporting::logParameter(reportFile, "use_padded_domain", g2s::reporting::boolString(usePaddedDomain));
	g2s::reporting::logParameter(reportFile, "rotation_map", g2s::reporting::boolString(useRotationMap));
	g2s::reporting::logParameter(reportFile, "scale_map", g2s::reporting::boolString(useScaleMap));
	g2s::reporting::logParameter(reportFile, "deterministic_transforms", g2s::reporting::boolString(useTransformMap));
	g2s::reporting::logParameter(reportFile, "halo_dims", g2s::reporting::joinUnsignedVector(spatialPadding, ","));
	g2s::reporting::logParameter(reportFile, "output_image", outputFilename);
	g2s::reporting::logParameter(reportFile, "output_index", outputIndexFilename);
	g2s::reporting::logParameter(reportFile, "simulation_path_size", std::to_string((unsigned long long)simulationPathSize));

	importDataIndex=(unsigned *)id._data;



	// init QS
	std::vector<SharedMemoryManager*> sharedMemoryManagerVector;// a new shared memory manager for each TI
	std::vector<ComputeDeviceModule*> *computeDeviceModuleArray=new std::vector<ComputeDeviceModule*> [nbThreads];


	bool needCrossMeasurement=false;

	for (size_t i = 0; i < TIs.size(); ++i)
	{
		#pragma omp simd reduction(|:needCrossMeasurement)
		for (unsigned int j = 0; j < TIs[i].dataSize(); ++j)
		{
			needCrossMeasurement|=std::isnan(TIs[i]._data[j]);
		}
	}

	if(needCrossMeasurement && !fullSimulation)
	{
		for (size_t i = 0; i < TIs.size(); ++i)
		{
			int nbVariable=TIs[i]._types.size();
			for (unsigned int j = 0; j < TIs[i].dataSize()/nbVariable; ++j)
			{
				bool hasNan=false;
				for (int k = 0; k < nbVariable; ++k)
				{
					hasNan|=std::isnan(TIs[i]._data[nbVariable*j+k]);
				}
				if(hasNan){
					for (int k = 0; k < nbVariable; ++k)
					{
						TIs[i]._data[nbVariable*j+k]=std::nanf("0");
					}
				}
			}
		}
	}

	bool variableTypeAreCompatible=true;


	for (size_t i = 0; i < TIs.size(); ++i)
	{
		for (size_t j = 0; j < TIs[i]._types.size(); ++j)
		{
			variableTypeAreCompatible&=((TIs[i]._types[j])==(DI._types[j]));
		}
	}

	if(!variableTypeAreCompatible) {

		fprintf(reportFile, "TI(s) not compatible with each other and/or the DI ==> simulation interrupted !!\n");
		return 0;
	}

	for (size_t i = 0; i < TIs.size(); ++i)
	{
		if((TIs[i]._types.size())!=(DI._types.size())){
			variableTypeAreCompatible=false;
			break;
		}
		for (size_t j = 0; j < TIs[i]._types.size(); ++j)
		{
			variableTypeAreCompatible&=((TIs[i]._types[j])==(DI._types[j]));
		}
	}

	std::vector<std::vector<float> > categoriesValues;
	std::vector<unsigned> numberOfComputedVariablesPerVariable;
	for (size_t i = 0; i < DI._types.size(); ++i)
	{
		if(DI._types[i]==g2s::DataImage::VariableType::Continuous)
			numberOfComputedVariablesPerVariable.push_back(1);
		if(DI._types[i]==g2s::DataImage::VariableType::Categorical){
			std::vector<float> currentVariable;
			for (size_t im = 0; im < TIs.size(); ++im)
			{
				for (unsigned int j = i; j < TIs[im].dataSize(); j+=TIs[im]._nbVariable)
				{
					if(std::isnan(TIs[im]._data[j]))
						continue;
					bool isPresent=false;
					for (size_t k = 0; k < currentVariable.size(); ++k)
					{
						isPresent|=((TIs[im]._data[j])==(currentVariable[k]));
					}
					if(!isPresent){
						currentVariable.push_back(TIs[im]._data[j]);
					}
				}
			}
			categoriesValues.push_back(currentVariable);
			numberOfComputedVariablesPerVariable.push_back(currentVariable.size());
		}
	}

	// correct the kernel to take in account categories
	for (int i = 0; i < kernels.size(); ++i)
	{
		kernels[i]=g2s::DataImage::offsetKernel4categories(kernels[i],numberOfComputedVariablesPerVariable,needCrossMeasurement);
	}

	// L1 variables: the continuous variables requested with -norm 1 get a cosine expansion
	std::vector<g2s::L1Expansion> l1Expansions(DI._types.size());
	{
		const size_t nbVariable=DI._types.size();
		const std::pair<const char*,size_t> perVariableSettings[]={
			{"-norm",l1RequestVector.size()},{"-l1k",l1HarmonicsVector.size()},{"-l1w",l1WeightTypeVector.size()},{"-l1r",l1RangeVector.size()}};
		for (const auto &setting : perVariableSettings)
		{
			if(setting.second>1 && setting.second!=nbVariable){
				fprintf(reportFile, "%s : %zu values for %zu variables, use one value or one per variable ==> simulation interrupted !!\n", setting.first, setting.second, nbVariable);
				return 0;
			}
		}
		for (size_t i = 0; i < nbVariable; ++i)
		{
			if(l1RequestVector.empty() || !l1RequestVector[i%l1RequestVector.size()]) continue;
			if(DI._types[i]!=g2s::DataImage::VariableType::Continuous){
				if(l1RequestVector.size()>1)
					fprintf(reportFile, "-norm : variable %zu is categorical, L1 is ignored for it\n", i);
				continue;
			}
			const unsigned numberOfHarmonics=(l1HarmonicsVector.empty() ? 3 : l1HarmonicsVector[i%l1HarmonicsVector.size()]);
			const g2s::L1WeightType weightType=(l1WeightTypeVector.empty() ? g2s::L1_FOURIER : l1WeightTypeVector[i%l1WeightTypeVector.size()]);
			float rangeMin=0.f;
			float rangeMax=1.f;
			if(l1RangeVector.empty() || l1RangeIsAutoVector[i%l1RangeVector.size()]){
				// range of the values that can be compared: the TIs and the conditioning data
				rangeMin=INFINITY;
				rangeMax=-INFINITY;
				for (size_t im = 0; im <= TIs.size(); ++im)
				{
					g2s::DataImage &image=(im<TIs.size() ? TIs[im] : DI);
					for (unsigned int j = i; j < image.dataSize(); j+=image._nbVariable)
					{
						if(std::isnan(image._data[j])) continue;
						rangeMin=std::min(rangeMin,image._data[j]);
						rangeMax=std::max(rangeMax,image._data[j]);
					}
				}
				if(!std::isfinite(rangeMin) || !std::isfinite(rangeMax)){
					fprintf(reportFile, "-norm : variable %zu has no finite value to set the L1 range, use -l1r ==> simulation interrupted !!\n", i);
					return 0;
				}
				if(!(rangeMin<rangeMax)) rangeMax=rangeMin+1.f; // constant variable: any range fits
			}else{
				rangeMin=l1RangeVector[i%l1RangeVector.size()].first;
				rangeMax=l1RangeVector[i%l1RangeVector.size()].second;
			}
			bool minimaxFailed=false;
			l1Expansions[i]=g2s::makeL1Expansion(numberOfHarmonics, weightType, rangeMin, rangeMax, &minimaxFailed);
			if(minimaxFailed)
				fprintf(reportFile, "-l1w : the minimax fit failed for variable %zu, the fourier weights are used\n", i);
			fprintf(reportFile, "variable %zu : L1 mismatch, %u harmonic(s), %s weights, range [%g, %g]\n", i, numberOfHarmonics,
				(weightType==g2s::L1_MINIMAX && !minimaxFailed) ? "minimax" : "fourier", rangeMin, rangeMax);
		}
	}

	std::vector<std::vector<conversionType> > conversionTypeVectorMainVector;
	std::vector<g2s::OperationMatrix> coefficientMatrix;
	std::vector<std::vector<std::vector<conversionType> > > conversionTypeVectorConstVector;
	std::vector<std::vector<std::vector<float> > > conversionCoefVectorConstVector;
	TIs[0].generateCoefMatrix4Xcorr(coefficientMatrix, conversionTypeVectorMainVector, conversionTypeVectorConstVector, conversionCoefVectorConstVector, needCrossMeasurement, categoriesValues, l1Expansions);


	for (size_t i = 0; i < TIs.size(); ++i)
	{
		SharedMemoryManager* smm=new SharedMemoryManager(TIs[i]._dims);

		std::vector<std::vector<g2s::DataImage> > variablesImages=TIs[i].convertInput4Xcorr(smm->_fftSize, needCrossMeasurement, categoriesValues, l1Expansions);

		for (size_t j = 0; j < variablesImages.size(); ++j)
		{
			for (size_t k = 0; k < variablesImages[j].size(); ++k)
			{
				smm->addVariable(variablesImages[j][k]._data);
			}
		}
		// alloc module
		std::vector<unsigned> gpuHostUnifiedMemory;
		#ifdef WITH_OPENCL
		gpuHostUnifiedMemory=OpenCLGPUDevice::DeviceWithHostUnifiedMemory(0);

		#endif

		int cudaDeviceNumber=cudaDeviceList.size();
		int cudaDeviceUsed=0;

		#pragma omp parallel for proc_bind(spread) num_threads(nbThreads) default(none) shared(NvidiaGPUAcceleratorDevice,cudaDeviceList, cudaDeviceUsed, computeDeviceModuleArray) firstprivate(gpuHostUnifiedMemory, withGPU, considerTiAsCircular, nbThreadsLastLevel,coefficientMatrix, smm, nbThreads, needCrossMeasurement, cudaDeviceNumber)
		for (unsigned int i = 0; i < nbThreads; ++i)
		{
			//#pragma omp critical (createDevices)
			{
				bool deviceCreated=false;
				#ifdef WITH_OPENCL
				if((!deviceCreated) && (i<gpuHostUnifiedMemory.size()) && withGPU){
					OpenCLGPUDevice* singleThread=new OpenCLGPUDevice(smm, coefficientMatrix, 0,gpuHostUnifiedMemory[i], needCrossMeasurement, considerTiAsCircular);
					singleThread->setTrueMismatch(false);
					computeDeviceModuleArray[i].push_back(singleThread);
					deviceCreated=true;
				}
				#endif
				#ifdef WITH_CUDA
				int localDeviceId=INT_MAX;
				#pragma omp atomic capture
				localDeviceId = cudaDeviceUsed++;
				if(!deviceCreated && localDeviceId<cudaDeviceNumber){
					AcceleratorDevice* singleCudaThread=NvidiaGPUAcceleratorDevice(cudaDeviceList[localDeviceId], smm, coefficientMatrix, nbThreadsLastLevel, needCrossMeasurement, considerTiAsCircular);
					singleCudaThread->setTrueMismatch(true);
					computeDeviceModuleArray[i].push_back(singleCudaThread);
					deviceCreated=true;

				}
				#endif
				if(!deviceCreated){
					CPUThreadDevice* singleThread=new CPUThreadDevice(smm, coefficientMatrix, nbThreadsLastLevel, needCrossMeasurement, considerTiAsCircular);
					//CPUThreadAcceleratorDevice* singleThread=new CPUThreadAcceleratorDevice(smm, coefficientMatrix, nbThreadsLastLevel, needCrossMeasurement, considerTiAsCircular);
					singleThread->setTrueMismatch(false);
					computeDeviceModuleArray[i].push_back(singleThread);
					deviceCreated=true;
				}
			}
		}
		smm->allowNewModule(false);
		sharedMemoryManagerVector.push_back(smm);
	}

	QuantileSamplingModule QSM(computeDeviceModuleArray,(kernels.size()==1 ? &kernels[0]:nullptr),nbCandidate,conversionTypeVectorMainVector, conversionTypeVectorConstVector, conversionCoefVectorConstVector, noVerbatim, !needCrossMeasurement, nbThreads, nbThreadsOverTi, nbThreadsLastLevel, useUniqueTI4Sampling);

	std::vector<g2s_path_index_t> posteriorPath;
	const g2s_path_index_t maxPosteriorValue=std::numeric_limits<g2s_path_index_t>::max();
	const g2s_path_index_t numberOfPointToSimulate=simulationPathSize-beginPath;
	g2s_path_index_t posteriorPathStride=g2s_path_index_t(1);
	g2s_path_index_t posteriorPathOffset=g2s_path_index_t(0);
#ifdef G2S_QS_DISTRIBUTED
	if(!distributedOptions.jobGridPayload.empty() && distributedOptions.flattenedJobCount>0){
		posteriorPathStride=static_cast<g2s_path_index_t>(distributedOptions.flattenedJobCount);
		posteriorPathOffset=static_cast<g2s_path_index_t>(distributedOptions.rowMajorJobPosition);
	}
#endif
	if(fullSimulation){
		posteriorPath.assign(DI.dataSize(),maxPosteriorValue);
		for (unsigned i = 0; i < DI.dataSize(); ++i)
		{
			if(!std::isnan(DI._data[i])){
				posteriorPath[i]=0;
			}
		}
	}else{
		const unsigned cellCount=DI.dataSize()/DI._nbVariable;
		posteriorPath.assign(cellCount,maxPosteriorValue);
		for (unsigned i = 0; i < cellCount; ++i)
		{
			bool withNan=false;
			for (unsigned int j = 0; j < DI._nbVariable; ++j)
			{
				withNan|=std::isnan(DI._data[i*DI._nbVariable+j]);
			}
			if(!withNan){
				posteriorPath[i]=0;
			}
		}
	}
	for (g2s_path_index_t i = 0; i < numberOfPointToSimulate; ++i)
	{
		posteriorPath[simulationPathIndex[beginPath+i]]=i*posteriorPathStride+posteriorPathOffset;
	}

#ifdef G2S_QS_DISTRIBUTED
	if(!distributedOptions.jobGridPayload.empty()){
		distributedSendContext.di=&DI;
		distributedSendContext.posteriorPath=posteriorPath.data();
		distributedSendContext.posteriorPathSize=posteriorPath.size();
		distributedSendContext.jobId=uniqueID;
	}
#endif

#ifdef G2S_QS_DISTRIBUTED
	if(usePaddedDomain && !distributedOptions.jobGridPayload.empty()){
		if(!simulationPathFileName.empty()){
			g2s::reporting::recordWarning(reportFile, "distributed mode: neighbor halo posterior import currently assumes random path generation; -sp is ignored for neighbors");
		}else if(distributedOptions.gridDims.empty() ||
			distributedOptions.localJobGridCoordinate.size()!=distributedOptions.gridDims.size()){
			g2s::reporting::recordWarning(reportFile, "distributed mode: missing decoded -jg grid metadata, neighbor halos are skipped");
		}else if(distributedOptions.gridDims.size()>outputDims.size()){
			g2s::reporting::recordWarning(reportFile,
				"distributed mode: -jg rank ("+std::to_string(distributedOptions.gridDims.size())+
				") is larger than DI rank ("+std::to_string(outputDims.size())+"), neighbor halos are skipped");
		}else{
			auto buildPosteriorPathFromSeed=[&](g2s::DataImage& localDi, unsigned localSeed, g2s_path_index_t localOffset){
				std::vector<g2s_path_index_t> localPosteriorPath;
				if(fullSimulation){
					const size_t localPathSize=localDi.dataSize();
					localPosteriorPath.assign(localPathSize,maxPosteriorValue);
					std::vector<g2s_path_index_t> localSimulationPath(localPathSize,0);
					size_t localBeginPath=0;
					for (size_t i = 0; i < localPathSize; ++i)
					{
						localSimulationPath[i]=static_cast<g2s_path_index_t>(i);
						if(!std::isnan(localDi._data[i])){
							localPosteriorPath[i]=0;
							std::swap(localSimulationPath[localBeginPath],localSimulationPath[i]);
							localBeginPath++;
						}
					}
					std::mt19937 localGenerator(localSeed);
					std::shuffle(localSimulationPath.begin()+localBeginPath, localSimulationPath.end(), localGenerator);
					for (size_t i = localBeginPath; i < localPathSize; ++i)
					{
						localPosteriorPath[localSimulationPath[i]]=
							static_cast<g2s_path_index_t>(i-localBeginPath)*posteriorPathStride+localOffset;
					}
				}else{
					const size_t localCellCount=localDi.dataSize()/localDi._nbVariable;
					localPosteriorPath.assign(localCellCount,maxPosteriorValue);
					std::vector<g2s_path_index_t> localSimulationPath(localCellCount,0);
					size_t localBeginPath=0;
					for (size_t i = 0; i < localCellCount; ++i)
					{
						localSimulationPath[i]=static_cast<g2s_path_index_t>(i);
						bool withNan=false;
						for (unsigned int j = 0; j < localDi._nbVariable; ++j)
						{
							withNan|=std::isnan(localDi._data[i*localDi._nbVariable+j]);
						}
						if(!withNan){
							localPosteriorPath[i]=0;
							std::swap(localSimulationPath[localBeginPath],localSimulationPath[i]);
							localBeginPath++;
						}
					}
					std::mt19937 localGenerator(localSeed);
					std::shuffle(localSimulationPath.begin()+localBeginPath, localSimulationPath.end(), localGenerator);
					for (size_t i = localBeginPath; i < localCellCount; ++i)
					{
						localPosteriorPath[localSimulationPath[i]]=
							static_cast<g2s_path_index_t>(i-localBeginPath)*posteriorPathStride+localOffset;
					}
				}
				return localPosteriorPath;
			};

			auto copyNeighborHalo=[&](const g2s::DataImage& neighborDi,
				const std::vector<g2s_path_index_t>& neighborPosteriorPath,
				const std::vector<int>& neighborOffset)->bool{
				const size_t rank=outputDims.size();
				if(rank==0){
					return false;
				}
				std::vector<unsigned> localBegin(rank,0);
				std::vector<unsigned> neighborBegin(rank,0);
				std::vector<unsigned> extent(rank,0);
				for (size_t dim = 0; dim < rank; ++dim)
				{
					int currentOffset=0;
					if(dim<neighborOffset.size()){
						currentOffset=neighborOffset[dim];
					}
					if(currentOffset<0){
						extent[dim]=spatialPadding[dim];
						if(extent[dim]==0){
							return false;
						}
						localBegin[dim]=0;
						neighborBegin[dim]=outputDims[dim]-extent[dim];
					}else if(currentOffset>0){
						extent[dim]=spatialPadding[dim];
						if(extent[dim]==0){
							return false;
						}
						localBegin[dim]=spatialPadding[dim]+outputDims[dim];
						neighborBegin[dim]=0;
					}else{
						extent[dim]=outputDims[dim];
						if(extent[dim]==0){
							return false;
						}
						localBegin[dim]=spatialPadding[dim];
						neighborBegin[dim]=0;
					}
				}

				std::vector<unsigned> localCoord(rank,0);
				std::vector<unsigned> neighborCoord(rank,0);
				std::vector<unsigned> iterator(rank,0);
				bool copied=false;
				while(true){
					for (size_t dim = 0; dim < rank; ++dim)
					{
						localCoord[dim]=localBegin[dim]+iterator[dim];
						neighborCoord[dim]=neighborBegin[dim]+iterator[dim];
					}
					const unsigned localCell=qs_padding_utils::coordToIndex(localCoord,DI._dims);
					const unsigned neighborCell=qs_padding_utils::coordToIndex(neighborCoord,outputDims);
					memcpy(DI._data+localCell*DI._nbVariable,neighborDi._data+neighborCell*neighborDi._nbVariable,sizeof(float)*DI._nbVariable);
					if(fullSimulation){
						for (unsigned int variable = 0; variable < DI._nbVariable; ++variable)
						{
							posteriorPath[localCell*DI._nbVariable+variable]=neighborPosteriorPath[neighborCell*DI._nbVariable+variable];
						}
					}else{
						posteriorPath[localCell]=neighborPosteriorPath[neighborCell];
					}
					copied=true;

					size_t dim=0;
					for (; dim < rank; ++dim)
					{
						iterator[dim]++;
						if(iterator[dim]<extent[dim]){
							break;
						}
						iterator[dim]=0;
					}
					if(dim==rank){
						break;
					}
				}
				return copied;
			};

			size_t mergedNeighborCount=0;
			const size_t partitionRank=distributedOptions.gridDims.size();
			size_t combinationCount=1;
			for (size_t dim = 0; dim < partitionRank; ++dim)
			{
				combinationCount*=3;
			}

			for (size_t combination = 0; combination < combinationCount; ++combination)
			{
				size_t localCode=combination;
				bool withOffset=false;
				bool inBounds=true;
				std::vector<int> neighborOffset(partitionRank,0);
				std::vector<unsigned> neighborCoordinate(partitionRank,0);
				for (size_t dim = 0; dim < partitionRank; ++dim)
				{
					const int delta=int(localCode%3)-1;
					localCode/=3;
					neighborOffset[dim]=delta;
					withOffset|=(delta!=0);
					const int candidate=int(distributedOptions.localJobGridCoordinate[dim])+delta;
					if(candidate<0 || candidate>=int(distributedOptions.gridDims[dim])){
						inBounds=false;
						break;
					}
					neighborCoordinate[dim]=static_cast<unsigned>(candidate);
				}

				if(!withOffset || !inBounds){
					continue;
				}

				const size_t neighborRowMajorPosition=
					qs_distributed_utils::rowMajorIndexFromCoordinate(neighborCoordinate,distributedOptions.gridDims);
				if(neighborRowMajorPosition>=distributedOptions.flattenedJobCount){
					continue;
				}

				std::string neighborDiName;
				if(neighborRowMajorPosition<distributedOptions.flattenedDiNames.size()){
					neighborDiName=distributedOptions.flattenedDiNames[neighborRowMajorPosition];
				}else if(neighborRowMajorPosition<distributedOptions.flattenedJobIds.size()){
					neighborDiName=std::string("input_di_")+std::to_string(distributedOptions.flattenedJobIds[neighborRowMajorPosition]);
				}else{
					g2s::reporting::recordWarning(reportFile,
						"distributed mode: missing neighbor metadata for row-major position "+std::to_string(neighborRowMajorPosition));
					continue;
				}

				g2s::DataImage neighborDi=g2s::DataImage::createFromFile(neighborDiName);
				if(neighborDi.isEmpty()){
					g2s::reporting::recordWarning(reportFile,
						"distributed mode: cannot load neighbor DI '"+neighborDiName+
						"' for row-major position "+std::to_string(neighborRowMajorPosition));
					continue;
				}
				if(neighborDi._dims!=outputDims || neighborDi._nbVariable!=DI._nbVariable){
					g2s::reporting::recordWarning(reportFile,
						"distributed mode: neighbor DI '"+neighborDiName+
						"' shape mismatch, expected rank="+std::to_string(outputDims.size())+
						" variables="+std::to_string(DI._nbVariable));
					continue;
				}

				const unsigned neighborSeed=baseSeed+static_cast<unsigned>(neighborRowMajorPosition);
				const g2s_path_index_t neighborPosteriorOffset=static_cast<g2s_path_index_t>(neighborRowMajorPosition);
				std::vector<g2s_path_index_t> neighborPosteriorPath=
					buildPosteriorPathFromSeed(neighborDi,neighborSeed,neighborPosteriorOffset);
				if(copyNeighborHalo(neighborDi,neighborPosteriorPath,neighborOffset)){
					mergedNeighborCount++;
				}
			}
			fprintf(reportFile, "distributed mode: merged %zu neighbor halo(s) from -jg/-di_grid_json\n", mergedNeighborCount);
		}
	}
	#endif

#ifdef G2S_QS_DISTRIBUTED
	if(!distributedOptions.jobGridPayload.empty()){
		buildDistributedLookupTables(DI,
			posteriorPath,
			fullSimulation,
			usePaddedDomain,
			spatialPadding,
			outputDims,
			forceSimulation,
			distributedOptions.flattenedJobCount,
			distributedLookupState);
		size_t vectorLookupCount=0;
		size_t fullLookupCount=0;
		for (size_t owner = 0; owner < distributedLookupState.vectorTableByOwner.size(); ++owner)
		{
			vectorLookupCount+=distributedLookupState.vectorTableByOwner[owner].size();
		}
		for (size_t owner = 0; owner < distributedLookupState.fullTableByOwner.size(); ++owner)
		{
			fullLookupCount+=distributedLookupState.fullTableByOwner[owner].size();
		}
		fprintf(reportFile, "distributed mode: precomputed lookup entries vector=%zu full=%zu owners=%zu\n",
			vectorLookupCount,fullLookupCount,distributedLookupState.ownerCount);
	}
#endif

	#ifdef G2S_QS_DISTRIBUTED
	if(!distributedOptions.jobGridPayload.empty()){
		auto normalizeEndpointAddress=[](const std::string& rawEndpoint){
			std::string endpoint=qs_distributed_utils::trimWhitespace(rawEndpoint);
			if(endpoint.find("://")==std::string::npos){
				endpoint=std::string("tcp://")+endpoint;
			}
			return endpoint;
		};

		std::vector<size_t> neighborRowMajorPositions;
		const size_t partitionRank=distributedOptions.gridDims.size();
		size_t combinationCount=1;
		for (size_t dim = 0; dim < partitionRank; ++dim)
		{
			combinationCount*=3;
		}
		for (size_t combination = 0; combination < combinationCount; ++combination)
		{
			size_t localCode=combination;
			bool withOffset=false;
			bool inBounds=true;
			std::vector<unsigned> neighborCoordinate(partitionRank,0);
			for (size_t dim = 0; dim < partitionRank; ++dim)
			{
				const int delta=int(localCode%3)-1;
				localCode/=3;
				withOffset|=(delta!=0);
				const int candidate=int(distributedOptions.localJobGridCoordinate[dim])+delta;
				if(candidate<0 || candidate>=int(distributedOptions.gridDims[dim])){
					inBounds=false;
					break;
				}
				neighborCoordinate[dim]=static_cast<unsigned>(candidate);
			}
			if(!withOffset || !inBounds){
				continue;
			}
			neighborRowMajorPositions.push_back(
				qs_distributed_utils::rowMajorIndexFromCoordinate(neighborCoordinate,distributedOptions.gridDims));
		}

		const size_t expectedNeighborCount=neighborRowMajorPositions.size();
		if(distributedOptions.flattenedEndpointNames.size()!=distributedOptions.flattenedJobCount){
			fprintf(reportFile, "distributed mode error: endpoint grid size mismatch with job grid\n");
			run=false;
		}
		if(run){
			try{
				distributedContext.reset(new zmq::context_t(1));
				distributedXpubSocket.reset(new zmq::socket_t(*distributedContext,ZMQ_XPUB));
				distributedSubSocket.reset(new zmq::socket_t(*distributedContext,ZMQ_SUB));

				int linger=0;
				distributedXpubSocket->setsockopt(ZMQ_LINGER,&linger,sizeof(linger));
				distributedSubSocket->setsockopt(ZMQ_LINGER,&linger,sizeof(linger));
				int xpubVerbose=1;
				distributedXpubSocket->setsockopt(ZMQ_XPUB_VERBOSE,&xpubVerbose,sizeof(xpubVerbose));
				int subReceiveTimeoutMs=250;
				distributedSubSocket->setsockopt(ZMQ_RCVTIMEO,&subReceiveTimeoutMs,sizeof(subReceiveTimeoutMs));

				const std::string localEndpoint=
					normalizeEndpointAddress(distributedOptions.flattenedEndpointNames[distributedOptions.rowMajorJobPosition]);
				distributedXpubSocket->bind(localEndpoint.c_str());
				distributedSubSocket->setsockopt(ZMQ_SUBSCRIBE,"",0);

				for (size_t i = 0; i < expectedNeighborCount; ++i)
				{
					const size_t neighborPosition=neighborRowMajorPositions[i];
					if(neighborPosition>=distributedOptions.flattenedEndpointNames.size()){
						fprintf(reportFile, "distributed mode error: missing endpoint for neighbor position %zu\n", neighborPosition);
						run=false;
						break;
					}
					const std::string neighborEndpoint=
						normalizeEndpointAddress(distributedOptions.flattenedEndpointNames[neighborPosition]);
					distributedSubSocket->connect(neighborEndpoint.c_str());
				}

				if(run){
					fprintf(reportFile, "distributed mode: waiting for %zu neighbor subscription(s)\n", expectedNeighborCount);
					size_t connectedNeighborCount=0;
					while(connectedNeighborCount<expectedNeighborCount){
						zmq::message_t subscriptionMessage;
						const bool received=distributedXpubSocket->recv(&subscriptionMessage);
						if(!received || subscriptionMessage.size()<1){
							continue;
						}
						const unsigned char* rawMessage=
							static_cast<const unsigned char*>(subscriptionMessage.data());
						if(rawMessage[0]==1){
							connectedNeighborCount++;
							fprintf(reportFile, "distributed mode: connected neighbors %zu/%zu\n",
								connectedNeighborCount,expectedNeighborCount);
						}
					}
					fprintf(reportFile, "distributed mode: all neighbors connected, simulation can start\n");

					distributedPublisherStop=false;
					distributedNeighborReceiverStop=false;
					distributedPublisherThread=std::thread([&distributedPublisherStop,&distributedSendContext,&distributedXpubSocket](){
						while(true){
							std::vector<unsigned char> payload;
							{
								std::unique_lock<std::mutex> queueLock(distributedSendContext.queueMutex);
								distributedSendContext.queueCv.wait(queueLock,[&distributedPublisherStop,&distributedSendContext](){
									return distributedPublisherStop || !distributedSendContext.queue.empty();
								});
								if(distributedPublisherStop && distributedSendContext.queue.empty()){
									break;
								}
								payload=std::move(distributedSendContext.queue.front());
								distributedSendContext.queue.pop_front();
							}
							if(payload.empty() || !distributedXpubSocket){
								continue;
							}
							try{
								zmq::message_t outgoing(payload.size());
								memcpy(outgoing.data(),payload.data(),payload.size());
								distributedXpubSocket->send(outgoing);
								// send/receive debug prints disabled on request.
							}catch(const zmq::error_t&){
								break;
							}
						}
					});
					distributedNeighborReceiverThread=std::thread([&distributedNeighborReceiverStop,&distributedSubSocket,&distributedReceiveStats,&distributedSendContext,&distributedLookupState,&DI](){
						while(!distributedNeighborReceiverStop){
							zmq::message_t updateMessage;
							if(!distributedSubSocket || !distributedSubSocket->recv(&updateMessage)){
								continue;
							}
							const size_t messageSize=updateMessage.size();
							if(messageSize<1){
								distributedReceiveStats.invalidMessageCount++;
								// send/receive debug prints disabled on request.
								continue;
							}
							const unsigned char* rawMessage=
								static_cast<const unsigned char*>(updateMessage.data());
							size_t offset=1;
							if(rawMessage[0]==static_cast<unsigned char>(g2s_simulation_update_kind::Vector)){
								g2s_path_index_t globalPosition=0;
								uint32_t valueCount=0;
								if(!readRawBytes(rawMessage,messageSize,offset,globalPosition) ||
									!readRawBytes(rawMessage,messageSize,offset,valueCount)){
									distributedReceiveStats.invalidMessageCount++;
									// send/receive debug prints disabled on request.
									continue;
								}
								const size_t valuesBytes=static_cast<size_t>(valueCount)*sizeof(float);
								if(offset+valuesBytes!=messageSize){
									distributedReceiveStats.invalidMessageCount++;
									// send/receive debug prints disabled on request.
									continue;
								}
								std::vector<float> values(valueCount);
								if(valuesBytes>0){
									memcpy(values.data(),rawMessage+offset,valuesBytes);
								}
								bool found=false;
								g2s_path_index_t localCell=0;
								if(distributedLookupState.ownerCount>0){
									const size_t owner=static_cast<size_t>(globalPosition%g2s_path_index_t(distributedLookupState.ownerCount));
									if(owner<distributedLookupState.vectorTableByOwner.size() &&
										owner<distributedLookupState.vectorCursorByOwner.size()){
										found=findLookupEntryWithCursor(
											distributedLookupState.vectorTableByOwner[owner],
											distributedLookupState.vectorCursorByOwner[owner],
											globalPosition,
											localCell);
									}
								}
								if(found){
									const unsigned effectiveValueCount=std::min<unsigned>(DI._nbVariable,valueCount);
									for (unsigned variable = 0; variable < effectiveValueCount; ++variable)
									{
										const size_t scalarIndex=static_cast<size_t>(localCell)*DI._nbVariable+variable;
										float currentValue=std::nanf("0");
										#pragma omp atomic read
										currentValue=DI._data[scalarIndex];
										if(std::isnan(currentValue)){
											#pragma omp atomic write
											DI._data[scalarIndex]=values[variable];
										}
									}
								}
								distributedReceiveStats.vectorMessageCount++;
								// send/receive debug prints disabled on request.
							}else if(rawMessage[0]==static_cast<unsigned char>(g2s_simulation_update_kind::Full)){
								g2s_path_index_t globalPosition=0;
								float value=std::nanf("0");
								if(!readRawBytes(rawMessage,messageSize,offset,globalPosition) ||
									!readRawBytes(rawMessage,messageSize,offset,value) ||
									offset!=messageSize){
									distributedReceiveStats.invalidMessageCount++;
									// send/receive debug prints disabled on request.
									continue;
								}
								bool found=false;
								g2s_path_index_t localScalarIndex=0;
								if(distributedLookupState.ownerCount>0){
									const size_t owner=static_cast<size_t>(globalPosition%g2s_path_index_t(distributedLookupState.ownerCount));
									if(owner<distributedLookupState.fullTableByOwner.size() &&
										owner<distributedLookupState.fullCursorByOwner.size()){
										found=findLookupEntryWithCursor(
											distributedLookupState.fullTableByOwner[owner],
											distributedLookupState.fullCursorByOwner[owner],
											globalPosition,
											localScalarIndex);
									}
								}
								if(found && static_cast<size_t>(localScalarIndex)<DI.dataSize()){
									float currentValue=std::nanf("0");
									#pragma omp atomic read
									currentValue=DI._data[localScalarIndex];
									if(std::isnan(currentValue)){
										#pragma omp atomic write
										DI._data[localScalarIndex]=value;
									}
								}
								distributedReceiveStats.fullMessageCount++;
								// send/receive debug prints disabled on request.
							}else{
								distributedReceiveStats.invalidMessageCount++;
								// send/receive debug prints disabled on request.
							}
						}
					});
					simulationUpdateCallback=enqueueDistributedSimulationUpdate;
					simulationUpdateCallbackUserData=&distributedSendContext;
				}
			}catch(const zmq::error_t& e){
				fprintf(reportFile, "distributed mode error: ZMQ initialization failed (%s)\n", e.what());
				run=false;
			}
		}
		}
	#endif

	if(!run){
		fprintf(reportFile, "simulation interrupted !!\n");
		return 0;
	}

	// run QS
	qs_transform_utils::TransformContext transformContext;
	transformContext.rotationMap=useRotationMap ? &rotationMapImage : nullptr;
	transformContext.scaleMap=useScaleMap ? &scaleMapImage : nullptr;
	transformContext.rank=DI._dims.size();
	const qs_transform_utils::TransformContext* transformContextPtr=useTransformMap ? &transformContext : nullptr;

	auto begin = std::chrono::high_resolution_clock::now();

	simType st=vectorSim;
	if(fullSimulation) st=fullSim;
	if(augmentedDimensionSimulation) st=augmentedDimSim;
	#ifdef G2S_QS_DISTRIBUTED
	if(simulationUpdateCallback!=nullptr){
		distributedSendContext.reportFile=reportFile;
		distributedSendContext.progressTotal=static_cast<unsigned long long>(simulationPathSize-beginPath);
		distributedSendContext.progressCompleted.store(0ULL,std::memory_order_relaxed);
		distributedSendContext.progressLastPrintedPercent.store(-1,std::memory_order_relaxed);
	}
	#endif

	auto autoSaveFunction=[](g2s::DataImage &id, g2s::DataImage &DI, std::atomic<bool>  &computationIsDone, unsigned interval, jobIdType uniqueID,
		bool usePaddedDomain, std::vector<unsigned> spatialPadding, std::vector<unsigned> outputDims){
		unsigned last=0;
		while (!computationIsDone)
		{
			if(last>=interval){
				if(usePaddedDomain){
					g2s::DataImage croppedId=qs_padding_utils::cropDataImageCenter(id,spatialPadding,outputDims);
					g2s::DataImage croppedDI=qs_padding_utils::cropDataImageCenter(DI,spatialPadding,outputDims);
					croppedId.write(std::string("im_2_")+std::to_string(uniqueID)+std::string(".auto_bk"));
					croppedDI.write(std::string("im_1_")+std::to_string(uniqueID)+std::string(".auto_bk"));
				}else{
					id.write(std::string("im_2_")+std::to_string(uniqueID)+std::string(".auto_bk"));
					DI.write(std::string("im_1_")+std::to_string(uniqueID)+std::string(".auto_bk"));
				}
				last=0;
			}
			last++;
			std::this_thread::sleep_for(std::chrono::milliseconds(1000));
		}
	};


	std::thread saveThread;
	std::atomic<bool> computationIsDone(false);
	if(interval>0){
		saveThread=std::thread(autoSaveFunction, std::ref(id), std::ref(DI), std::ref(computationIsDone), interval, uniqueID, usePaddedDomain, spatialPadding, outputDims);
	}

	switch (st){
	case fullSim:
		fprintf(reportFile, "%s\n", "full sim");
		simulationFull(reportFile, DI, TIs, kernels, QSM, pathPositionArray, simulationPathIndex+beginPath, simulationPathSize-beginPath, (useUniqueTI4Sampling ? &idImage : nullptr ),
			(!kernelIndexImage.isEmpty() ? &kernelIndexImage : nullptr ), seedForIndex, importDataIndex, nbNeighbors,(!numberOfNeigboursImage.isEmpty() ? &numberOfNeigboursImage : nullptr ), (!kValueImage.isEmpty() ? &kValueImage : nullptr ), categoriesValues, nbThreads, fullStationary, circularSimulation, forceSimulation, posteriorPath.data(), simulationUpdateCallback, simulationUpdateCallbackUserData, transformContextPtr);
		break;
	case vectorSim:
		fprintf(reportFile, "%s\n", "vector sim");
		simulation(reportFile, DI, TIs, kernels, QSM, pathPositionArray, simulationPathIndex+beginPath, simulationPathSize-beginPath, (useUniqueTI4Sampling ? &idImage : nullptr ),
			(!kernelIndexImage.isEmpty() ? &kernelIndexImage : nullptr ), seedForIndex, importDataIndex, nbNeighbors, (!numberOfNeigboursImage.isEmpty() ? &numberOfNeigboursImage : nullptr ), (!kValueImage.isEmpty() ? &kValueImage : nullptr ), categoriesValues, nbThreads, fullStationary, circularSimulation, forceSimulation, maxNK, withPathOptim, posteriorPath.data(), simulationUpdateCallback, simulationUpdateCallbackUserData, transformContextPtr);
		break;
	case augmentedDimSim:
		fprintf(reportFile, "%s\n", "augmented dimension sim");
		simulationAD(reportFile, DI, TIs, kernels, QSM, pathPositionArray, simulationPathIndex+beginPath, simulationPathSize-beginPath, (useUniqueTI4Sampling ? &idImage : nullptr ),
			(!kernelIndexImage.isEmpty() ? &kernelIndexImage : nullptr ), seedForIndex, importDataIndex, nbNeighbors, (!numberOfNeigboursImage.isEmpty() ? &numberOfNeigboursImage : nullptr ), (!kValueImage.isEmpty() ? &kValueImage : nullptr ), categoriesValues, nbThreads, nbThreadsOverTi, fullStationary, circularSimulation, forceSimulation, posteriorPath.data(), simulationUpdateCallback, simulationUpdateCallbackUserData);
		break;
	}
	#ifdef G2S_QS_DISTRIBUTED
	if(simulationUpdateCallback!=nullptr &&
		distributedSendContext.reportFile!=nullptr &&
		distributedSendContext.progressTotal>0ULL &&
		distributedSendContext.progressLastPrintedPercent.load(std::memory_order_relaxed)<100){
		const unsigned long long completed=distributedSendContext.progressCompleted.load(std::memory_order_relaxed);
		g2s::reporting::setProgress(distributedSendContext.reportFile,
			100.0*static_cast<double>(std::min(completed,distributedSendContext.progressTotal))
			/static_cast<double>(distributedSendContext.progressTotal),
			"distributed_publish",
			"published "+std::to_string(completed)+" of "+std::to_string(distributedSendContext.progressTotal),
			static_cast<long long>(completed),
			static_cast<long long>(distributedSendContext.progressTotal));
	}
	#endif

	auto end = std::chrono::high_resolution_clock::now();
	computationIsDone=true;
	double time = 1.0e-6 * std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
	fprintf(reportFile,"compuattion time: %7.2f s\n", time/1000);
	fprintf(reportFile,"compuattion time: %.0f ms\n", time);
	g2s::reporting::recordMetric(reportFile, "duration_ms", std::to_string((long long)time));
	g2s::reporting::markFinished(reportFile, time);

	// free memory

	for (unsigned int i = 0; i < nbThreads; ++i)
	{
		for (size_t j = 0; j < computeDeviceModuleArray[i].size(); ++j)
		{
			delete computeDeviceModuleArray[i][j];
			computeDeviceModuleArray[i][j]=nullptr;
		}
	}

	for (size_t i = 0; i < sharedMemoryManagerVector.size(); ++i)
	{
		delete sharedMemoryManagerVector[i];
		sharedMemoryManagerVector[i]=nullptr;
	}

	delete[] computeDeviceModuleArray;

	if(saveThread.joinable()){
		saveThread.join();
	}

	if(usePaddedDomain){
		g2s::DataImage croppedId=qs_padding_utils::cropDataImageCenter(id,spatialPadding,outputDims);
		g2s::DataImage croppedDI=qs_padding_utils::cropDataImageCenter(DI,spatialPadding,outputDims);
		// to remove later
		croppedId.write(outputIndexFilename);
		croppedDI.write(outputFilename);
		//end to remove

		// new filename
		croppedId.write(std::string("im_2_")+std::to_string(uniqueID));
		croppedDI.write(std::string("im_1_")+std::to_string(uniqueID));
		g2s::reporting::recordOutputDescriptor(reportFile, 1, "simulation", std::string("im_1_")+std::to_string(uniqueID));
		g2s::reporting::recordOutputDescriptor(reportFile, 2, "indexmap", std::string("im_2_")+std::to_string(uniqueID));
		g2s::reporting::logOutput(reportFile, "index_image", outputIndexFilename, croppedId);
		g2s::reporting::logOutput(reportFile, "simulation_image", outputFilename, croppedDI);
		g2s::reporting::logOutput(reportFile, "index_image_runtime", std::string("im_2_")+std::to_string(uniqueID), croppedId);
		g2s::reporting::logOutput(reportFile, "simulation_image_runtime", std::string("im_1_")+std::to_string(uniqueID), croppedDI);
	}else{
		// to remove later
		id.write(outputIndexFilename);
		DI.write(outputFilename);
		//end to remove

		// new filename
		id.write(std::string("im_2_")+std::to_string(uniqueID));
		DI.write(std::string("im_1_")+std::to_string(uniqueID));
		g2s::reporting::recordOutputDescriptor(reportFile, 1, "simulation", std::string("im_1_")+std::to_string(uniqueID));
		g2s::reporting::recordOutputDescriptor(reportFile, 2, "indexmap", std::string("im_2_")+std::to_string(uniqueID));
		g2s::reporting::logOutput(reportFile, "index_image", outputIndexFilename, id);
		g2s::reporting::logOutput(reportFile, "simulation_image", outputFilename, DI);
		g2s::reporting::logOutput(reportFile, "index_image_runtime", std::string("im_2_")+std::to_string(uniqueID), id);
		g2s::reporting::logOutput(reportFile, "simulation_image_runtime", std::string("im_1_")+std::to_string(uniqueID), DI);
	}

	free(simulationPathIndex);
	simulationPathIndex=nullptr;

#if _OPENMP
	#ifndef G2S_BROWSER_BUILD
	fftwf_cleanup_threads();
	#endif
#endif

	#ifdef WITH_CUDA
	if(g2s_cudaLibrary_handle){
		dlclose(g2s_cudaLibrary_handle);
		g2s_cudaLibrary_handle=nullptr;
	}
	#endif

#ifdef G2S_QS_DISTRIBUTED
	simulationUpdateCallback=nullptr;
	simulationUpdateCallbackUserData=nullptr;
	distributedPublisherStop=true;
	distributedSendContext.queueCv.notify_all();
	if(distributedPublisherThread.joinable()){
		distributedPublisherThread.join();
	}
	distributedNeighborReceiverStop=true;
	if(distributedNeighborReceiverThread.joinable()){
		distributedNeighborReceiverThread.join();
	}
	if(distributedReceiveStats.vectorMessageCount.load()>0 ||
		distributedReceiveStats.fullMessageCount.load()>0 ||
		distributedReceiveStats.invalidMessageCount.load()>0){
		fprintf(reportFile, "distributed mode: received updates vector=%llu full=%llu invalid=%llu\n",
			distributedReceiveStats.vectorMessageCount.load(),
			distributedReceiveStats.fullMessageCount.load(),
			distributedReceiveStats.invalidMessageCount.load());
	}
	distributedSubSocket.reset();
	distributedXpubSocket.reset();
	distributedContext.reset();
#endif

	return 0;
}

#ifndef G2S_QS_NO_MAIN
int main(int argc, char const *argv[]) {
	return g2sQsProgramMain(argc,argv);
}
#endif
