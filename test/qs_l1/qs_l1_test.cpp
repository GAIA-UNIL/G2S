/*
 * Tests of the L1 mismatch of QS (cosine expansion, see include/l1Expansion.hpp).
 *
 * The mismatch map is produced by the same code as a simulation (DataImage decomposition,
 * QuantileSamplingModule::convertNeighborhood, CPUThreadDevice::candidateForPattern) and is
 * compared, for every admissible position of the training image, with
 *  - the same truncated expansion evaluated directly in space (checks the FFT path), and
 *  - the exact weighted L1 mismatch computed by brute force (measures the truncation error).
 * An L2 variable goes through the same harness, which validates the harness itself.
 *
 * Usage: make            (runs with one thread)
 */

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <algorithm>

#include "utils.hpp"
#include "DataImage.hpp"
#include "sharedMemoryManager.hpp"
#include "CPUThreadDevice.hpp"
#include "quantileSamplingModule.hpp"

static int failures = 0;

#define CHECK(cond, ...)                                  \
	do {                                                  \
		if (!(cond)) {                                    \
			failures++;                                   \
			fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
			fprintf(stderr, __VA_ARGS__);                 \
			fprintf(stderr, "\n");                        \
		}                                                 \
	} while (0)

struct Statistics{
	double maxError=0., sumSquare=0., maxAbove=0.;
	size_t count=0;
	void add(double approximation, double reference){
		const double error=approximation-reference;
		maxError=std::max(maxError,std::fabs(error));
		maxAbove=std::max(maxAbove,error);
		sumSquare+=error*error;
		count++;
	}
	double rms() const { return count ? std::sqrt(sumSquare/count) : 0.; }
};

struct Scene{
	g2s::DataImage ti;
	g2s::DataImage kernel;
	std::vector<std::vector<int> > neighborOffsets;
	std::vector<std::vector<float> > neighborValues;
	std::vector<float> lowerBound, upperBound;
};

static const unsigned tiSize[2]={40,36};
static const unsigned kernelSize[2]={9,9};

// two continuous variables with different ranges, random kernel, 14 neighbors (some not informed)
static Scene makeScene(bool withMissingTiValues, unsigned seed){
	Scene scene;
	std::mt19937 generator(seed);
	std::uniform_real_distribution<float> uniform(0.f,1.f);
	scene.lowerBound={-3.f,10.f};
	scene.upperBound={7.f,12.f};

	scene.ti=g2s::DataImage(2,(unsigned*)tiSize,2);
	for (unsigned i = 0; i < scene.ti.dataSize(); ++i)
	{
		const unsigned var=i%2;
		scene.ti._data[i]=scene.lowerBound[var]+(scene.upperBound[var]-scene.lowerBound[var])*uniform(generator);
	}
	// make sure that the range is reached
	scene.ti._data[0]=scene.lowerBound[0]; scene.ti._data[2]=scene.upperBound[0];
	scene.ti._data[1]=scene.lowerBound[1]; scene.ti._data[3]=scene.upperBound[1];
	if(withMissingTiValues){
		for (unsigned i = 0; i < scene.ti.dataSize()/2; ++i)
		{
			if(uniform(generator)<0.08f){ // as QS does: a position is missing for all the variables
				scene.ti._data[2*i]=std::nanf("0");
				scene.ti._data[2*i+1]=std::nanf("0");
			}
		}
	}

	scene.kernel=g2s::DataImage(2,(unsigned*)kernelSize,2);
	for (unsigned i = 0; i < scene.kernel.dataSize(); ++i)
	{
		scene.kernel._data[i]=0.1f+uniform(generator);
	}

	std::uniform_int_distribution<int> offset(-4,4);
	for (int n = 0; n < 14; ++n)
	{
		std::vector<int> delta={offset(generator),offset(generator)};
		bool alreadyUsed=(delta[0]==0 && delta[1]==0);
		for (size_t k = 0; k < scene.neighborOffsets.size(); ++k) alreadyUsed|=(scene.neighborOffsets[k]==delta);
		if(alreadyUsed){ n--; continue; }
		std::vector<float> values(2);
		for (unsigned var = 0; var < 2; ++var)
		{
			values[var]=scene.lowerBound[var]+(scene.upperBound[var]-scene.lowerBound[var])*uniform(generator);
		}
		if(n==3) values[0]=std::nanf("0");
		if(n==5) values[1]=std::nanf("0");
		if(n==7) values[0]=scene.lowerBound[0];
		if(n==8) values[0]=scene.upperBound[0];
		scene.neighborOffsets.push_back(delta);
		scene.neighborValues.push_back(values);
	}
	return scene;
}

static float kernelWeight(Scene &scene, const std::vector<int> &delta, unsigned var){
	const int x=int(kernelSize[0]/2)+delta[0];
	const int y=int(kernelSize[1]/2)+delta[1];
	return scene.kernel._data[(y*kernelSize[0]+x)*2+var];
}

struct Maps{
	std::vector<double> mismatch;	// per TI position, NaN where the pattern does not fit
	std::vector<double> weightSum;	// only with missing TI values: sum of the weights actually compared
};

// the mismatch map as QS computes it, converted to a positive mismatch per TI position
static Maps qsMaps(Scene &scene, const std::vector<g2s::L1Expansion> &l1Expansions, bool needCrossMeasurement){
	std::vector<std::vector<float> > categoriesValues;
	std::vector<std::vector<conversionType> > conversionTypeVectorMainVector;
	std::vector<g2s::OperationMatrix> coefficientMatrix;
	std::vector<std::vector<std::vector<conversionType> > > conversionTypeVectorConstVector;
	std::vector<std::vector<std::vector<float> > > conversionCoefVectorConstVector;
	scene.ti.generateCoefMatrix4Xcorr(coefficientMatrix, conversionTypeVectorMainVector, conversionTypeVectorConstVector, conversionCoefVectorConstVector, needCrossMeasurement, categoriesValues, l1Expansions);

	SharedMemoryManager smm(scene.ti._dims);
	std::vector<std::vector<g2s::DataImage> > variablesImages=scene.ti.convertInput4Xcorr(smm._fftSize, needCrossMeasurement, categoriesValues, l1Expansions);
	for (size_t j = 0; j < variablesImages.size(); ++j)
	{
		for (size_t k = 0; k < variablesImages[j].size(); ++k)
		{
			smm.addVariable(variablesImages[j][k]._data);
		}
	}

	Maps maps;
	const unsigned nbPosition=scene.ti.dataSize()/scene.ti._nbVariable;
	maps.mismatch.assign(nbPosition,std::nan(""));
	maps.weightSum.assign(nbPosition,std::nan(""));
	{
		std::vector<ComputeDeviceModule*> computeDeviceModuleArray[1];
		CPUThreadDevice device(&smm, coefficientMatrix, 1, needCrossMeasurement, false);
		device.setTrueMismatch(true);
		computeDeviceModuleArray[0].push_back(&device);
		QuantileSamplingModule QSM(computeDeviceModuleArray, &scene.kernel, 1.f, conversionTypeVectorMainVector, conversionTypeVectorConstVector, conversionCoefVectorConstVector, false, !needCrossMeasurement, 1);

		std::vector<std::vector<float> > convertedNeighborValues(scene.neighborOffsets.size());
		std::vector<float> delta;
		std::vector<float> unusedCoefficients;
		QSM.convertNeighborhood(&scene.kernel, scene.neighborOffsets, scene.neighborValues, convertedNeighborValues, delta);
		device.candidateForPattern(scene.neighborOffsets, convertedNeighborValues, unusedCoefficients, delta);

		const float* errors=device.getErrorsArray();
		const float* crossErrors=device.getCrossErrorArray();
		const double fftNormalisation=device.getErrorsArraySize();
		for (unsigned index = 0; index < device.getErrorsArraySize(); ++index)
		{
			if(std::isinf(errors[index])) continue;
			const unsigned position=device.cvtIndexToPosition(index);
			if(needCrossMeasurement){ // raw correlations, the per-node constant is in the map
				maps.mismatch[position]=-double(errors[index])/fftNormalisation;
				maps.weightSum[position]=double(crossErrors[index])/fftNormalisation;
			}else{
				maps.mismatch[position]=-double(errors[index]);
			}
		}
	}
	return maps;
}

// brute force at one TI position; false if the pattern does not fit in the TI
// expansions[var]: nullptr -> exact distance (L1 if isL1[var], L2 otherwise), else the truncated expansion
static bool bruteForce(Scene &scene, unsigned position, const std::vector<bool> &isL1, const std::vector<const g2s::L1Expansion*> &expansions, double &mismatch, double &weightSum, double &scale){
	const double pi=3.14159265358979323846;
	const int x=position%tiSize[0];
	const int y=position/tiSize[0];
	mismatch=0.; weightSum=0.; scale=0.;
	for (size_t n = 0; n < scene.neighborOffsets.size(); ++n)
	{
		const int nx=x+scene.neighborOffsets[n][0];
		const int ny=y+scene.neighborOffsets[n][1];
		if(nx<0 || ny<0 || nx>=int(tiSize[0]) || ny>=int(tiSize[1])) return false;
		for (unsigned var = 0; var < 2; ++var)
		{
			const double s=scene.neighborValues[n][var];
			const double t=scene.ti._data[(ny*tiSize[0]+nx)*2+var];
			if(std::isnan(s) || std::isnan(t)) continue;
			const double w=kernelWeight(scene,scene.neighborOffsets[n],var);
			const double range=double(scene.upperBound[var])-double(scene.lowerBound[var]);
			weightSum+=w; // what QS divides by when TI values are missing: every compared value
			if(!isL1[var]){
				mismatch+=w*(t-s)*(t-s);
			}else if(expansions[var]==nullptr){
				mismatch+=w*std::fabs(t-s);
				scale+=w*range;
			}else{
				const double d=(t-s)/range;
				double value=expansions[var]->constant;
				for (unsigned m = 0; m < expansions[var]->numberOfHarmonics(); ++m)
				{
					value-=double(expansions[var]->weights[m])*std::cos(double(2*m+1)*pi*d);
				}
				mismatch+=w*range*value;
			}
		}
	}
	return true;
}

// Two continuous variables, independent weights, clipping, missing query
// entries and fractional k. Compare the actual QSM selection with an
// independent exhaustive spatial ranking, including the no-verbatim mask.
static void checkRefinement(unsigned seed, g2s::L1WeightType type, bool ties){
	Scene scene=makeScene(false,seed);
	std::vector<g2s::L1Expansion> expansions={
		g2s::makeL1Expansion(2,type,-2.f,5.f),
		g2s::makeL1Expansion(3,type,10.2f,11.9f)
	};
	if(ties) std::fill_n(scene.ti._data,scene.ti.dataSize(),1.f);
	std::vector<std::vector<conversionType>> channels;
	std::vector<g2s::OperationMatrix> matrices;
	std::vector<std::vector<std::vector<conversionType>>> constants;
	std::vector<std::vector<std::vector<float>>> coefs;
	scene.ti.generateCoefMatrix4Xcorr(matrices,channels,constants,coefs,false,{},expansions);
	SharedMemoryManager smm(scene.ti._dims);
	auto converted=scene.ti.convertInput4Xcorr(smm._fftSize,false,{},expansions);
	for(auto& variable:converted) for(auto& channel:variable) smm.addVariable(channel._data);
	CPUThreadDevice device(&smm,matrices,1,false,false);
	device.setTrueMismatch(false);
	std::vector<ComputeDeviceModule*> devices[1]={{&device}};
	QuantileSamplingModule sampler(devices,&scene.kernel,5.f,channels,constants,coefs,true,true,1);

	std::vector<std::pair<double,unsigned>> reference;
	for(unsigned pos=0;pos<scene.ti.dataSize()/2;++pos){
		double distance=0.;
		bool fits=true;
		for(size_t j=0;j<scene.neighborOffsets.size();++j){
			unsigned t;
			if(!scene.ti.indexWithDelta(t,pos,scene.neighborOffsets[j])){ fits=false; break; }
			for(unsigned v=0;v<2;++v){
				const float q=scene.neighborValues[j][v];
				if(std::isnan(q)) continue;
				const auto& e=expansions[v];
				const double a=std::clamp(q,e.lowerBound,e.upperBound);
				const double b=std::clamp(scene.ti._data[2*t+v],e.lowerBound,e.upperBound);
				distance+=kernelWeight(scene,scene.neighborOffsets[j],v)*std::abs(a-b);
			}
		}
		if(fits) reference.emplace_back(distance,pos);
	}
	std::sort(reference.begin(),reference.end());
	std::vector<g2s::DataImage> images;
	images.push_back(std::move(scene.ti));
	g2s::L1Refinement config;
	config.adaptive=true;
	config.width=8;
	config.prepare(images,expansions);
	sampler.setL1Refinement(config);
	const SamplingModule::matchLocation excluded{0,reference[0].second};
	auto select=[&](){
		return sampler.distribution(scene.neighborOffsets,scene.neighborValues,0.93f,excluded,0,0,false,0,1.2f);
	};
	auto result=select();
	CHECK(result.size()==2,"expected two candidates for k=1.2");
	if(result.size()!=2) return;
	CHECK(result[0].index!=result[1].index,"duplicate refined position");
	for(unsigned r=0;r<2;++r){
		CHECK(result[r].index!=excluded.index,"excluded candidate re-entered search");
		if(!ties) CHECK(result[r].index==reference[r+1].second,"adaptive rank %u differs from brute force",r);
	}
	auto draw=sampler.sample(scene.neighborOffsets,scene.neighborValues,0.93f,excluded,0,false,0,1.2f);
	CHECK(draw.index==result[1].index,"fractional k did not select the runner-up");
	config.adaptive=false;
	config.width=device.getErrorsArraySize();
	sampler.setL1Refinement(config);
	auto full=select();
	CHECK(full.size()==2 && result[0].index==full[0].index && result[1].index==full[1].index,
	      "adaptive and exhaustive tie-breaking differ");
	config.width=1;
	sampler.setL1Refinement(config);
	auto fixed=select();
	CHECK(fixed.size()==2 && fixed[0].index!=fixed[1].index,"shortlist did not expand to ceil(k)");
}

int main(){
	// 1. weights: Fourier lower bound and minimax
	printf("weights of the expansion, error on |d| for d in [-1,1]\n");
	for (unsigned K = 1; K <= 12; ++K)
	{
		for (int type = 0; type < 2; ++type)
		{
			bool failed=false;
			g2s::L1Expansion expansion=g2s::makeL1Expansion(K, type ? g2s::L1_MINIMAX : g2s::L1_FOURIER, 0.f, 1.f, &failed);
			CHECK(!failed,"minimax fit failed for K=%u",K);
			std::vector<double> weights(expansion.weights.begin(),expansion.weights.end());
			Statistics statistics;
			double minimum=INFINITY;
			for (int i = 0; i <= 20000; ++i)
			{
				const double d=-1.+i*1e-4;
				const double value=g2s::l1ExpansionValue(weights,d,expansion.constant);
				statistics.add(value,std::fabs(d));
				minimum=std::min(minimum,value);
			}
			CHECK(minimum>-1e-6,"negative expansion for K=%u type %d: %g",K,type,minimum);
			CHECK(statistics.maxAbove<1e-6,"%s weights are not a lower bound for K=%u: %g",type ? "minimax" : "fourier",K,statistics.maxAbove);
			if(K<=3 || K==12) printf("  K=%2u %-7s max error %.5f  rms %.5f  lower bound %s\n",K,type ? "minimax" : "fourier",statistics.maxError,statistics.rms(),statistics.maxAbove<1e-6 ? "yes" : "no");
		}
	}

	// 2. harness check with L2 on both variables: the map must be the brute-force L2
	for (int missing = 0; missing < 2; ++missing)
	{
		Scene scene=makeScene(missing,11);
		Maps maps=qsMaps(scene,std::vector<g2s::L1Expansion>(),missing);
		Statistics statistics;
		double magnitude=0.;
		for (unsigned position = 0; position < maps.mismatch.size(); ++position)
		{
			double reference, weightSum, scale;
			const bool fits=bruteForce(scene,position,{false,false},{nullptr,nullptr},reference,weightSum,scale);
			CHECK(fits==!std::isnan(maps.mismatch[position]),"L2: admissible positions differ at %u",position);
			if(!fits) continue;
			statistics.add(maps.mismatch[position],reference);
			magnitude=std::max(magnitude,reference);
			if(missing) CHECK(std::fabs(maps.weightSum[position]-weightSum)<1e-3,"L2: weight sum %g vs %g",maps.weightSum[position],weightSum);
		}
		printf("L2 harness check%s: %zu positions, max |FFT - brute force| %.2e (mismatch up to %.1f)\n",missing ? " (TI with missing values)" : "",statistics.count,statistics.maxError,magnitude);
		CHECK(statistics.count>500 && statistics.maxError<2e-4*magnitude,"L2 map differs from brute force: %g",statistics.maxError);
	}

	// 3. L1 on variable 0 (range [-3,7]), alone and with L2 on variable 1
	printf("\nL1 mismatch map: FFT expansion against brute force, %ux%u TI, 14 neighbors, weighted kernel\n",tiSize[0],tiSize[1]);
	printf("errors as a fraction of (range x sum of the kernel weights), i.e. in normalised units per unit weight\n");
	printf("%-28s %-8s %2s | %-11s | %-10s %-10s %-11s\n","case","weights","K","FFT vs sum","max error","rms error","lower bound");
	for (int configuration = 0; configuration < 3; ++configuration)
	{
		const bool missing=(configuration==2);
		const bool secondVariableIsL2=(configuration>=1);
		const char* name[]={"L1 only","L1 + L2 variable","L1 + L2, TI missing values"};
		for (int type = 0; type < 2; ++type)
		{
			for (unsigned K = 1; K <= 3; ++K)
			{
				Scene scene=makeScene(missing,23);
				if(!secondVariableIsL2){ // remove the second variable from the comparison
					for (size_t n = 0; n < scene.neighborValues.size(); ++n) scene.neighborValues[n][1]=std::nanf("0");
				}
				std::vector<g2s::L1Expansion> l1Expansions(2);
				l1Expansions[0]=g2s::makeL1Expansion(K, type ? g2s::L1_MINIMAX : g2s::L1_FOURIER, scene.lowerBound[0], scene.upperBound[0]);
				Maps maps=qsMaps(scene,l1Expansions,missing);
				Statistics fftStatistics, truncationStatistics;
				for (unsigned position = 0; position < maps.mismatch.size(); ++position)
				{
					double exact, expanded, weightSum, scale, unused;
					const bool fits=bruteForce(scene,position,{true,false},{nullptr,nullptr},exact,weightSum,scale);
					CHECK(fits==!std::isnan(maps.mismatch[position]),"L1: admissible positions differ at %u",position);
					if(!fits || scale==0.) continue;
					bruteForce(scene,position,{true,false},{&l1Expansions[0],nullptr},expanded,weightSum,unused);
					fftStatistics.add(maps.mismatch[position]/scale,expanded/scale);
					truncationStatistics.add(maps.mismatch[position]/scale,exact/scale);
					if(missing) CHECK(std::fabs(maps.weightSum[position]-weightSum)<1e-3,"L1: weight sum %g vs %g",maps.weightSum[position],weightSum);
				}
				const bool lowerBound=truncationStatistics.maxAbove<=1e-4;
				printf("%-28s %-8s %2u | %.2e    | %.5f    %.5f    %s\n",name[configuration],type ? "minimax" : "fourier",K,fftStatistics.maxError,
					truncationStatistics.maxError,truncationStatistics.rms(),lowerBound ? "holds" : "violated");
				CHECK(fftStatistics.count>500,"too few positions: %zu",fftStatistics.count);
				CHECK(fftStatistics.maxError<2e-4,"FFT map differs from the expansion: %g",fftStatistics.maxError);
				if(type==0) CHECK(lowerBound,"fourier map above the exact L1 by %g",truncationStatistics.maxAbove);
			}
		}
	}

	// 4. values outside the range are clamped: same map as with the clamped values
	{
		Scene scene=makeScene(false,31);
		for (size_t n = 0; n < scene.neighborValues.size(); ++n) scene.neighborValues[n][1]=std::nanf("0");
		std::vector<g2s::L1Expansion> l1Expansions(2);
		l1Expansions[0]=g2s::makeL1Expansion(3, g2s::L1_FOURIER, scene.lowerBound[0], scene.upperBound[0]);
		Scene clamped=makeScene(false,31);
		for (size_t n = 0; n < clamped.neighborValues.size(); ++n) clamped.neighborValues[n][1]=std::nanf("0");
		scene.neighborValues[0][0]=scene.upperBound[0]+5.f;
		clamped.neighborValues[0][0]=scene.upperBound[0];
		scene.neighborValues[1][0]=scene.lowerBound[0]-2.f;
		clamped.neighborValues[1][0]=scene.lowerBound[0];
		Maps mapsOutside=qsMaps(scene,l1Expansions,false);
		Maps mapsClamped=qsMaps(clamped,l1Expansions,false);
		double difference=0.;
		for (size_t i = 0; i < mapsOutside.mismatch.size(); ++i)
		{
			if(std::isnan(mapsClamped.mismatch[i])) continue;
			difference=std::max(difference,std::fabs(mapsOutside.mismatch[i]-mapsClamped.mismatch[i]));
		}
		printf("\nout-of-range neighbor values: max difference with the clamped values %.2e\n",difference);
		CHECK(difference<1e-4,"values outside the range are not clamped: %g",difference);
	}

	// 5. the constant terms follow the columns of the neighbor values (one per continuous variable,
	//    one per category), so a continuous variable placed after a categorical one reads its own column
	{
		const unsigned dims[2]={4,4};
		g2s::DataImage image(2,(unsigned*)dims,3);
		image._types[0]=g2s::DataImage::VariableType::Categorical;
		std::vector<std::vector<float> > categoriesValues(1,std::vector<float>({0.f,1.f,2.f}));
		std::vector<g2s::L1Expansion> l1Expansions(3);
		l1Expansions[2]=g2s::makeL1Expansion(3,g2s::L1_FOURIER,0.f,1.f);
		std::vector<g2s::OperationMatrix> coefficientMatrix;
		std::vector<std::vector<conversionType> > mainVector;
		std::vector<std::vector<std::vector<conversionType> > > constVector;
		std::vector<std::vector<std::vector<float> > > constCoefVector;
		image.generateCoefMatrix4Xcorr(coefficientMatrix, mainVector, constVector, constCoefVector, false, categoriesValues, l1Expansions);
		// columns: 3 categories, the L2 variable, the L1 variable
		CHECK(constVector.size()==1 && constVector[0].size()==5,"constant terms: %zu columns instead of 5",constVector.empty() ? size_t(0) : constVector[0].size());
		if(constVector.size()==1 && constVector[0].size()==5){
			for (int column = 0; column < 3; ++column)
				CHECK(constVector[0][column].empty(),"constant term on the column of category %d",column);
			CHECK(constVector[0][3].size()==1 && constVector[0][3][0]==conversionType::P2,"the L2 constant term is not on column 3");
			CHECK(constVector[0][4].size()==1 && constVector[0][4][0]==conversionType::P0,"the L1 constant term is not on column 4");
		}
		CHECK(mainVector.size()==5,"%zu channel groups instead of 5",mainVector.size());
		printf("\nconstant terms follow the neighbor columns after a categorical variable\n");
	}

	// 6. command line: a token starting with '-' and a digit or a dot is a value, not a flag
	{
		const char* argv[]={"qs","-l1r","-2.5:4","-k","1.2","-w","-.5","-3","-dt","0"};
		std::multimap<std::string, std::string> arg=g2s::argumentReader(10,argv);
		CHECK(arg.count("-l1r")==1 && arg.find("-l1r")->second=="-2.5:4","-l1r did not keep its negative value");
		CHECK(arg.count("-w")==2,"-w has %zu values instead of 2",arg.count("-w"));
		CHECK(arg.count("-2.5:4")==0 && arg.count("-.5")==0 && arg.count("-3")==0,"a negative number was read as a flag");
		CHECK(arg.count("-k")==1 && arg.count("-dt")==1,"regular flags are lost");
		printf("negative values are read as values on the command line\n");
	}

	for(unsigned seed=1;seed<=12;++seed)
		checkRefinement(seed,seed%2 ? g2s::L1_FOURIER : g2s::L1_MINIMAX,seed==12);
	printf("weighted refinement, exclusions, ties, clamping and fractional k checked\n");

	if(failures){
		fprintf(stderr,"%d failure(s)\n",failures);
		return 1;
	}
	printf("\nall L1 tests passed\n");
	return 0;
}
