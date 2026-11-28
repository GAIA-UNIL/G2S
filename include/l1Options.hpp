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

#ifndef L1_OPTIONS_HPP
#define L1_OPTIONS_HPP

// Command-line settings of the L1 mismatch (-norm, -l1k, -l1w, -l1r), shared by the algorithms that
// compute their mismatch with cross-correlations (qs, ds-l). See l1Expansion.hpp for the method.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "DataImage.hpp"
#include "jobReporting.hpp"
#include "l1Expansion.hpp"

namespace g2s{

// Above this number of harmonics a warning is reported; there is no upper limit.
const unsigned l1HarmonicsWarningThreshold=10;

// Each setting holds one value for all the variables, or one value per variable.
struct L1Options{
	std::vector<bool> isL1;						// -norm : true -> L1, false -> L2
	std::vector<unsigned> harmonics;				// -l1k
	std::vector<L1WeightType> weightType;			// -l1w
	std::vector<bool> rangeIsAuto;					// -l1r
	std::vector<std::pair<float,float> > range;
};

inline void printL1Help(){
	printf ("Mismatch of continuous variables (one value for all variables, or one per variable):\n");
	printf ("  -norm <1|2 ...>      2: squared difference, L2 (default); 1: absolute difference, L1, as a cosine expansion\n");
	printf ("  -l1k <K ...>         number of harmonics of the L1 expansion (default 3); cost: 2K FFTs per node instead of 2\n");
	printf ("  -l1w <fourier|minimax ...>  weights of the harmonics: fourier (default, lower bound of L1) or minimax (smallest maximum error)\n");
	printf ("  -l1r <min:max|auto ...>     range normalised to [0,1] (default auto: TI and conditioning data); values outside are clamped\n");
}

// Reads and removes the L1 settings from arg. An invalid value is reported and sets run to false.
inline L1Options readL1Options(std::multimap<std::string, std::string> &arg, FILE* reportFile, bool &run){
	L1Options options;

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
		options.isL1.push_back(norm==1.f);
	}
	arg.erase("-norm");

	for (auto val=arg.lower_bound("-l1k"); val!=arg.upper_bound("-l1k"); val++){
		char* endOfValue=nullptr;
		const float numberOfHarmonics=strtof(val->second.c_str(),&endOfValue);
		// the only bound is what fits in the channel count (2 channels per harmonic)
		if(val->second.empty() || *endOfValue!='\0' || numberOfHarmonics<1.f || numberOfHarmonics>float(std::numeric_limits<int>::max()/2) || std::floor(numberOfHarmonics)!=numberOfHarmonics){
			fprintf(reportFile,"-l1k : '%s' is not valid, use an integer number of harmonics >= 1\n",val->second.c_str());
			run=false;
			continue;
		}
		if(numberOfHarmonics>float(l1HarmonicsWarningThreshold))
			g2s::reporting::recordWarning(reportFile, "-l1k : "+val->second+" harmonics requested: beyond "+std::to_string(l1HarmonicsWarningThreshold)
				+" the accuracy gain is negligible and each harmonic adds 2 FFT channels per node");
		options.harmonics.push_back(unsigned(numberOfHarmonics));
	}
	arg.erase("-l1k");

	for (auto val=arg.lower_bound("-l1w"); val!=arg.upper_bound("-l1w"); val++){
		if(val->second=="fourier"){
			options.weightType.push_back(L1_FOURIER);
		}else if(val->second=="minimax"){
			options.weightType.push_back(L1_MINIMAX);
		}else{
			fprintf(reportFile,"-l1w : '%s' is not valid, use fourier or minimax\n",val->second.c_str());
			run=false;
		}
	}
	arg.erase("-l1w");

	for (auto val=arg.lower_bound("-l1r"); val!=arg.upper_bound("-l1r"); val++){
		if(val->second=="auto"){
			options.rangeIsAuto.push_back(true);
			options.range.push_back(std::make_pair(0.f,1.f));
			continue;
		}
		// min:max, both can be negative: the first ':' that is not the first character separates them
		const std::string &value=val->second;
		const size_t separator=(value.empty() ? std::string::npos : value.find(':',1));
		char* endOfMin=nullptr;
		char* endOfMax=nullptr;
		float rangeMin=std::nanf("0");
		float rangeMax=std::nanf("0");
		if(separator!=std::string::npos && separator+1<value.size()){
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
		options.rangeIsAuto.push_back(false);
		options.range.push_back(std::make_pair(rangeMin,rangeMax));
	}
	arg.erase("-l1r");

	return options;
}

// Builds the expansion of each variable of DI: active for the continuous variables requested with
// -norm 1, inactive for the others. Returns false, after reporting why, if the run must stop.
inline bool makeL1Expansions(const L1Options &options, std::vector<DataImage> &TIs, DataImage &DI, FILE* reportFile, std::vector<L1Expansion> &l1Expansions){
	const size_t nbVariable=DI._types.size();
	l1Expansions.assign(nbVariable,L1Expansion());

	const std::pair<const char*,size_t> perVariableSettings[]={
		{"-norm",options.isL1.size()},{"-l1k",options.harmonics.size()},{"-l1w",options.weightType.size()},{"-l1r",options.range.size()}};
	for (const auto &setting : perVariableSettings)
	{
		if(setting.second>1 && setting.second!=nbVariable){
			fprintf(reportFile, "%s : %zu values for %zu variables, use one value or one per variable ==> simulation interrupted !!\n", setting.first, setting.second, nbVariable);
			return false;
		}
	}

	for (size_t i = 0; i < nbVariable; ++i)
	{
		if(options.isL1.empty() || !options.isL1[i%options.isL1.size()]) continue;
		if(DI._types[i]!=DataImage::VariableType::Continuous){
			if(options.isL1.size()>1)
				fprintf(reportFile, "-norm : variable %zu is categorical, L1 is ignored for it\n", i);
			continue;
		}
		const unsigned numberOfHarmonics=(options.harmonics.empty() ? 3 : options.harmonics[i%options.harmonics.size()]);
		const L1WeightType weightType=(options.weightType.empty() ? L1_FOURIER : options.weightType[i%options.weightType.size()]);
		float rangeMin=0.f;
		float rangeMax=1.f;
		if(options.range.empty() || options.rangeIsAuto[i%options.range.size()]){
			// range of the values that can be compared: the TIs and the conditioning data
			rangeMin=INFINITY;
			rangeMax=-INFINITY;
			for (size_t im = 0; im <= TIs.size(); ++im)
			{
				DataImage &image=(im<TIs.size() ? TIs[im] : DI);
				for (unsigned int j = i; j < image.dataSize(); j+=image._nbVariable)
				{
					if(std::isnan(image._data[j])) continue;
					rangeMin=std::min(rangeMin,image._data[j]);
					rangeMax=std::max(rangeMax,image._data[j]);
				}
			}
			if(!std::isfinite(rangeMin) || !std::isfinite(rangeMax)){
				fprintf(reportFile, "-norm : variable %zu has no finite value to set the L1 range, use -l1r ==> simulation interrupted !!\n", i);
				return false;
			}
			if(!(rangeMin<rangeMax)) rangeMax=rangeMin+1.f; // constant variable: any range fits
		}else{
			rangeMin=options.range[i%options.range.size()].first;
			rangeMax=options.range[i%options.range.size()].second;
		}
		bool minimaxFailed=false;
		l1Expansions[i]=makeL1Expansion(numberOfHarmonics, weightType, rangeMin, rangeMax, &minimaxFailed);
		if(minimaxFailed)
			fprintf(reportFile, "-l1w : the minimax fit failed for variable %zu, the fourier weights are used\n", i);
		fprintf(reportFile, "variable %zu : L1 mismatch, %u harmonic(s), %s weights, range [%g, %g]\n", i, numberOfHarmonics,
			(weightType==L1_MINIMAX && !minimaxFailed) ? "minimax" : "fourier", rangeMin, rangeMax);
	}
	return true;
}

}

#endif // L1_OPTIONS_HPP
