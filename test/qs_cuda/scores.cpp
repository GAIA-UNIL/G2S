// Exercise the real QS FFT pipeline on a small, deliberately non-smooth TI size.
// With a UUID argument, load the same plugin as qs and test both devices.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include "DataImage.hpp"
#include "CPUThreadDevice.hpp"
#include "AcceleratorDevice.hpp"
#include "sharedMemoryManager.hpp"
#include "qsCuda.hpp"
#include "quantileSamplingModule.hpp"

using Factory = AcceleratorDevice* (*)(int, SharedMemoryManager*, std::vector<g2s::OperationMatrix>, unsigned, bool, bool);
using Image = g2s::DataImage;

static void checkSelection(AcceleratorDevice& device) {
    const float values[] = {NAN, -INFINITY, -100, 0, 3, 5, 5, INFINITY, -1};
    std::set<unsigned> first;
    unsigned previous = UINT_MAX;
    for (unsigned trial = 0; trial < 18; ++trial) {
        for (unsigned i = 0; i < device.getErrorsArraySize(); ++i)
            device.setValueInErrorArray(i, i < 9 ? values[i] : -INFINITY);
        float scores[8];
        unsigned indices[8];
        device.searchKBiggest(scores, indices, 8, (trial / 2) / 10.f);
        const float expected[] = {5, 5, 3, 0, -1, -100, -INFINITY, -INFINITY};
        std::set<unsigned> distinct;
        for (unsigned i = 0; i < 8; ++i) {
            assert(scores[i] == expected[i]);
            if (i < 6) {
                assert(indices[i] < 9 && values[indices[i]] == expected[i]);
                assert(distinct.insert(indices[i]).second);
            } else assert(indices[i] == UINT_MAX);
        }
        if (trial % 2) assert(previous == indices[0]);
        first.insert(previous = indices[0]);
    }
    assert(first.size() == 2);
    // No finite entry remains. In particular neither infinity may win.
    float empty;
    unsigned none;
    device.searchKBiggest(&empty,&none,1,.5f);
    assert(empty==-INFINITY && none==UINT_MAX);
}

static void checkScores(Factory factory, int ordinal, bool cross, bool circular, bool partial = false) {
    const unsigned target = partial ? 1 : 0;
    unsigned dims[] = {17, 7};
    Image ti(2, dims, 3);
    ti._types = {Image::Categorical, Image::Continuous, Image::Categorical};
    const std::vector<std::vector<float>> categories = {{3, 8, 41}, {-1, 7}};
    const unsigned size = dims[0] * dims[1];
    for (unsigned p = 0; p < size; ++p) {
        ti._data[3*p] = categories[0][p % 3];
        ti._data[3*p+1] = (int(p % 9) - 4) * .5f;
        ti._data[3*p+2] = categories[1][p % 2];
        if (partial) {
            if (p % 5 == 0) ti._data[3*p] = NAN;
            if (p % 7 == 0) ti._data[3*p+1] = NAN;
            if (p % 11 == 0) ti._data[3*p+2] = NAN;
        } else if (cross && (p % 11 == 0 || p % 17 < 3))
            std::fill_n(ti._data + 3*p, 3, NAN);
    }
    std::vector<g2s::OperationMatrix> matrices;
    std::vector<std::vector<conversionType>> conversions;
    std::vector<std::vector<std::vector<conversionType>>> constants;
    std::vector<std::vector<std::vector<float>>> coefficients;
    ti.generateCoefMatrix4Xcorr(matrices, conversions, constants, coefficients, cross, categories);
    SharedMemoryManager memory(ti._dims);
    if (circular) memory._fftSize = ti._dims;
    auto layers = ti.convertInput4Xcorr(memory._fftSize, cross, categories);
    for (auto& variable : layers)
        for (auto& layer : variable) memory.addVariable(layer._data);

    CPUThreadDevice cpu(&memory, matrices, 1, cross, circular);
    cpu.setTrueMismatch(true);
    std::unique_ptr<AcceleratorDevice> gpu;
    if (factory) {
        gpu.reset(factory(ordinal, &memory, matrices, 1, cross, circular));
        gpu->setTrueMismatch(true);
    }
    unsigned kernelDims[] = {5, 5};
    Image kernel(2, kernelDims, 6);
    std::fill_n(kernel._data, kernel.dataSize(), 1.f);
    if (partial) {
        for (unsigned j = 0; j < kernel.dataSize(); j += 6) {
            kernel._data[j+3] = .75f;
            kernel._data[j+4] = kernel._data[j+5] = .5f;
        }
    }
    std::vector<ComputeDeviceModule*> devices{&cpu};
    if (gpu) devices.push_back(gpu.get());

    // Reuse the same workers for shorter patterns. The discarded offsets must vanish.
    std::vector<std::vector<int>> offsets = {{-1,0},{1,0},{0,-1},{0,1},{2,2}};
    for (unsigned count : {5u, 3u, 2u}) {
        offsets.resize(count);
        std::vector<std::vector<float>> expanded(count, {0,1,0,1.5f,1,0});
        std::vector<float> unused;
        std::vector<float> delta{cross ? 0.f : -2.25f * count};
        std::vector<float> row{0,1,0};
        if (cross) row.push_back(1);
        row.insert(row.end(), {1,1.5f});
        if (cross) row.push_back(2.25f);
        row.insert(row.end(), {1,0});
        if (cross) row.push_back(1);
        std::vector<std::vector<float>> pattern(count, row);
        if (partial) {
            // Missing categorical datum at the first offset. Its whole group,
            // including the support column, must disappear from the score.
            std::fill_n(expanded.front().begin(), 3, NAN);
            std::fill_n(pattern.front().begin(), 4, 0.f);
            for (auto& values : pattern) {
                for (int j = 4; j < 7; ++j) values[j] *= .75f;
                for (int j = 7; j < 10; ++j) values[j] *= .5f;
            }
        }
        for (auto* device : devices) {
            assert(device->candidateForPattern(offsets, pattern, unused, delta));
            if (cross) device->maskCroossErrorWithVariable(target);
        }

        std::vector<float> expected(size, -INFINITY);
        float worst = 0;
        for (unsigned p = 0; p < size; ++p) {
            int x = p % dims[0], y = p / dims[0];
            float score = 0, support = 0;
            bool valid = !std::isnan(ti._data[3*p+target]);
            for (unsigned j = 0; j < count; ++j) {
                const auto& d = offsets[j];
                int xx = x+d[0], yy = y+d[1];
                if (!circular && (xx < 0 || xx >= 17 || yy < 0 || yy >= 7)) valid = false;
                const float* t = ti._data + 3*((xx+17)%17 + 17*((yy+7)%7));
                if (!std::isnan(t[0]) && !(partial && j==0)) {
                    score += int(t[0]==8) - int(cross);
                    support += 1;
                }
                if (!std::isnan(t[1])) {
                    const float w = partial ? .75f : 1.f;
                    score -= w*(t[1]-1.5f)*(t[1]-1.5f);
                    support += w;
                }
                if (!std::isnan(t[2])) {
                    const float w = partial ? .5f : 1.f;
                    score += w*(int(t[2]==-1) - int(cross));
                    support += w;
                }
            }
            if (valid && support > 0) expected[p] = cross ? score/std::pow(support,4) : score;
            for (auto* device : devices) {
                unsigned i = device->cvtPositionToIndex(p);
                assert(i < device->getErrorsArraySize() && device->cvtIndexToPosition(i) == p);
                if (!valid) continue;
                float scale = cross ? float(device->getErrorsArraySize()) : 1.f;
                float actual = device->getErrorAtPosition(i)/scale;
                assert(std::isfinite(actual));
                worst = std::max(worst, std::abs(actual - score));
                if (cross) assert(std::abs(device->getCrossErrorAtPosition(i)/scale - support) < 1e-4f);
            }
        }
        assert(worst < 1e-4f);
        std::vector<float> sorted = expected;
        std::sort(sorted.begin(), sorted.end(), std::greater<float>());
        for (auto* device : devices) {
            std::vector<ComputeDeviceModule*> worker{device};
            QuantileSamplingModule qs(&worker, &kernel, 7, conversions, constants, coefficients, false, !cross, 1);
            auto result = qs.distribution(offsets, expanded, .371f, {1,0}, 0, 0, false, target);
            assert(result.size() == 7);
            std::set<unsigned> seen;
            for (unsigned i = 0; i < result.size(); ++i) {
                unsigned p = result[i].index;
                assert(p < size && seen.insert(p).second);
                assert(std::abs(expected[p]-sorted[i]) < 1e-6f);
            }
        }
        std::printf("cross=%d circular=%d partial=%d n=%u maximum absolute score error %.8g\n",
                    cross, circular, partial, count, worst);
    }
    if (gpu && !cross && !circular) checkSelection(*gpu);
}

// Three exact matches in a small TI must outrank two in a much larger one.
// Check exhaustion, empty sets, and a pattern that crosses multiple periods.
static void checkMerge(Factory factory, int ordinal) {
    unsigned shortSize = 3, longSize = 1024, width = 7;
    Image small(1,&shortSize,1), large(1,&longSize,1), kernel(1,&width,2);
    small._types = large._types = {Image::Categorical};
    std::fill_n(small._data,shortSize,1.f);
    std::fill_n(kernel._data,kernel.dataSize(),1.f);
    for (unsigned j = 0; j < longSize; ++j) large._data[j] = j%2;
    std::vector<g2s::OperationMatrix> matrices;
    std::vector<std::vector<conversionType>> conversions;
    std::vector<std::vector<std::vector<conversionType>>> constants;
    std::vector<std::vector<std::vector<float>>> coefficients;
    const std::vector<std::vector<float>> categories{{0,1}};
    small.generateCoefMatrix4Xcorr(matrices,conversions,constants,coefficients,false,categories);
    SharedMemoryManager a(small._dims), b(large._dims);
    auto x = small.convertInput4Xcorr(a._fftSize,false,categories);
    auto y = large.convertInput4Xcorr(b._fftSize,false,categories);
    for (auto& image : x[0]) a.addVariable(image._data);
    for (auto& image : y[0]) b.addVariable(image._data);
    CPUThreadDevice cpuA(&a,matrices), cpuB(&b,matrices);
    cpuA.setTrueMismatch(false);
    cpuB.setTrueMismatch(false);
    std::unique_ptr<AcceleratorDevice> gpuA, gpuB;
    if (factory) {
        gpuA.reset(factory(ordinal,&a,matrices,1,false,false));
        gpuB.reset(factory(ordinal,&b,matrices,1,false,false));
        gpuA->setTrueMismatch(false);
        gpuB->setTrueMismatch(false);
    }
    std::vector<std::vector<int>> offsets{{-1},{0},{1}};
    std::vector<std::vector<float>> event(3,{0,1});
    for (int mode = 0; mode < (factory ? 4 : 1); ++mode) {
        std::vector<ComputeDeviceModule*> worker{&cpuA,&cpuB};
        if (mode & 1) worker[0] = gpuA.get();
        if (mode & 2) worker[1] = gpuB.get();
        QuantileSamplingModule qs(&worker,&kernel,32,conversions,constants,coefficients,true,true,1);
        auto result = qs.distribution(offsets,event,.37f,{2,0});
        assert(result.size()==32 && result[0].TI==0 && result[0].index==1);
        std::set<unsigned> seen;
        for (size_t j=1; j<result.size(); ++j) {
            assert(result[j].TI==1 && result[j].index%2==0 && result[j].index>0);
            assert(seen.insert(result[j].index).second);
        }
        auto only = qs.sample(offsets,event,.99f,{2,0},0,false,0,3.5f,0);
        assert(only.TI==0 && only.index==1);
        auto empty = qs.sample(offsets,event,.99f,{0,1},0,false,0,1.f,0);
        assert(empty.TI==UINT_MAX);
        assert(qs.distribution({{-3},{0},{3}},event,.37f,{2,0},0,0,false,0,1.f,0).empty());
    }
    std::vector<std::vector<int>> wrapped{{-3},{0},{3}};
    std::vector<float> unused;
    CPUThreadDevice periodic(&a,matrices,1,false,true);
    assert(periodic.candidateForPattern(wrapped,event,unused,{0}));
    assert(std::abs(periodic.getErrorAtPosition(0)-3.f)<1e-5f);
    if (factory) {
        std::unique_ptr<AcceleratorDevice> gpu(factory(ordinal,&a,matrices,1,false,true));
        assert(gpu->candidateForPattern(wrapped,event,unused,{0}));
        assert(std::abs(gpu->getErrorAtPosition(0)-3.f)<1e-5f);
        gpu->setValueInErrorArrayWithRadius(0,-INFINITY,1.f);
        for (unsigned i=0; i<3; ++i) assert(gpu->getErrorAtPosition(i)==-INFINITY);
    }
}

int main(int argc, char** argv) {
    Factory factory = nullptr;
    void* library = nullptr;
    int ordinal = 0;
    if (argc > 1) {
        std::vector<int> devices;
        assert(g2s::loadQsCuda({{"-W_CUDA",argv[1]}}, stderr, library, factory, devices));
        ordinal = devices.at(0);
    }
    for (bool cross : {false,true})
        for (bool circular : {false,true})
            checkScores(factory, ordinal, cross, circular);
    for (bool circular : {false,true})
        checkScores(factory, ordinal, true, circular, true);
    checkMerge(factory,ordinal);
    // 2^27 * 128 overflows float when raised to the fourth power.
    const unsigned volume = 1u<<27;
    assert(g2s::qsCrossScore(-float(volume),128.f*volume,volume,.5f) == -1.f/(128.f*128*128*128));
    for (float overlap : {0.f, 1.e-6f, -1.f, NAN, INFINITY, -INFINITY})
        assert(g2s::qsCrossScore(0.f,overlap,1,.5f) == -INFINITY);
    if (library) dlclose(library);
}
