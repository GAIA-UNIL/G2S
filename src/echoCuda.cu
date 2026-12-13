// Optional CUDA backend for native G2S Echo Sampling. GNU GPL v3 or later.
#include "echoCuda.hpp"
#include "echoDeterminism.hpp"
#include <algorithm>
#include "qsCuda.hpp"
#include <cstring>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <chrono>
#include <climits>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace {
constexpr unsigned width=32, keep=8, missing=UINT_MAX;

void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* p;
    size_t bytes;
    explicit Buffer(size_t n):p(nullptr),bytes(n*sizeof(T)) { if(bytes) check(cudaMalloc(&p,bytes)); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void clear() { check(cudaMemset(p,0,bytes)); }
    void upload(const T* src) { check(cudaMemcpy(p,src,bytes,cudaMemcpyHostToDevice)); }
    void download(T* dst) const { check(cudaMemcpy(dst,p,bytes,cudaMemcpyDeviceToHost)); }
};

// Both grids are x-fastest. A 2D image has one slice. The default host
// sampler still consumes its z draw. Never shift a flat index across
// a row or slice before testing the candidate's three coordinates.
__host__ __device__ int cellsIn(EchoCudaGrid grid) {
    return grid.width*grid.height*grid.depth;
}

__host__ __device__ int linear(EchoCudaGrid grid, EchoCudaLag p) {
    return (p.z*grid.height+p.y)*grid.width+p.x;
}

__device__ EchoCudaLag coordinates(EchoCudaGrid grid, unsigned index) {
    const int row=index/grid.width;
    const int z=grid.depth==1 ? 0 : row/grid.height;
    return {int(index%grid.width),row-z*grid.height,z};
}

__device__ EchoCudaLag difference(EchoCudaLag a, EchoCudaLag b) {
    return {a.x-b.x,a.y-b.y,a.z-b.z};
}

struct Box {
    EchoCudaLag lo,hi;

    __device__ void restrictTo(EchoCudaGrid ti,EchoCudaLag h) {
        lo.x=max(lo.x,-h.x); hi.x=min(hi.x,ti.width-1-max(0,h.x));
        lo.y=max(lo.y,-h.y); hi.y=min(hi.y,ti.height-1-max(0,h.y));
        lo.z=max(lo.z,-h.z); hi.z=min(hi.z,ti.depth-1-max(0,h.z));
    }
    __device__ bool empty() const {
        return lo.x>hi.x || lo.y>hi.y || lo.z>hi.z;
    }
    __device__ bool contains(EchoCudaLag p) const {
        return p.x>=lo.x && p.x<=hi.x && p.y>=lo.y && p.y<=hi.y && p.z>=lo.z && p.z<=hi.z;
    }
};

struct Event { Box box; unsigned count; };
struct Draw { unsigned random[keep], salt, first; };

using g2s::es::mix;

// Keep only reverse edges during graph construction. Each pass recovers
// the same first n parent IDs from the fixed path ranks and ordered lags.
// Each warp writes to its own slice of shared memory.
constexpr unsigned graphThreads=256, shortLags=256;
__device__ unsigned gatherParents(EchoCudaGrid di, unsigned cell, const unsigned* order,
                                  const EchoCudaLag* offsets, unsigned length, unsigned limit,
                                  unsigned* parents, unsigned* lagIds=nullptr) {
    const unsigned lane=threadIdx.x%width;
    const auto origin=coordinates(di,cell);
    const unsigned rank=order[cell];
    unsigned n=rank==0 && limit ? 1u : 0u;
    if(n && lane==0) {
        parents[0]=cell; // hard-data event includes its centre
        if(lagIds) lagIds[0]=missing;
    }
    for(unsigned base=0;base<length && n<limit;base+=width) {
        const unsigned j=base+lane;
        const EchoCudaLag h=j<length ? offsets[j] : EchoCudaLag{0,0,0};
        const EchoCudaLag q{origin.x+h.x,origin.y+h.y,origin.z+h.z};
        const bool inside=j<length && unsigned(q.x)<unsigned(di.width)
                       && unsigned(q.y)<unsigned(di.height) && unsigned(q.z)<unsigned(di.depth);
        const unsigned parent=inside ? linear(di,q) : 0;
        const bool eligible=inside && (rank ? order[parent]<rank : order[parent]==0);
        const unsigned mask=__ballot_sync(~0u,eligible);
        const unsigned pos=n+__popc(mask & ((1u<<lane)-1));
        if(eligible && pos<limit) {
            parents[pos]=parent;
            if(lagIds) lagIds[pos]=j;
        }
        n+=__popc(mask);
    }
    __syncwarp();
    return min(n,limit);
}

__global__ void dependencies(EchoCudaGrid di, EchoCudaGrid ti, const unsigned* order,
                             const EchoCudaLag* offsets, unsigned length, unsigned limit,
                             Event* events, unsigned* pending, unsigned* ends,
                             unsigned* farCounts, unsigned* queue, unsigned* size) {
    __shared__ unsigned scratch[graphThreads],ids[graphThreads];
    const unsigned cell=(blockIdx.x*blockDim.x+threadIdx.x)/width, lane=threadIdx.x%width;
    if(cell>=unsigned(cellsIn(di))) return;
    unsigned* parents=scratch+(threadIdx.x-lane);
    unsigned* lagIds=ids+(threadIdx.x-lane);
    unsigned n=gatherParents(di,cell,order,offsets,length,limit,parents,lagIds);
    const auto origin=coordinates(di,cell);
    const Box full{{0,0,0},{ti.width-1,ti.height-1,ti.depth-1}};
    Box box=full;
    if(lane<n) box.restrictTo(ti,difference(coordinates(di,parents[lane]),origin));
    box.lo.x=__reduce_max_sync(~0u,box.lo.x); box.hi.x=__reduce_min_sync(~0u,box.hi.x);
    box.lo.y=__reduce_max_sync(~0u,box.lo.y); box.hi.y=__reduce_min_sync(~0u,box.hi.y);
    box.lo.z=__reduce_max_sync(~0u,box.lo.z); box.hi.z=__reduce_min_sync(~0u,box.hi.z);
    __syncwarp();
    // Thin or small training volumes can fail to contain the entire event.
    // As in EchoSamplingModule::append, stop at the first infeasible lag.
    // Only the retained prefix contributes dependencies to the graph.
    if(box.empty()) {
        if(lane==0) {
            box=full;
            for(unsigned i=0;i<n;++i) {
                Box next=box;
                const auto p=coordinates(di,parents[i]);
                next.restrictTo(ti,difference(p,origin));
                if(next.empty()) { n=i; break; }
                box=next;
            }
        }
        n=__shfl_sync(~0u,n,0);
    }
    // A hard cell reads only other fixed values, never their candidate lists.
    const unsigned degree=order[cell] ? n : 0;
    if(lane<degree) {
        atomicAdd(ends+parents[lane],1u);
        if(farCounts && lagIds[lane]>=shortLags) atomicAdd(farCounts+parents[lane],1u);
    }
    if(lane==0) {
        pending[cell]=degree;
        events[cell]={box,n};
        if(!degree) queue[atomicAdd(size,1u)]=cell;
    }
}

// Short edges use the lag ID of the parent relative to its child. A
// separate CSR stores distant children directly. Either CSR can be absent.
// Edges are already known to be in bounds, so decoding uses the signed
// linear offset even at row and slice boundaries.
struct ReverseGraph {
    EchoCudaGrid di;
    const EchoCudaLag* offsets;
    unsigned *shortRows,*directRows;
    unsigned char* lagIds;
    unsigned* direct;

    __device__ void insert(unsigned parent,unsigned lag,unsigned child) const {
        if(shortRows && lag<shortLags) lagIds[atomicSub(shortRows+parent,1u)-1]=static_cast<unsigned char>(lag);
        else direct[atomicSub(directRows+parent,1u)-1]=child;
    }

    struct Row { unsigned shortBegin,directBegin,shortCount,count; };
    __device__ Row row(unsigned parent) const {
        const unsigned a=shortRows ? shortRows[parent] : 0;
        const unsigned b=directRows ? directRows[parent] : 0;
        const unsigned n=shortRows ? shortRows[parent+1]-a : 0;
        return {a,b,n,n+(directRows ? directRows[parent+1]-b : 0)};
    }

    __device__ unsigned child(unsigned parent,Row row,unsigned i) const {
        if(i>=row.shortCount) return direct[row.directBegin+(i-row.shortCount)];
        return unsigned(int(parent)-linear(di,offsets[lagIds[row.shortBegin+i]]));
    }
};

// The final sentinel of each list is its total number of entries.
__global__ void splitEnds(unsigned cells,unsigned* ends,const unsigned* farEnds,unsigned* directRows) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>cells) return;
    const unsigned far=farEnds[i==cells ? cells-1 : i];
    ends[i]-=far;
    directRows[i]=far;
}

// Fill the reverse adjacency lists backwards. After this launch each end
// pointer has become the start of its list. The last entry remains a sentinel.
__global__ void reverseEdges(EchoCudaGrid di, const unsigned* order, const EchoCudaLag* offsets,
                             unsigned length, const unsigned* pending, ReverseGraph graph) {
    __shared__ unsigned scratch[graphThreads],ids[graphThreads];
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x, cell=i/width, lane=i%width;
    if(cell>=unsigned(cellsIn(di)) || !pending[cell]) return;
    unsigned* parents=scratch+(threadIdx.x-lane);
    unsigned* lagIds=ids+(threadIdx.x-lane);
    const unsigned n=gatherParents(di,cell,order,offsets,length,pending[cell],parents,lagIds);
    if(lane<n) graph.insert(parents[lane],lagIds[lane],cell);
}

__global__ void advance(unsigned* queue, unsigned begin, unsigned end, unsigned* size,
                        ReverseGraph graph, unsigned* pending) {
    const unsigned i=begin+(blockIdx.x*blockDim.x+threadIdx.x)/width;
    if(i>=end) return;
    const unsigned parent=queue[i];
    const auto row=graph.row(parent);
    for(unsigned j=threadIdx.x%width;j<row.count;j+=width) {
        const unsigned child=graph.child(parent,row,j);
        if(atomicSub(pending+child,1u)==1) queue[atomicAdd(size,1u)]=child;
    }
}

// A producer's inclusive lifetime ends at the level of its last child.
// Group expirations by the last child's queue position. Intra-level queue
// order is immaterial because acquisitions precede all releases in a level.
__global__ void queuePositions(const unsigned* queue, unsigned cells, unsigned* positions) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cells) positions[queue[i]]=i;
}

__global__ void identitySlots(unsigned cells, unsigned* freeSlots) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cells) freeSlots[i]=i;
}

__global__ void expirations(unsigned cells, ReverseGraph graph, const unsigned* positions,
                            unsigned* heads, unsigned* next) {
    const unsigned cell=(blockIdx.x*blockDim.x+threadIdx.x)/width, lane=threadIdx.x%width;
    if(cell>=cells) return;
    const auto row=graph.row(cell);
    unsigned last=0;
    for(unsigned j=lane;j<row.count;j+=width)
        last=max(last,positions[graph.child(cell,row,j)]);
    last=__reduce_max_sync(~0u,last);
    // Links encode cell+1 so zero terminates a list. A distinct sentinel
    // marks leaves, which do not need a slot at any point in the traversal.
    if(!lane) next[cell]=!row.count ? missing : atomicExch(heads+last,cell+1);
}

struct ListUsage { unsigned live,peak,producers; };

__global__ void acquireSlots(const unsigned* queue, unsigned count, const unsigned* next,
                             const unsigned* freeSlots, unsigned* slots, ListUsage* usage) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const unsigned cell=queue[i];
    if(next[cell]==missing) {
        slots[cell]=missing;
        return;
    }
    const unsigned index=atomicAdd(&usage->live,1u);
    slots[cell]=freeSlots[index];
    atomicMax(&usage->peak,index+1);
    atomicAdd(&usage->producers,1u);
}

__global__ void releaseSlots(const unsigned* heads, unsigned count, const unsigned* next,
                             unsigned* freeSlots, const unsigned* slots, ListUsage* usage) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    for(unsigned link=heads[i];link;link=next[link-1]) {
        const unsigned index=atomicSub(&usage->live,1u)-1;
        freeSlots[index]=slots[link-1];
    }
}

ListUsage planSlots(const unsigned* queue, const std::vector<unsigned>& levels,
                    ReverseGraph graph, unsigned* heads, unsigned* slots) {
    const unsigned cells=levels.back();
    const unsigned blocks=(cells+graphThreads-1)/graphThreads;
    Buffer<unsigned> next(cells);
    Buffer<ListUsage> usage(1);
    usage.clear();
    // Reuse dead graph scratch. First slots holds the inverse queue and
    // heads is the zeroed pending array. Then a row array becomes the free stack.
    queuePositions<<<blocks,graphThreads>>>(queue,cells,slots);
    expirations<<<(cells+7)/8,graphThreads>>>(cells,graph,slots,heads,next.p);
    check(cudaGetLastError());
    unsigned* freeSlots=graph.shortRows ? graph.shortRows : graph.directRows;
    // Virgin stack entries must equal their indices, since only [0,peak)
    // is actually allocated.
    identitySlots<<<blocks,graphThreads>>>(cells,freeSlots);
    for(size_t j=1;j<levels.size();++j) {
        const unsigned begin=levels[j-1], count=levels[j]-begin;
        const unsigned grid=(count+graphThreads-1)/graphThreads;
        acquireSlots<<<grid,graphThreads>>>(queue+begin,count,next.p,freeSlots,slots,usage.p);
        releaseSlots<<<grid,graphThreads>>>(heads+begin,count,next.p,freeSlots,slots,usage.p);
    }
    check(cudaGetLastError());
    ListUsage result;
    usage.download(&result);
    if(result.live || result.peak>result.producers || result.producers>cells)
        throw std::runtime_error("Invalid ES candidate list lifetimes");
    return result;
}

// Retain the native per-cell C++ engine and distributions, including the
// z draw (a singleton for 2D). Capture the first word for ES's exhaustive fallback.
struct Generator {
    using result_type=std::mt19937::result_type;
    std::mt19937 engine;
    bool fresh=true;
    unsigned first=0;
    static constexpr result_type min() { return std::mt19937::min(); }
    static constexpr result_type max() { return std::mt19937::max(); }
    result_type operator()() {
        const auto word=engine();
        if(fresh) { first=word; fresh=false; }
        return word;
    }
};

void proposals(const Event* events, Draw* draws, unsigned cells, EchoCudaGrid ti,
               unsigned seed, unsigned threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(unsigned i=0;i<cells;++i) {
        Generator rng{std::mt19937(g2s::es::cellSeed(seed,i))};
        const auto& e=events[i];
        auto& d=draws[i];
        for(auto& p:d.random) {
            if(!e.count) p=std::uniform_int_distribution<unsigned>(0,cellsIn(ti)-1)(rng);
            else {
                int x=std::uniform_int_distribution<int>(e.box.lo.x,e.box.hi.x)(rng);
                int y=std::uniform_int_distribution<int>(e.box.lo.y,e.box.hi.y)(rng);
                int z=std::uniform_int_distribution<int>(e.box.lo.z,e.box.hi.z)(rng);
                p=linear(ti,{x,y,z});
            }
        }
        d.salt=rng();
        d.first=rng.first;
    }
}

// With -es-device-rng the first warp makes an ordinary draw per axis
// and proposal. It reserves axes 3 and 4 for independent tie salts, and
// 5 for the flat-index draws used by empty neighborhoods.
constexpr unsigned proposalStream=1;
__device__ void deviceProposals(unsigned seed,unsigned cell,EchoCudaGrid ti,const Box& b,Draw& d) {
    const unsigned lane=threadIdx.x;
    const unsigned proposal=lane%keep,axis=lane/keep;
    static_assert(3*keep+2<=width,"A warp must cover all proposals and salts");
    unsigned coord=0;
    if(axis<3) {
        const int lo=axis==0 ? b.lo.x : (axis==1 ? b.lo.y : b.lo.z);
        const int hi=axis==0 ? b.hi.x : (axis==1 ? b.hi.y : b.hi.z);
        coord=lo+g2s::es::philoxDraw(seed,proposalStream,cell,proposal,axis,hi-lo+1);
    }
    const int y=__shfl_sync(~0u,coord,keep+proposal);
    const int z=__shfl_sync(~0u,coord,2*keep+proposal);
    if(lane<keep) d.random[lane]=linear(ti,{int(coord),y,z});
    if(lane==3*keep || lane==3*keep+1) {
        const unsigned salt=g2s::es::philoxWord(seed,proposalStream,cell,0,3+proposal,0);
        if(lane==3*keep) d.salt=salt;
        else d.first=salt;
    }
}

// The CPU bins path ranks by the log of the fraction already informed.
// Find the first rank in each bin on the host. This preserves the CPU's
// boundary rounding without transferring one coefficient per cell.
struct PenaltyBin { unsigned first; float value; };
void penaltyBins(PenaltyBin* bins,const float* curve,unsigned cells,unsigned hardCount) {
    for(unsigned i=0;i<64;++i) {
        unsigned lo=1, hi=cells-hardCount+1;
        while(lo<hi) {
            const unsigned mid=lo+(hi-lo)/2;
            const double f=(double(mid)+hardCount)/cells;
            const int bin=int(std::floor(64.*(1.-std::log(f)/std::log(1.e-4))));
            if(bin<int(i)) lo=mid+1;
            else hi=mid;
        }
        bins[i]={i ? lo : 1u,curve[i]};
    }
}

struct Scoring {
    EchoCudaGrid kernelShape;
    const float* kernel;
    float alpha,penalty;
    const PenaltyBin* bins;

    __device__ float lambda(unsigned rank) const {
        if(!rank) return 0.f;
        if(!bins) return penalty;
        unsigned bin=0;
        #pragma unroll
        for(unsigned step=32;step;step/=2)
            if(bins[bin+step].first<=rank) bin+=step;
        return bins[bin].value;
    }
    __device__ double weight(EchoCudaLag lag) const {
        // The hard-data center has unit weight even when masked in -ki.
        if(!kernel || !(lag.x || lag.y || lag.z)) return 1.;
        return kernel[linear(kernelShape,{lag.x+kernelShape.width/2,
                                          lag.y+kernelShape.height/2,
                                          lag.z+kernelShape.depth/2})];
    }
};

struct Neighborhood {
    EchoCudaLag lag[width];
    int offset[width];
    unsigned parent[width];
    float observed[width];
    unsigned source[width];
    double weight[width];
    float lambda;

    // EchoSamplingModule accumulates squared radii and takes sqrt in float.
    __device__ static double radius(EchoCudaLag h) {
        const float squared=float(h.x)*h.x+float(h.y)*h.y+float(h.z)*h.z;
        return sqrtf(squared);
    }
    // Called by one full warp. Preserve neighbor order in the denominator,
    // individually normalizing by division as in EchoSamplingModule.
    __device__ void normalize(const Scoring& scoring,unsigned n) {
        const unsigned t=threadIdx.x;
        if(t<n) {
            double w=scoring.weight(lag[t]);
            if(scoring.alpha>0.f)
                w*=exp(-scoring.alpha*radius(lag[t])/fmax(1.,radius(lag[n-1])));
            weight[t]=w;
        }
        __syncwarp();
        double sum=0.;
        if(!t) for(unsigned j=0;j<n;++j) sum+=weight[j];
        sum=__shfl_sync(~0u,sum,0);
        __syncwarp();
        if(t<n) weight[t]/=sum;
    }
};

template<bool Counted> using Score=std::conditional_t<Counted,unsigned,double>;

template<bool Counted> struct Candidate {
    Score<Counted> score;
    unsigned tie, index;
    __device__ bool before(Candidate other) const {
        if(index==missing) return false;
        if(other.index==missing) return true;
        return g2s::es::before(score,tie,index,other.score,other.tie,other.index);
    }
};

template<bool Categorical,bool Weighted,bool Bootstrap=false>
__device__ Score<Categorical && !Weighted> distance(const float* center, const Neighborhood& h,
        unsigned n, unsigned p, unsigned tie=0, Candidate<Categorical && !Weighted> cutoff={0,0,missing}) {
    Score<Categorical && !Weighted> score=0;
    if constexpr(Weighted && !Bootstrap) {
        // For every feasible center p, p+offset stays in-bounds in each coordinate.
        if(h.lambda>0.f) {
            unsigned reuse=0;
            for(unsigned j=0;j<n;++j) reuse+=h.source[j]==p+h.offset[j];
            score=h.lambda*float(reuse)/n;
        }
    }
    #pragma unroll 8
    for(unsigned j=0;j<n;++j) {
        const float value=center[h.offset[j]];
        if constexpr(Categorical && !Weighted) score+=value!=h.observed[j];
        else {
            const double w=Weighted ? h.weight[j] : 1./n;
            if constexpr(Categorical) score+=w*float(value!=h.observed[j]);
            else score=g2s::es::accumulateSquared(score,w,value,h.observed[j]);
        }
        if constexpr(Bootstrap) {
            // Ordered nonnegative terms can only increase the score. Check the
            // center and every fourth lag thereafter. Equality can still win
            // on the seeded tie key, so apply the full insertion predicate.
            const Candidate<Categorical && !Weighted> partial{score,tie,p};
            if((j&3u)==0 && !partial.before(cutoff)) break;
        }
    }
    return score;
}

template<bool Counted> struct Best {
    using C=Candidate<Counted>;
    __device__ C operator()(C a,C b) const { return a.before(b) ? a : b; }
};

// Hard-data initialization and the no-propagation fallback both search
// the full feasible box. Each thread keeps its own best eight. Merge the
// sorted lists by reducing their heads, dropping only the winning head.
template<int Threads,bool Categorical,bool Weighted>
__device__ void bootstrap(const float* ti, EchoCudaGrid grid, const Neighborhood& h,
                          Event e, unsigned salt, unsigned* result,
                          typename cub::BlockReduce<Candidate<Categorical && !Weighted>,Threads>::TempStorage& scratch) {
    using C=Candidate<Categorical && !Weighted>;
    using Reduction=cub::BlockReduce<C,Threads>;
    C top[keep];
    for(auto& c:top) c={0,0,missing};
    const Box b=e.box;
    const EchoCudaGrid extent{b.hi.x-b.lo.x+1,b.hi.y-b.lo.y+1,b.hi.z-b.lo.z+1};
    for(unsigned i=threadIdx.x;i<unsigned(cellsIn(extent));i+=Threads) {
        const auto q=coordinates(extent,i);
        const unsigned p=linear(grid,{q.x+b.lo.x,q.y+b.lo.y,q.z+b.lo.z});
        const unsigned tie=mix(p^salt);
        C c{distance<Categorical,Weighted,true>(ti+p,h,e.count,p,tie,top[keep-1]),tie,p};
        if(!c.before(top[keep-1])) continue;
        #pragma unroll
        for(unsigned j=0;j<keep;++j) if(c.before(top[j])) {
            const auto temp=top[j];
            top[j]=c;
            c=temp;
        }
    }
    #pragma unroll 1
    for(unsigned r=0;r<keep;++r) {
        const C best=Reduction(scratch).Reduce(top[0],Best<Categorical && !Weighted>());
        if(!threadIdx.x) result[r]=best.index;
        __syncthreads();
        if(top[0].index==result[r]) {
            #pragma unroll
            for(unsigned j=1;j<keep;++j) top[j-1]=top[j];
            top[keep-1]={0,0,missing};
        }
    }
}

struct Job {
    EchoCudaGrid destination,training;
    const unsigned *slots,*order;
    const EchoCudaLag* offsets;
    unsigned length;
    const Event* events;
    const Draw* draws;
    const float *ti,*seeds;
    float k;
    unsigned *lists,*sources;
    float* di;
    unsigned seed,adaptiveCount;
    double adaptiveThreshold;
    g2s::es::AdaptiveStats* adaptiveStats;
    unsigned adaptiveBatch;
    g2s::es::Support support;
    Scoring scoring;
};

template<int Threads,bool Categorical,bool Weighted>
__global__ void sample(Job job, const unsigned* queue) {
    constexpr int items=(width*keep+keep+Threads-1)/Threads;
    using C=Candidate<Categorical && !Weighted>;
    using Reduction=cub::BlockReduce<C,Threads>;
    __shared__ typename Reduction::TempStorage scratch;
    __shared__ Neighborhood h;
    __shared__ unsigned winners[keep];
    const unsigned cell=queue[blockIdx.x], t=threadIdx.x;
    const Event e=job.events[cell];
    __shared__ Draw generated;
    const unsigned slot=job.slots[cell];
    auto* out=slot==missing ? nullptr : job.lists+slot*keep;
    if(!job.order[cell] && !out) {
        if(!t) job.sources[cell]=missing;
        return;
    }
    if(!e.count) {
        if(t<keep && (out || !t)) {
            const unsigned p=job.draws ? job.draws[cell].random[t]
                : g2s::es::philoxDraw(job.seed,proposalStream,cell,t,5,cellsIn(job.training));
            if(out) out[t]=p;
            if(!t) {
                job.sources[cell]=p;
                job.di[cell]=job.ti[p];
            }
        }
        return;
    }
    // The existing neighborhood barrier also publishes the shared draws.
    if(!job.draws && job.order[cell] && t<width)
        deviceProposals(job.seed,cell,job.training,e.box,generated);
    if(t<width) gatherParents(job.destination,cell,job.order,job.offsets,job.length,e.count,h.parent);
    if(t<e.count) {
        const unsigned p=h.parent[t];
        h.lag[t]=difference(coordinates(job.destination,p),coordinates(job.destination,cell));
        h.offset[t]=linear(job.training,h.lag[t]);
        h.observed[t]=job.di[p];
        if constexpr(Weighted) {
            // Fixed cells can share this level and never read source indices.
            if(job.order[cell] && (job.scoring.bins || job.scoring.penalty>0.f))
                h.source[t]=job.sources[p];
            if(!t) h.lambda=job.scoring.lambda(job.order[cell]);
        }
    }
    __syncthreads();
    if constexpr(Weighted) {
        if(t<width) h.normalize(job.scoring,e.count);
        __syncthreads();
    }
    if(!job.order[cell]) {
        // Match initHardData. Other hard cells in this level may read di[cell],
        // so leave the uploaded conditioning value untouched.
        bootstrap<Threads,Categorical,Weighted>(job.ti,job.training,h,e,mix(cell^job.seed),winners,scratch);
        if(t<keep) out[t]=winners[t];
        if(!t) job.sources[cell]=missing;
        return;
    }
    C candidates[items];
    bool propagated=false;
    const Draw& d=job.draws ? job.draws[cell] : generated;
    const unsigned salt=d.salt;
    #pragma unroll
    for(int j=0;j<items;++j) {
        const unsigned i=t+Threads*j;
        unsigned p=missing;
        if(i<keep) p=d.random[i];
        else if(i<(e.count+1)*keep) {
            const unsigned v=i/keep-1;
            const unsigned q=job.lists[job.slots[h.parent[v]]*keep+i%keep];
            if(q!=missing) {
                const auto center=difference(coordinates(job.training,q),h.lag[v]);
                if(e.box.contains(center)) {
                    p=linear(job.training,center);
                    propagated=true;
                }
            }
        }
        candidates[j]={0,0,missing};
        if(p!=missing) candidates[j]={distance<Categorical,Weighted>(job.ti+p,h,e.count,p),mix(p^salt),p};
    }
    if(__syncthreads_or(propagated)) {
        // Probe the best ordinary candidate before optionally injecting up
        // to one new centre per lane. No extra random state is stored per cell.
        C extra{0,0,missing};
        using Choose=Best<Categorical && !Weighted>;
        Score<Categorical && !Weighted> initial=0;
        if(job.adaptiveCount) {
            C local{0,0,missing};
            #pragma unroll
            for(auto c:candidates) local=Choose()(local,c);
            C best=Reduction(scratch).Reduce(local,Choose());
            double floor=0.;
            if(!t) {
                initial=best.score;
                if(job.adaptiveBatch) {
                    for(unsigned j=0;j<e.count;++j) {
                        const double w=Weighted ? h.weight[j] : 1./e.count;
                        floor=job.support.accumulate(floor,h.parent[j],h.observed[j],w,Categorical);
                    }
                }
            }
            // Proposal i belongs to lane i for the entire search. Already
            // drawn candidates stay live for the final distinct top eight.
            unsigned drawn=0;
            const unsigned batch=job.adaptiveBatch ? job.adaptiveBatch : job.adaptiveCount;
            while(drawn<job.adaptiveCount) {
                bool poor=false;
                if(!t) {
                    double score=best.score;
                    if constexpr(Categorical && !Weighted) score/=e.count;
                    const bool uniform=Categorical && (!Weighted ||
                        (!job.scoring.kernel && job.scoring.alpha==0.f && h.lambda==0.f));
                    poor=g2s::es::excess(score,floor,e.count,uniform)>job.adaptiveThreshold;
                }
                // Only thread zero owns the reduction output. Publish its
                // decision and synchronize before reusing CUB's workspace.
                if(!__syncthreads_or(poor)) break;
                const unsigned end=min(drawn+batch,job.adaptiveCount);
                if(t>=drawn && t<end) {
                    const auto& b=e.box;
                    using g2s::es::adaptiveDraw;
                    const EchoCudaLag point{
                        b.lo.x+int(adaptiveDraw(job.seed,cell,t,0,b.hi.x-b.lo.x+1)),
                        b.lo.y+int(adaptiveDraw(job.seed,cell,t,1,b.hi.y-b.lo.y+1)),
                        b.lo.z+int(adaptiveDraw(job.seed,cell,t,2,b.hi.z-b.lo.z+1))};
                    const unsigned p=linear(job.training,point);
                    extra={distance<Categorical,Weighted>(job.ti+p,h,e.count,p),mix(p^salt),p};
                }
                drawn=end;
                if(drawn<job.adaptiveCount) {
                    const C probe=Reduction(scratch).Reduce(extra,Choose());
                    if(!t) best=Choose()(best,probe);
                }
            }
            if(!t && drawn) {
                atomicAdd(&job.adaptiveStats->events,1u);
                atomicAdd(&job.adaptiveStats->draws,static_cast<unsigned long long>(drawn));
            }
        }
        // mix is bijective. Removing every copy of the winning centre gives
        // the same distinct top eight as sorting and uniquing before ranking.
        #pragma unroll 1
        for(unsigned r=0;r<keep;++r) {
            C local=extra;
            #pragma unroll
            for(auto c:candidates) local=Best<Categorical && !Weighted>()(local,c);
            const C best=Reduction(scratch).Reduce(local,Best<Categorical && !Weighted>());
            if(!t) {
                winners[r]=best.index;
                if(job.adaptiveCount && !r && best.score<initial)
                    atomicAdd(&job.adaptiveStats->improved,1u);
            }
            __syncthreads();
            #pragma unroll
            for(auto& c:candidates) if(c.index==winners[r]) c.index=missing;
            if(extra.index==winners[r]) extra.index=missing;
        }
    } else {
        bootstrap<Threads,Categorical,Weighted>(job.ti,job.training,h,e,d.first,winners,scratch);
    }
    __syncthreads();
    if(out && t<keep) out[t]=winners[t];
    if(!t) {
        unsigned j=g2s::es::selectedRank(job.seeds[job.order[cell]-1],job.k,keep);
        while(j && winners[j]==missing) --j;
        const unsigned p=winners[j];
        job.sources[cell]=p;
        job.di[cell]=job.ti[p];
    }
}

template<int Threads,bool Categorical,bool Weighted>
void traverse(Job job, const unsigned* queue, const std::vector<unsigned>& levels) {
    for(size_t j=1;j<levels.size();++j)
        sample<Threads,Categorical,Weighted><<<levels[j]-levels[j-1],Threads>>>(job,queue+levels[j-1]);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}
int deviceUuid(int ordinal,unsigned char* bytes) {
    cudaDeviceProp info{};
    check(cudaGetDeviceProperties(&info,ordinal));
    std::memcpy(bytes,info.uuid.bytes,16);
    return 1;
}

// Release the scan scratch before allocating edge storage.
unsigned scanEnds(unsigned* counts,unsigned length) {
    size_t bytes=0;
    check(cub::DeviceScan::InclusiveSum(nullptr,bytes,counts,counts,length));
    Buffer<unsigned char> temp(bytes);
    check(cub::DeviceScan::InclusiveSum(temp.p,bytes,counts,counts,length));
    unsigned total;
    check(cudaMemcpy(&total,counts+length-1,sizeof(total),cudaMemcpyDeviceToHost));
    return total;
}

void echoCuda(const EchoCudaRequest& request) {
    const auto& [report,device,blockSize,threads,training,destination,categorical,
                 ti,di,sources,order,offsets,length,neighbors,seed,k,seeds,hardCount,
                 adaptiveCount,adaptiveThreshold,adaptiveStats,kernelShape,kernel,
                 alpha,penalties,penaltyCount,deviceRng,adaptiveBatch,support]=request;
    using Clock=std::chrono::steady_clock;
    auto last=Clock::now();
    auto mark=[&last,log=request.report](const char* stage) {
        const auto now=Clock::now();
        fprintf(log,"[CUDA] %s_ms=%.3f\n",stage,std::chrono::duration<double,std::milli>(now-last).count());
        last=now;
    };
    int count=0;
    check(cudaGetDeviceCount(&count));
    const int ordinal=g2s::resolveCudaDevice(device,count,deviceUuid);
    if(ordinal<0) throw std::invalid_argument("Invalid or unavailable ES CUDA device");
    check(cudaSetDevice(ordinal));
    cudaDeviceProp info{};
    check(cudaGetDeviceProperties(&info,ordinal));
    if(info.major<8) throw std::runtime_error("ES CUDA requires compute capability 8.0 or later");
    fprintf(report,"[CUDA] device=%s pci=%02x:%02x\n",info.name,info.pciBusID,info.pciDeviceID);
    const unsigned cells=cellsIn(destination);
    if(hardCount>cells) throw std::invalid_argument("Invalid ES hard-data count");
    if(hardCount==cells) {
        std::fill_n(sources,cells,missing);
        *adaptiveStats={};
        return;
    }
    Buffer<unsigned> ranks(cells),slots(cells),queue(cells);
    Buffer<Event> events(cells);
    ranks.upload(order);
    Buffer<EchoCudaLag> deviceLags(length ? length : 1);
    if(length) deviceLags.upload(offsets);
    std::vector<unsigned> levels{0};
    ListUsage usage{};
    {
        Buffer<unsigned> ends(cells+1),pending(cells),size(1);
        ends.clear();
        size.clear();
        // Borrow slots for the distant-edge counts through the scans. No
        // extra row array is allocated until the exact savings are known.
        unsigned* farCounts=length>shortLags ? slots.p : nullptr;
        if(farCounts) slots.clear();
        mark("setup");
        const unsigned blocks=(cells+7)/8;
        dependencies<<<blocks,graphThreads>>>(destination,training,ranks.p,deviceLags.p,length,
                                     neighbors,events.p,pending.p,ends.p,farCounts,queue.p,size.p);
        check(cudaGetLastError());
        const unsigned total=scanEnds(ends.p,cells+1);
        const unsigned far=farCounts ? scanEnds(farCounts,cells) : 0;
        // A sparse graph can cost less as a single direct CSR. Keep all
        // edges in that format if splitting would not cover the second row array.
        const bool split=far && size_t(total-far)*(sizeof(unsigned)-1)>ends.bytes;
        const bool compact=!far || split;
        const unsigned lagCount=compact ? total-far : 0;
        Buffer<unsigned> extraRows(split ? cells+1 : 0),direct(total-lagCount);
        Buffer<unsigned char> lagIds(lagCount);
        if(split) {
            splitEnds<<<(cells+graphThreads)/graphThreads,graphThreads>>>(cells,ends.p,farCounts,extraRows.p);
            check(cudaGetLastError());
        }
        ReverseGraph graph{destination,deviceLags.p,compact ? ends.p : nullptr,
                           compact ? extraRows.p : ends.p,lagIds.p,direct.p};
        reverseEdges<<<blocks,graphThreads>>>(destination,ranks.p,deviceLags.p,length,pending.p,graph);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        mark("graph");
        // A launch boundary publishes the preceding level. No cell waits
        // inside a block for work that has not yet been scheduled.
        while(levels.back()<cells) {
            unsigned begin=levels.back(),end;
            size.download(&end);
            if(end<=begin || end>cells) throw std::runtime_error("Invalid ES dependency queue");
            levels.push_back(end);
            if(end<cells) {
                advance<<<(end-begin+7)/8,256>>>(queue.p,begin,end,size.p,graph,pending.p);
                check(cudaGetLastError());
            }
        }
        fprintf(report,"[CUDA] edges=%u levels=%zu cells=%u\n",total,levels.size()-1,cells);
        mark("levels");
        pending.clear();
        usage=planSlots(queue.p,levels,graph,pending.p,slots.p);
        fprintf(report,"[CUDA] forward_graph_bytes=0 reverse_graph_bytes=%zu\n",
                lagIds.bytes+direct.bytes+extraRows.bytes);
        fprintf(report,"[CUDA] reverse_graph_format=%s lag8_edges=%u direct_edges=%u "
                       "extra_row_bytes=%zu base_row_bytes=%zu\n",
                split ? "lag8+u32" : compact ? "lag8" : "u32",
                lagCount,total-lagCount,extraRows.bytes,ends.bytes);
        fprintf(report,"[CUDA] list_slots=%u list_producers=%u list_bytes=%zu dense_list_bytes=%zu slot_map_bytes=%zu\n",
                usage.peak,usage.producers,size_t(usage.peak)*keep*sizeof(unsigned),
                size_t(cells)*keep*sizeof(unsigned),slots.bytes);
        mark("list_slots");
    }
    Buffer<Draw> draws(deviceRng ? 0 : cells);
    if(!deviceRng) {
        std::unique_ptr<Event[]> hostEvents(new Event[cells]);
        std::unique_ptr<Draw[]> hostDraws(new Draw[cells]);
        events.download(hostEvents.get());
        proposals(hostEvents.get(),hostDraws.get(),cells,training,seed,threads);
        draws.upload(hostDraws.get());
    }
    fprintf(report,"[CUDA] proposal_rng=%s event_download_bytes=%zu draw_upload_bytes=%zu\n",
            deviceRng ? "philox" : "mt19937",deviceRng ? size_t(0) : events.bytes,draws.bytes);
    Buffer<float> patterns(cellsIn(training)),randomSeeds(cells-hardCount),values(cells);
    Buffer<unsigned> lists(size_t(usage.peak)*keep),indices(cells);
    patterns.upload(ti);
    // Draws are indexed by simulated path rank. Hard data have rank zero.
    randomSeeds.upload(seeds);
    if(hardCount) values.upload(di);
    Buffer<g2s::es::AdaptiveStats> stats(adaptiveCount ? 1 : 0);
    if(adaptiveCount) stats.clear();
    auto deviceSupport=support;
    Buffer<unsigned> absent(support.absent ? (cells+31)/32 : 0);
    if(support.absent) {
        absent.upload(support.absent);
        deviceSupport.absent=absent.p;
    }
    Buffer<float> kernelData(kernel ? cellsIn(kernelShape) : 0);
    if(kernel) kernelData.upload(kernel);
    Buffer<PenaltyBin> curve(penaltyCount==64 ? 64 : 0);
    if(curve.p) {
        PenaltyBin bins[64];
        penaltyBins(bins,penalties,cells,hardCount);
        curve.upload(bins);
    }
    const Scoring scoring{kernelShape,kernelData.p,alpha,penalties[0],curve.p};
    mark("draws_and_transfers");
    Job job{destination,training,slots.p,ranks.p,deviceLags.p,length,events.p,
            draws.p,patterns.p,randomSeeds.p,k,lists.p,indices.p,values.p,
            seed,adaptiveCount,adaptiveThreshold,stats.p,adaptiveBatch,deviceSupport,scoring};
    const bool weighted=kernel || alpha>0.f || curve.p || penalties[0]>0.f;
    auto run=[&,block=request.blockSize](auto category,auto useWeights) {
        constexpr bool cat=decltype(category)::value, w=decltype(useWeights)::value;
        if(block==32) traverse<32,cat,w>(job,queue.p,levels);
        else traverse<128,cat,w>(job,queue.p,levels);
    };
    if(categorical) {
        if(weighted) run(std::true_type{},std::true_type{});
        else run(std::true_type{},std::false_type{});
    } else {
        if(weighted) run(std::false_type{},std::true_type{});
        else run(std::false_type{},std::false_type{});
    }
    mark("sample");
    values.download(di);
    indices.download(sources);
    if(adaptiveCount) stats.download(adaptiveStats);
    mark("readback");
}

} // namespace

extern "C" int g2s_echo_cuda_v4(const EchoCudaRequest* request,char* error,size_t capacity) {
    try {
        echoCuda(*request);
        return 0;
    } catch(const std::exception& e) {
        std::snprintf(error,capacity,"%s",e.what());
        return 1;
    }
}
