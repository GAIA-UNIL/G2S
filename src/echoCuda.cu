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

// Both grids are x-fastest. A 2D image has one slice and still consumes
// the same z draw as the native sampler. Never shift a flat index across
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
constexpr unsigned graphThreads=256;
__device__ unsigned gatherParents(EchoCudaGrid di, unsigned cell, const unsigned* order,
                                  const EchoCudaLag* offsets, unsigned length, unsigned limit,
                                  unsigned* parents) {
    const unsigned lane=threadIdx.x%width;
    const auto origin=coordinates(di,cell);
    const unsigned rank=order[cell];
    unsigned n=rank==0 && limit ? 1u : 0u;
    if(n && lane==0) parents[0]=cell; // hard-data event includes its centre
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
        if(eligible && pos<limit) parents[pos]=parent;
        n+=__popc(mask);
    }
    __syncwarp();
    return min(n,limit);
}

__global__ void dependencies(EchoCudaGrid di, EchoCudaGrid ti, const unsigned* order,
                             const EchoCudaLag* offsets, unsigned length, unsigned limit,
                             Event* events, unsigned* pending, unsigned* ends,
                             unsigned* queue, unsigned* size) {
    __shared__ unsigned scratch[graphThreads];
    const unsigned cell=(blockIdx.x*blockDim.x+threadIdx.x)/width, lane=threadIdx.x%width;
    if(cell>=unsigned(cellsIn(di))) return;
    unsigned* parents=scratch+(threadIdx.x-lane);
    unsigned n=gatherParents(di,cell,order,offsets,length,limit,parents);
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
    if(lane<degree) atomicAdd(ends+parents[lane],1u);
    if(lane==0) {
        pending[cell]=degree;
        events[cell]={box,n};
        if(!degree) queue[atomicAdd(size,1u)]=cell;
    }
}

// Fill the reverse adjacency lists backwards. After this launch each end
// pointer has become the start of its list. The last entry remains a sentinel.
__global__ void reverseEdges(EchoCudaGrid di, const unsigned* order, const EchoCudaLag* offsets,
                             unsigned length, const unsigned* pending, unsigned* ends,
                             unsigned* children) {
    __shared__ unsigned scratch[graphThreads];
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x, cell=i/width, lane=i%width;
    if(cell>=unsigned(cellsIn(di)) || !pending[cell]) return;
    unsigned* parents=scratch+(threadIdx.x-lane);
    const unsigned n=gatherParents(di,cell,order,offsets,length,pending[cell],parents);
    if(lane<n) children[atomicSub(ends+parents[lane],1u)-1]=cell;
}

__global__ void advance(unsigned* queue, unsigned begin, unsigned end, unsigned* size,
                        const unsigned* starts, const unsigned* children, unsigned* pending) {
    const unsigned i=begin+(blockIdx.x*blockDim.x+threadIdx.x)/width;
    if(i>=end) return;
    const unsigned parent=queue[i];
    for(unsigned j=starts[parent]+threadIdx.x%width;j<starts[parent+1];j+=width) {
        unsigned child=children[j];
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

__global__ void expirations(unsigned cells, const unsigned* starts, const unsigned* children,
                            const unsigned* positions, unsigned* heads, unsigned* next) {
    const unsigned cell=(blockIdx.x*blockDim.x+threadIdx.x)/width, lane=threadIdx.x%width;
    if(cell>=cells) return;
    const unsigned begin=starts[cell], end=starts[cell+1];
    unsigned last=0;
    for(unsigned j=begin+lane;j<end;j+=width)
        last=max(last,positions[children[j]]);
    last=__reduce_max_sync(~0u,last);
    // Links encode cell+1 so zero terminates a list. A distinct sentinel
    // marks leaves, which do not need a slot at any point in the traversal.
    if(!lane) next[cell]=begin==end ? missing : atomicExch(heads+last,cell+1);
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
                    unsigned* starts, const unsigned* children, unsigned* heads, unsigned* slots) {
    const unsigned cells=levels.back();
    const unsigned blocks=(cells+graphThreads-1)/graphThreads;
    Buffer<unsigned> next(cells);
    Buffer<ListUsage> usage(1);
    usage.clear();
    // Reuse dead graph scratch. First slots holds the inverse queue and
    // heads is the zeroed pending array. Then starts becomes the free stack.
    queuePositions<<<blocks,graphThreads>>>(queue,cells,slots);
    expirations<<<(cells+7)/8,graphThreads>>>(cells,starts,children,slots,heads,next.p);
    check(cudaGetLastError());
    unsigned* freeSlots=starts;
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

struct Neighborhood {
    EchoCudaLag lag[width];
    int offset[width];
    unsigned parent[width];
    float observed[width];
};

template<bool Categorical> using Score=std::conditional_t<Categorical,unsigned,double>;

template<bool Categorical>
__device__ Score<Categorical> distance(const float* center, const Neighborhood& h, unsigned n) {
    Score<Categorical> score=0;
    const double weight=1.0/n;
    #pragma unroll 8
    for(unsigned j=0;j<n;++j) {
        const float value=center[h.offset[j]];
        if constexpr(Categorical) score+=value!=h.observed[j];
        else score=g2s::es::accumulateSquared(score,weight,value,h.observed[j]);
    }
    return score;
}

template<bool Categorical> struct Candidate {
    Score<Categorical> score;
    unsigned tie, index;
    __device__ bool before(Candidate other) const {
        if(index==missing) return false;
        if(other.index==missing) return true;
        return g2s::es::before(score,tie,index,other.score,other.tie,other.index);
    }
};

template<bool Categorical> struct Best {
    using C=Candidate<Categorical>;
    __device__ C operator()(C a,C b) const { return a.before(b) ? a : b; }
};

// Hard-data initialization and the no-propagation fallback both search
// the full feasible box. Each thread keeps its own best eight. Merge the
// sorted lists by reducing their heads, dropping only the winning head.
template<int Threads,bool Categorical>
__device__ void bootstrap(const float* ti, EchoCudaGrid grid, const Neighborhood& h,
                          Event e, unsigned salt, unsigned* result,
                          typename cub::BlockReduce<Candidate<Categorical>,Threads>::TempStorage& scratch) {
    using C=Candidate<Categorical>;
    using Reduction=cub::BlockReduce<C,Threads>;
    C top[keep];
    for(auto& c:top) c={0,0,missing};
    const Box b=e.box;
    const EchoCudaGrid extent{b.hi.x-b.lo.x+1,b.hi.y-b.lo.y+1,b.hi.z-b.lo.z+1};
    for(unsigned i=threadIdx.x;i<unsigned(cellsIn(extent));i+=Threads) {
        const auto q=coordinates(extent,i);
        const unsigned p=linear(grid,{q.x+b.lo.x,q.y+b.lo.y,q.z+b.lo.z});
        C c{distance<Categorical>(ti+p,h,e.count),mix(p^salt),p};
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
        const C best=Reduction(scratch).Reduce(top[0],Best<Categorical>());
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
    unsigned* adaptiveEvents;
};

template<int Threads,bool Categorical>
__global__ void sample(Job job, const unsigned* queue) {
    constexpr int items=(width*keep+keep+Threads-1)/Threads;
    using C=Candidate<Categorical>;
    using Reduction=cub::BlockReduce<C,Threads>;
    __shared__ typename Reduction::TempStorage scratch;
    __shared__ Neighborhood h;
    __shared__ unsigned winners[keep];
    const unsigned cell=queue[blockIdx.x], t=threadIdx.x;
    const Event e=job.events[cell];
    const auto& d=job.draws[cell];
    const unsigned slot=job.slots[cell];
    auto* out=slot==missing ? nullptr : job.lists+slot*keep;
    if(!job.order[cell] && !out) {
        if(!t) job.sources[cell]=missing;
        return;
    }
    if(!e.count) {
        if(out && t<keep) out[t]=d.random[t];
        if(!t) {
            job.sources[cell]=d.random[0];
            job.di[cell]=job.ti[d.random[0]];
        }
        return;
    }
    if(t<width) gatherParents(job.destination,cell,job.order,job.offsets,job.length,e.count,h.parent);
    if(t<e.count) {
        const unsigned p=h.parent[t];
        h.lag[t]=difference(coordinates(job.destination,p),coordinates(job.destination,cell));
        h.offset[t]=linear(job.training,h.lag[t]);
        h.observed[t]=job.di[p];
    }
    __syncthreads();
    if(!job.order[cell]) {
        // Match initHardData. Other hard cells in this level may read di[cell],
        // so leave the uploaded conditioning value untouched.
        bootstrap<Threads,Categorical>(job.ti,job.training,h,e,mix(cell^job.seed),winners,scratch);
        if(t<keep) out[t]=winners[t];
        if(!t) job.sources[cell]=missing;
        return;
    }
    C candidates[items];
    bool propagated=false;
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
        if(p!=missing) candidates[j]={distance<Categorical>(job.ti+p,h,e.count),mix(p^salt),p};
    }
    if(__syncthreads_or(propagated)) {
        // Probe the best ordinary candidate before optionally injecting up
        // to one new centre per lane. No extra random state is stored per cell.
        C extra{0,0,missing};
        if(job.adaptiveCount) {
            C local{0,0,missing};
            #pragma unroll
            for(auto c:candidates) local=Best<Categorical>()(local,c);
            const C best=Reduction(scratch).Reduce(local,Best<Categorical>());
            const bool poor=!t && (Categorical ? double(best.score)/e.count : double(best.score))
                                    >job.adaptiveThreshold;
            if(__syncthreads_or(poor) && t<job.adaptiveCount) {
                if(!t) atomicAdd(job.adaptiveEvents,1u);
                const auto& b=e.box;
                using g2s::es::adaptiveDraw;
                const EchoCudaLag point{
                    b.lo.x+int(adaptiveDraw(job.seed,cell,t,0,b.hi.x-b.lo.x+1)),
                    b.lo.y+int(adaptiveDraw(job.seed,cell,t,1,b.hi.y-b.lo.y+1)),
                    b.lo.z+int(adaptiveDraw(job.seed,cell,t,2,b.hi.z-b.lo.z+1))};
                const unsigned p=linear(job.training,point);
                extra={distance<Categorical>(job.ti+p,h,e.count),mix(p^salt),p};
            }
        }
        // mix is bijective. Removing every copy of the winning centre gives
        // the same distinct top eight as sorting and uniquing before ranking.
        #pragma unroll 1
        for(unsigned r=0;r<keep;++r) {
            C local=extra;
            #pragma unroll
            for(auto c:candidates) local=Best<Categorical>()(local,c);
            const C best=Reduction(scratch).Reduce(local,Best<Categorical>());
            if(!t) winners[r]=best.index;
            __syncthreads();
            #pragma unroll
            for(auto& c:candidates) if(c.index==winners[r]) c.index=missing;
            if(extra.index==winners[r]) extra.index=missing;
        }
    } else {
        bootstrap<Threads,Categorical>(job.ti,job.training,h,e,d.first,winners,scratch);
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

template<int Threads,bool Categorical>
void traverse(Job job, const unsigned* queue, const std::vector<unsigned>& levels) {
    for(size_t j=1;j<levels.size();++j)
        sample<Threads,Categorical><<<levels[j]-levels[j-1],Threads>>>(job,queue+levels[j-1]);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}
int deviceUuid(int ordinal,unsigned char* bytes) {
    cudaDeviceProp info{};
    check(cudaGetDeviceProperties(&info,ordinal));
    std::memcpy(bytes,info.uuid.bytes,16);
    return 1;
}

void echoCuda(const EchoCudaRequest& request) {
    const auto& [report,device,blockSize,threads,training,destination,categorical,
                 ti,di,sources,order,offsets,length,neighbors,seed,k,seeds,hardCount,
                 adaptiveCount,adaptiveThreshold,adaptiveEvents]=request;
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
        *adaptiveEvents=0;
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
        mark("setup");
        const unsigned blocks=(cells+7)/8;
        dependencies<<<blocks,graphThreads>>>(destination,training,ranks.p,deviceLags.p,length,
                                     neighbors,events.p,pending.p,ends.p,queue.p,size.p);
        check(cudaGetLastError());
        size_t bytes=0;
        check(cub::DeviceScan::InclusiveSum(nullptr,bytes,ends.p,ends.p,cells+1));
        Buffer<unsigned char> temp(bytes);
        check(cub::DeviceScan::InclusiveSum(temp.p,bytes,ends.p,ends.p,cells+1));
        unsigned total=0;
        check(cudaMemcpy(&total,ends.p+cells,sizeof(total),cudaMemcpyDeviceToHost));
        Buffer<unsigned> children(total ? total : 1);
        reverseEdges<<<blocks,graphThreads>>>(destination,ranks.p,deviceLags.p,length,
                                               pending.p,ends.p,children.p);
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
                advance<<<(end-begin+7)/8,256>>>(queue.p,begin,end,size.p,ends.p,children.p,pending.p);
                check(cudaGetLastError());
            }
        }
        fprintf(report,"[CUDA] edges=%u levels=%zu cells=%u\n",total,levels.size()-1,cells);
        mark("levels");
        pending.clear();
        usage=planSlots(queue.p,levels,ends.p,children.p,pending.p,slots.p);
        fprintf(report,"[CUDA] forward_graph_bytes=0 reverse_graph_bytes=%zu\n",
                size_t(total)*sizeof(unsigned));
        fprintf(report,"[CUDA] list_slots=%u list_producers=%u list_bytes=%zu dense_list_bytes=%zu slot_map_bytes=%zu\n",
                usage.peak,usage.producers,size_t(usage.peak)*keep*sizeof(unsigned),
                size_t(cells)*keep*sizeof(unsigned),slots.bytes);
        mark("list_slots");
    }
    Buffer<Draw> draws(cells);
    {
        std::unique_ptr<Event[]> hostEvents(new Event[cells]);
        std::unique_ptr<Draw[]> hostDraws(new Draw[cells]);
        events.download(hostEvents.get());
        proposals(hostEvents.get(),hostDraws.get(),cells,training,seed,threads);
        draws.upload(hostDraws.get());
    }
    Buffer<float> patterns(cellsIn(training)),randomSeeds(cells-hardCount),values(cells);
    Buffer<unsigned> lists(size_t(usage.peak)*keep),indices(cells);
    patterns.upload(ti);
    // Draws are indexed by simulated path rank. Hard data have rank zero.
    randomSeeds.upload(seeds);
    if(hardCount) values.upload(di);
    Buffer<unsigned> triggered(adaptiveCount ? 1 : 0);
    if(adaptiveCount) triggered.clear();
    mark("draws_and_transfers");
    Job job{destination,training,slots.p,ranks.p,deviceLags.p,length,events.p,
            draws.p,patterns.p,randomSeeds.p,k,lists.p,indices.p,values.p,
            seed,adaptiveCount,adaptiveThreshold,triggered.p};
    if(categorical) {
        if(blockSize==32) traverse<32,true>(job,queue.p,levels);
        else traverse<128,true>(job,queue.p,levels);
    } else {
        if(blockSize==32) traverse<32,false>(job,queue.p,levels);
        else traverse<128,false>(job,queue.p,levels);
    }
    mark("sample");
    values.download(di);
    indices.download(sources);
    if(adaptiveCount) triggered.download(adaptiveEvents);
    mark("readback");
}

} // namespace

extern "C" int g2s_echo_cuda_v3(const EchoCudaRequest* request,char* error,size_t capacity) {
    try {
        echoCuda(*request);
        return 0;
    } catch(const std::exception& e) {
        std::snprintf(error,capacity,"%s",e.what());
        return 1;
    }
}
