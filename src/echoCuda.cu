// Optional CUDA backend for native G2S Echo Sampling. GNU GPL v3 or later.
#include "echoCuda.hpp"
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
    explicit Buffer(size_t n):bytes(n*sizeof(T)) { check(cudaMalloc(&p,bytes)); }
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

__host__ __device__ unsigned mix(unsigned x) {
    x^=x>>16; x*=0x7feb352dU; x^=x>>15; x*=0x846ca68bU; x^=x>>16;
    return x;
}

// One warp per cell. Compact eligible offsets in the exact order produced by
// es.cpp, including its stable ordering of offsets at equal distance.
__global__ void dependencies(EchoCudaGrid di, EchoCudaGrid ti, const unsigned* order,
                             const EchoCudaLag* offsets, unsigned length, unsigned limit,
                             unsigned* parents, Event* events, unsigned* pending,
                             unsigned* ends, unsigned* queue, unsigned* size) {
    const unsigned cell=(blockIdx.x*blockDim.x+threadIdx.x)/width, lane=threadIdx.x%width;
    if(cell>=unsigned(cellsIn(di))) return;
    const auto origin=coordinates(di,cell);
    const unsigned rank=order[cell];
    const Box full{{0,0,0},{ti.width-1,ti.height-1,ti.depth-1}};
    Box box=full;
    unsigned n=0;
    for(unsigned base=0;base<length && n<limit;base+=width) {
        const unsigned j=base+lane;
        const EchoCudaLag h=j<length ? offsets[j] : EchoCudaLag{0,0,0};
        const EchoCudaLag q{origin.x+h.x,origin.y+h.y,origin.z+h.z};
        const bool inside=unsigned(q.x)<unsigned(di.width) && unsigned(q.y)<unsigned(di.height)
                       && unsigned(q.z)<unsigned(di.depth);
        const unsigned parent=inside ? linear(di,q) : 0;
        const bool eligible=inside && order[parent]<rank;
        const unsigned mask=__ballot_sync(~0u,eligible);
        const unsigned pos=n+__popc(mask & ((1u<<lane)-1));
        if(eligible && pos<limit) {
            parents[width*cell+pos]=parent;
            box.restrictTo(ti,h);
        }
        n+=__popc(mask);
    }
    n=min(n,limit);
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
                const auto p=coordinates(di,parents[width*cell+i]);
                next.restrictTo(ti,difference(p,origin));
                if(next.empty()) { n=i; break; }
                box=next;
            }
        }
        n=__shfl_sync(~0u,n,0);
    }
    if(lane<n) atomicAdd(ends+parents[width*cell+lane],1u);
    if(lane==0) {
        pending[cell]=n;
        events[cell]={box,n};
        if(!n) queue[atomicAdd(size,1u)]=cell;
    }
}

// Fill the reverse adjacency lists backwards. After this launch each end
// pointer has become the start of its list. The last entry remains a sentinel.
__global__ void reverseEdges(unsigned cells, const unsigned* parents, const unsigned* pending,
                             unsigned* ends, unsigned* children) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x, cell=i/width;
    if(cell<cells && i%width<pending[cell])
        children[atomicSub(ends+parents[i],1u)-1]=cell;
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
        Generator rng{std::mt19937(mix(seed^mix(i)))};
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
        else {
            const double delta=double(value)-h.observed[j];
            score+=weight*(delta*delta);
        }
    }
    return score;
}

template<bool Categorical> struct Candidate {
    Score<Categorical> score;
    unsigned tie, index;
    __device__ bool before(Candidate other) const {
        if(index==missing) return false;
        if(other.index==missing) return true;
        return score!=other.score ? score<other.score : tie<other.tie;
    }
};

template<bool Categorical> struct Best {
    using C=Candidate<Categorical>;
    __device__ C operator()(C a,C b) const { return a.before(b) ? a : b; }
};

// Called only if no propagated centre fits. The entire valid training box
// is then searched, with the salt from before any random proposals.
template<bool Categorical>
__device__ void bootstrap(const float* ti, EchoCudaGrid grid, const Neighborhood& h,
                          Event e, unsigned salt, unsigned* result) {
    Candidate<Categorical> top[keep];
    for(auto& c:top) c={0,0,missing};
    const Box b=e.box;
    for(int z=b.lo.z;z<=b.hi.z;++z) for(int y=b.lo.y;y<=b.hi.y;++y) for(int x=b.lo.x;x<=b.hi.x;++x) {
        const unsigned p=linear(grid,{x,y,z});
        Candidate<Categorical> c{distance<Categorical>(ti+p,h,e.count),mix(p^salt),p};
        for(auto& previous:top) if(c.before(previous)) {
            const auto temp=previous;
            previous=c;
            c=temp;
        }
    }
    for(unsigned i=0;i<keep;++i) result[i]=top[i].index;
}

struct Job {
    EchoCudaGrid destination,training;
    const unsigned *parents,*order;
    const Event* events;
    const Draw* draws;
    const float *ti,*seeds;
    float k;
    unsigned *lists,*sources;
    float* di;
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
    auto* out=job.lists+cell*keep;
    if(!e.count) {
        if(t<keep) out[t]=d.random[t];
        if(!t) {
            job.sources[cell]=d.random[0];
            job.di[cell]=job.ti[d.random[0]];
        }
        return;
    }
    if(t<e.count) {
        const unsigned p=job.parents[cell*width+t];
        h.parent[t]=p;
        h.lag[t]=difference(coordinates(job.destination,p),coordinates(job.destination,cell));
        h.offset[t]=linear(job.training,h.lag[t]);
        h.observed[t]=job.di[p];
    }
    __syncthreads();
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
            const unsigned q=job.lists[h.parent[v]*keep+i%keep];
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
        // mix is bijective. Removing every copy of the winning centre gives
        // the same distinct top eight as sorting and uniquing before ranking.
        #pragma unroll 1
        for(unsigned r=0;r<keep;++r) {
            C local{0,0,missing};
            #pragma unroll
            for(auto c:candidates) local=Best<Categorical>()(local,c);
            const C best=Reduction(scratch).Reduce(local,Best<Categorical>());
            if(!t) winners[r]=best.index;
            __syncthreads();
            #pragma unroll
            for(auto& c:candidates) if(c.index==winners[r]) c.index=missing;
        }
    } else if(!t) {
        bootstrap<Categorical>(job.ti,job.training,h,e,d.first,winners);
    }
    __syncthreads();
    if(t<keep) out[t]=winners[t];
    if(!t) {
        unsigned j=min(unsigned(job.seeds[job.order[cell]-1]*job.k),keep-1);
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
                 ti,di,sources,order,offsets,length,neighbors,seed,k,seeds]=request;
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
    Buffer<unsigned> ranks(cells),parents(size_t(cells)*width),queue(cells);
    Buffer<Event> events(cells);
    ranks.upload(order);
    std::vector<unsigned> levels{0};
    {
        Buffer<EchoCudaLag> deviceLags(length ? length : 1);
        if(length) deviceLags.upload(offsets);
        Buffer<unsigned> ends(cells+1),pending(cells),size(1);
        ends.clear();
        size.clear();
        mark("setup");
        const unsigned blocks=(cells+7)/8;
        dependencies<<<blocks,256>>>(destination,training,ranks.p,deviceLags.p,length,
                                     neighbors,parents.p,events.p,pending.p,ends.p,queue.p,size.p);
        check(cudaGetLastError());
        size_t bytes=0;
        check(cub::DeviceScan::InclusiveSum(nullptr,bytes,ends.p,ends.p,cells+1));
        Buffer<unsigned char> temp(bytes);
        check(cub::DeviceScan::InclusiveSum(temp.p,bytes,ends.p,ends.p,cells+1));
        unsigned total=0;
        check(cudaMemcpy(&total,ends.p+cells,sizeof(total),cudaMemcpyDeviceToHost));
        Buffer<unsigned> children(total ? total : 1);
        reverseEdges<<<blocks,256>>>(cells,parents.p,pending.p,ends.p,children.p);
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
    }
    Buffer<Draw> draws(cells);
    {
        std::unique_ptr<Event[]> hostEvents(new Event[cells]);
        std::unique_ptr<Draw[]> hostDraws(new Draw[cells]);
        events.download(hostEvents.get());
        proposals(hostEvents.get(),hostDraws.get(),cells,training,seed,threads);
        draws.upload(hostDraws.get());
    }
    Buffer<float> patterns(cellsIn(training)),randomSeeds(cells),values(cells);
    Buffer<unsigned> lists(size_t(cells)*keep),indices(cells);
    patterns.upload(ti);
    randomSeeds.upload(seeds);
    mark("draws_and_transfers");
    Job job{destination,training,parents.p,ranks.p,events.p,draws.p,patterns.p,
            randomSeeds.p,k,lists.p,indices.p,values.p};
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
    mark("readback");
}

} // namespace

extern "C" int g2s_echo_cuda_v2(const EchoCudaRequest* request,char* error,size_t capacity) {
    try {
        echoCuda(*request);
        return 0;
    } catch(const std::exception& e) {
        std::snprintf(error,capacity,"%s",e.what());
        return 1;
    }
}
