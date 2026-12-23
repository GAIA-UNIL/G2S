// G2S Echo Sampling WebAssembly client feasibility check. GPL v3 or later.
#include "es_probe.hpp"
#include <emscripten/bind.h>
using emscripten::val;

static Image input(const val &a) {
    auto shape=a["shape"];
    if(shape["length"].as<unsigned>()!=2 || a["variableTypes"]["length"].as<unsigned>()!=1) throw std::invalid_argument("Expected a single 2D variable");
    unsigned dims[2]={shape[0].as<unsigned>(),shape[1].as<unsigned>()};
    const uint64_t count=uint64_t(dims[0])*dims[1];
    if(!count || count>1024*1024 || count!=a["data"]["length"].as<unsigned>()) throw std::invalid_argument("Invalid or oversized test grid");
    Image im(2,dims,1);
    im._types[0]=a["variableTypes"][0].as<unsigned>()?Image::Categorical:Image::Continuous;
    val(emscripten::typed_memory_view(im.dataSize(),im._data)).call<void>("set",a["data"]);
    return im;
}
static val output(const char *name, Image &im,bool idx){
    auto r=val::object(),shape=val::array(),types=val::array();
    if(im.isEmpty()) throw std::runtime_error("Missing grid");
    shape.set(0,im._dims[0]);shape.set(1,im._dims[1]);types.set(0,unsigned(im._types[0]));
    r.set("name",std::string(name));r.set("encoding",std::string(idx?"uint32":"float32"));
    r.set("shape",shape);r.set("variableTypes",types);
    if(idx) r.set("data",val::global("Uint32Array").new_(val(emscripten::typed_memory_view(im.dataSize(),reinterpret_cast<uint32_t*>(im._data)))));
    else r.set("data",val::global("Float32Array").new_(val(emscripten::typed_memory_view(im.dataSize(),im._data))));
    return r;
}
static val runEs(val req,val progress){
    auto ret=val::object();
    FILE* report=nullptr;
    try{
        mkdir("./scratch",0700);mkdir("./scratch/data",0700);
        auto arr=req["arrays"],options=req["options"];
        if(arr["length"].as<unsigned>()!=2) throw std::invalid_argument("Expected one TI and one DI");
        Args args;
        for(int i=0;i<2;++i){
            auto a=arr[i];auto name=a["name"].as<std::string>();
            if(name!="trainingImage"&&name!="destination") throw std::invalid_argument("Unsupported ES array");
            auto im=input(a);
            im.write(name,false);
            args.emplace(name=="trainingImage"?"-ti":"-di",name);
        }
        args.emplace("-j",std::to_string(options["threads"].as<unsigned>()));
        for(std::string key:{"-s","-k","-n","-M","-R","-rmax"}) {
            auto v=options["es"][key];
            if(!v.isUndefined()) args.emplace(key,v.as<std::string>());
        }
        g2s::qs::Observer o;
        o.progress=[progress](double p,const std::string& msg){progress(p,msg);};
        g2s::qs::setActiveObserver(&o);
        const auto start=std::chrono::steady_clock::now();
        report=fopen("./scratch/report","w");
        if(!report) throw std::runtime_error("Missing report");
        run(args,report,1);
        g2s::qs::setActiveObserver(nullptr);
        auto sim=Image::createFromFile("im_1_1"),idx=Image::createFromFile("im_2_1");
        auto results=val::array();
        results.set(0,output("simulation",sim,false));results.set(1,output("index",idx,true));
        ret.set("arrays",results);
        ret.set("durationMs",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        auto metadata=val::object();metadata.set("algorithm",std::string("es"));metadata.set("status",std::string("success"));ret.set("metadata",metadata);
    }catch(const std::exception& e){ret.set("error",std::string(e.what()));}
    g2s::qs::setActiveObserver(nullptr);
    if(report) fclose(report);
    for(const char* x:{"im_1_1","im_2_1","trainingImage","destination"})std::remove((std::string("./scratch/data/")+x+".bgrid").c_str());
    return ret;
}
EMSCRIPTEN_BINDINGS(g2s_es_test){emscripten::function("runEs",&runEs);}
