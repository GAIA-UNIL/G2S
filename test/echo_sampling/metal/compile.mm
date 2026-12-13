// G2S Echo Sampling. GNU GPL v3 or later.
// Compile the shader and validate the pipeline limits without running a kernel.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "EchoMetalABI.h"
#include <cstdio>

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal device available for shader compilation\n");
            return 1;
        }
        NSError* error = nil;
        NSMutableString* source = [NSMutableString string];
        for (NSString* file in @[@"EchoMetalABI.h", @"top8.metal"]) {
            NSString* part = [NSString stringWithContentsOfFile:file
                                                      encoding:NSUTF8StringEncoding error:&error];
            if (!part) {
                std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
                return 1;
            }
            [source appendString:part];
        }
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library) {
            std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLFunction> function = [library newFunctionWithName:@"esCategoricalTop8"];
        if (!function) {
            std::fprintf(stderr, "Missing esCategoricalTop8 entry point\n");
            return 1;
        }
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) {
            std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        if (pipeline.maxTotalThreadsPerThreadgroup < esThreads ||
            pipeline.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) {
            std::fprintf(stderr, "Threadgroup requirements exceed device limits\n");
            return 1;
        }
        std::printf("PASS: esCategoricalTop8 compiled for %s. No commands dispatched.\n",
                    device.name.UTF8String);
        return 0;
    }
}
