#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include <cstdio>

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* libPath = (argc > 1) ? argv[1] : "build/m4_sram_probe.metallib";
        const char* outPath = (argc > 2) ? argv[2] : "/tmp/m4_sram.binarchive";
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError* err = nil;
        NSURL* libUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:libUrl error:&err];
        if (!lib) {
            fprintf(stderr, "Failed to open %s: %s\n", libPath, err.localizedDescription.UTF8String);
            return 1;
        }
        MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
        id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:bdesc error:&err];
        for (NSString* name in lib.functionNames) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            [archive addComputePipelineFunctionsWithDescriptor:desc error:&err];
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            // Inspect any interesting readonly properties/ivars (register counts, spill size, etc.)
            printf("%-22s maxThr=%4lu execW=%2lu staticTG=%5lu",
                   name.UTF8String,
                   (unsigned long)pso.maxTotalThreadsPerThreadgroup,
                   (unsigned long)pso.threadExecutionWidth,
                   (unsigned long)pso.staticThreadgroupMemoryLength);
            // Try standard KVC / ObjC selectors that AGXMetal exposes for debugging
            for (NSString* selName in @[@"allocatedSize", @"gpuAddress"]) {
                SEL s = NSSelectorFromString(selName);
                if ([pso respondsToSelector:s]) {
                    printf(" %s=%llu", selName.UTF8String,
                           ((unsigned long long(*)(id, SEL))objc_msgSend)(pso, s));
                }
            }
            printf("\n");
        }
        BOOL ok = [archive serializeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:outPath]] error:&err];
        printf("Serialized %s ok=%d err=%s\n", outPath, ok, err ? err.localizedDescription.UTF8String : "none");
    }
    return 0;
}
