#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <cstdio>
#include <cstdint>
#include <dlfcn.h>

// Private IOReport C API declarations (standard macOS libIOReport.dylib)
extern "C" {
typedef struct __IOReportSubscriptionRef* IOReportSubscriptionRef;
CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c);
void IOReportMergeChannels(CFDictionaryRef a, CFDictionaryRef b, CFTypeRef unused);
IOReportSubscriptionRef IOReportCreateSubscription(void* a, CFMutableDictionaryRef desiredChannels, CFMutableDictionaryRef* subbedChannels, uint64_t channel_id, CFTypeRef b);
CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef iorsub, CFMutableDictionaryRef subbedChannels, CFTypeRef a);
CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef a, CFDictionaryRef b, CFTypeRef c);
typedef int (^ioreport_iter_t)(CFDictionaryRef channel);
void IOReportIterate(CFDictionaryRef samples, ioreport_iter_t block);
CFStringRef IOReportChannelGetGroup(CFDictionaryRef ch);
CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef ch);
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef ch);
int IOReportChannelGetFormat(CFDictionaryRef ch);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef ch, int32_t idx);
int32_t IOReportHistogramGetBucketCount(CFDictionaryRef ch);
int64_t IOReportHistogramGetBucketMinValue(CFDictionaryRef ch, int32_t idx);
int64_t IOReportHistogramGetBucketMaxValue(CFDictionaryRef ch, int32_t idx);
int64_t IOReportHistogramGetBucketHits(CFDictionaryRef ch, int32_t idx);
int64_t IOReportHistogramGetBucketSum(CFDictionaryRef ch, int32_t idx);
int64_t IOReportHistogramGetMinValue(CFDictionaryRef ch);
int64_t IOReportHistogramGetMaxValue(CFDictionaryRef ch);
}

static void dumpDelta(CFDictionaryRef delta, const char* label) {
    printf("=== IOReport Delta [%s] ===\n", label);
    IOReportIterate(delta, ^int(CFDictionaryRef ch) {
        CFStringRef grp = IOReportChannelGetGroup(ch);
        CFStringRef sub = IOReportChannelGetSubGroup(ch);
        CFStringRef name = IOReportChannelGetChannelName(ch);
        NSString* sName = (__bridge NSString*)name;
        NSString* sSub  = (__bridge NSString*)sub;
        if (!sName) return 0;
        if ([sName containsString:@"Spill"] || (sSub && [sSub containsString:@"Spill"])) {
            int fmt = IOReportChannelGetFormat(ch);
            printf("  [%s / %s] fmt=%d", sSub ? sSub.UTF8String : "", sName.UTF8String, fmt);
            if (fmt == 3) { // Histogram
                int32_t nb = IOReportHistogramGetBucketCount(ch);
                int64_t total_hits = 0;
                for (int32_t i = 0; i < nb; ++i) total_hits += IOReportHistogramGetBucketHits(ch, i);
                printf(" buckets=%d total_hits=%lld min=%lld max=%lld\n",
                       nb, (long long)total_hits,
                       (long long)IOReportHistogramGetMinValue(ch),
                       (long long)IOReportHistogramGetMaxValue(ch));
                for (int32_t i = 0; i < nb; ++i) {
                    int64_t hits = IOReportHistogramGetBucketHits(ch, i);
                    if (hits > 0) {
                        printf("    bucket[%2d]: hits=%lld sum=%lld\n",
                               i, (long long)hits, (long long)IOReportHistogramGetBucketSum(ch, i));
                    }
                }
            } else {
                printf(" val=%lld\n", (long long)IOReportSimpleGetIntegerValue(ch, 0));
            }
        }
        (void)grp;
        return 0;
    });
}

int main(int argc, char** argv) {
    @autoreleasepool {
        CFDictionaryRef ch = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), NULL, 0, 0, 0);
        if (!ch) {
            fprintf(stderr, "IOReportCopyChannelsInGroup returned NULL\n");
            return 1;
        }
        CFMutableDictionaryRef mch = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch);
        CFMutableDictionaryRef subbed = NULL;
        IOReportSubscriptionRef sub = IOReportCreateSubscription(NULL, mch, &subbed, 0, NULL);
        if (!sub || !subbed) {
            fprintf(stderr, "IOReportCreateSubscription failed\n");
            return 1;
        }

        CFDictionaryRef s0 = IOReportCreateSamples(sub, subbed, NULL);
        if (argc > 1) {
            // Execute command passed in argv[1]
            int rc = system(argv[1]);
            (void)rc;
        } else {
            sleep(1);
        }
        CFDictionaryRef s1 = IOReportCreateSamples(sub, subbed, NULL);
        CFDictionaryRef delta = IOReportCreateSamplesDelta(s0, s1, NULL);
        dumpDelta(delta, argc > 1 ? argv[1] : "idle");

        CFRelease(delta);
        CFRelease(s1);
        CFRelease(s0);
        CFRelease(mch);
        CFRelease(ch);
    }
    return 0;
}
