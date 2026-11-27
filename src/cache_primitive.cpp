#include "metal_context.hpp"
#include "stats.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kArrayWords = 1u << 22; // 16 MiB of uint32_t storage
constexpr uint32_t kLineStrideWords = 16;  // Assume 64-byte cache lines.

struct Options {
    uint32_t samples = 256;
    uint32_t base = 64;
    uint32_t l1_lines = 512;
    uint32_t memory_lines = 33788;
    uint32_t line_stride = 1;
    uint32_t warps = 31;
    std::string output = "result/cache_latency.csv";
};

struct Tier {
    const char* name;
    uint32_t id;
};

void usage(const char* program) {
    std::printf(
        "Usage: %s [-n N] [--base N] [--l1 N] [--mem N] [--stride N]\n"
        "          [--warps N] [-o FILE]\n"
        "\n"
        "  -n N        Samples per tier (default: 256)\n"
        "  --base N    Target word index (default: 64)\n"
        "  --l1 N      Eviction-walk lines for the L2 tier (default: 512)\n"
        "  --mem N     Eviction-walk lines for the memory tier (default: 33788)\n"
        "  --stride N  Eviction-walk stride in lines (default: 1)\n"
        "  --warps N   Counter warps, 1..31 (default: 31)\n"
        "  -o FILE     CSV output (default: result/cache_latency.csv)\n",
        program);
}

bool parseU32(const char* text, uint32_t& value) {
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' ||
        parsed > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    value = static_cast<uint32_t>(parsed);
    return true;
}

bool parseOptions(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "-h" || argument == "--help") {
            usage(argv[0]);
            std::exit(0);
        }
        if (argument == "-o" && i + 1 < argc) {
            options.output = argv[++i];
            continue;
        }
        if ((argument == "-n" || argument == "--base" || argument == "--l1" ||
             argument == "--mem" || argument == "--stride" ||
             argument == "--warps") && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseU32(argv[++i], value)) {
                std::fprintf(stderr, "Invalid number after %s.\n", argument.c_str());
                return false;
            }
            if (argument == "-n") options.samples = value;
            if (argument == "--base") options.base = value;
            if (argument == "--l1") options.l1_lines = value;
            if (argument == "--mem") options.memory_lines = value;
            if (argument == "--stride") options.line_stride = value;
            if (argument == "--warps") options.warps = value;
            continue;
        }
        std::fprintf(stderr, "Unknown or incomplete option: %s\n", argument.c_str());
        return false;
    }

    if (options.samples == 0 || options.l1_lines == 0 ||
        options.memory_lines == 0 || options.line_stride == 0 ||
        options.warps == 0 || options.warps >= agx::kTimerWarpSize ||
        options.output.empty()) {
        std::fprintf(stderr, "All counts must be positive; warps must be in 1..31.\n");
        return false;
    }

    const uint32_t maximum_lines = std::max(options.l1_lines, options.memory_lines);
    if (options.base > kArrayWords - 3u) {
        std::fprintf(stderr, "The target word is outside the benchmark array.\n");
        return false;
    }
    const uint64_t step_words = static_cast<uint64_t>(kLineStrideWords) *
                                options.line_stride;
    const uint64_t available_words = kArrayWords - options.base - 3u;
    if (maximum_lines > available_words / step_words) {
        std::fprintf(stderr,
                     "The eviction walk exceeds the 16 MiB array; reduce --mem or --stride.\n");
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseOptions(argc, argv, options)) {
        usage(argv[0]);
        return 2;
    }

    const std::filesystem::path output_path(options.output);
    std::error_code filesystem_error;
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path(), filesystem_error);
    }
    if (filesystem_error) {
        std::fprintf(stderr, "Could not create output directory: %s\n",
                     filesystem_error.message().c_str());
        return 1;
    }
    std::ofstream csv(output_path);
    if (!csv) {
        std::fprintf(stderr, "Could not open %s for writing.\n", options.output.c_str());
        return 1;
    }
    csv << "tier,sample,latency_ticks\n";

    agx::MetalContext metal;
    if (!metal.initialize("build/cache_primitive.metallib")) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        return 1;
    }
    MTL::ComputePipelineState* pipeline = metal.createPipeline("cache_primitive");
    if (!pipeline) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        return 1;
    }

    MTL::Buffer* array = metal.createBuffer(kArrayWords * sizeof(uint32_t));
    MTL::Buffer* result = metal.createBuffer((options.samples + 1ull) * sizeof(uint32_t));
    MTL::Buffer* params = metal.createBuffer(7 * sizeof(uint32_t));
    if (!array || !result || !params) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        if (array) array->release();
        if (result) result->release();
        if (params) params->release();
        pipeline->release();
        return 1;
    }

    uint32_t* params_words = static_cast<uint32_t*>(params->contents());
    params_words[1] = options.base;
    params_words[2] = options.samples;
    params_words[3] = options.l1_lines;
    params_words[4] = options.memory_lines;
    params_words[5] = options.line_stride;
    params_words[6] = options.warps;
    uint32_t* result_words = static_cast<uint32_t*>(result->contents());

    std::printf("Device: %s\n", metal.device()->name()->utf8String());
    std::printf("Samples per tier: %u; counter warps: %u\n",
                options.samples, options.warps);
    std::printf("tier,min,p50,p95,max,mean_ticks,zero_fraction\n");

    const Tier tiers[] = {{"L1", 0}, {"L2", 1}, {"Memory", 2}};
    bool success = true;
    for (const Tier& tier : tiers) {
        params_words[0] = tier.id;
        if (!metal.dispatchTimerKernel(pipeline, array, result, params)) {
            std::fprintf(stderr, "%s\n", metal.error().c_str());
            success = false;
            break;
        }

        std::vector<uint32_t> samples(result_words, result_words + options.samples);
        const agx::LatencySummary summary = agx::summarizeLatencies(samples);
        for (uint32_t i = 0; i < options.samples; ++i) {
            csv << tier.name << ',' << i << ',' << samples[i] << '\n';
        }
        std::printf("%s,%u,%u,%u,%u,%.3f,%.4f\n",
                    tier.name, summary.minimum, summary.median, summary.p95,
                    summary.maximum, summary.mean, summary.zero_fraction);
    }

    array->release();
    result->release();
    params->release();
    pipeline->release();
    csv.close();
    if (!success) return 1;

    std::printf("Wrote %s\n", options.output.c_str());
    return 0;
}
