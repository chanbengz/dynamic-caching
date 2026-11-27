#include "metal_context.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct Options {
    uint32_t iterations = 4000000;
    uint32_t trials = 5;
    uint32_t warps = 31;
    std::string output = "result/counter.csv";
};

void usage(const char* program) {
    std::printf(
        "Usage: %s [--iters N] [--trials N] [--warps N] [-o FILE]\n"
        "\n"
        "  --iters N   Worker LCG iterations (default: 4000000)\n"
        "  --trials N  Calibration trials (default: 5)\n"
        "  --warps N   Counter warps, 1..31 (default: 31)\n"
        "  -o FILE     CSV output (default: result/counter.csv)\n",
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
        if ((argument == "--iters" || argument == "--trials" ||
             argument == "--warps") && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseU32(argv[++i], value)) {
                std::fprintf(stderr, "Invalid number after %s.\n", argument.c_str());
                return false;
            }
            if (argument == "--iters") options.iterations = value;
            if (argument == "--trials") options.trials = value;
            if (argument == "--warps") options.warps = value;
            continue;
        }
        std::fprintf(stderr, "Unknown or incomplete option: %s\n", argument.c_str());
        return false;
    }

    if (options.iterations == 0 || options.trials == 0 ||
        options.warps == 0 || options.warps >= agx::kTimerWarpSize ||
        options.output.empty()) {
        std::fprintf(stderr,
                     "Require iters>0, trials>0, warps in 1..31, and an output path.\n");
        return false;
    }
    return true;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 != 0) return values[middle];
    return (values[middle - 1] + values[middle]) / 2.0;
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
    csv << "trial,ticks,wall_ns,ns_per_tick\n";

    agx::MetalContext metal;
    if (!metal.initialize("build/counter.metallib")) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        return 1;
    }
    MTL::ComputePipelineState* pipeline = metal.createPipeline("counter");
    if (!pipeline) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        return 1;
    }
    MTL::Buffer* result = metal.createBuffer(3 * sizeof(uint32_t));
    MTL::Buffer* params = metal.createBuffer(2 * sizeof(uint32_t));
    if (!result || !params) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        if (result) result->release();
        if (params) params->release();
        pipeline->release();
        return 1;
    }

    uint32_t* params_words = static_cast<uint32_t*>(params->contents());
    params_words[0] = options.warps;
    params_words[1] = options.iterations;
    uint32_t* result_words = static_cast<uint32_t*>(result->contents());
    std::vector<double> tick_periods;
    tick_periods.reserve(options.trials);

    std::printf("Device: %s\n", metal.device()->name()->utf8String());
    std::printf("Counter: one lane in each of %u warps; worker iterations: %u\n",
                options.warps, options.iterations);

    bool success = true;
    for (uint32_t trial = 0; trial < options.trials; ++trial) {
        const auto wall_start = std::chrono::steady_clock::now();
        success = metal.dispatchTimerKernel(pipeline, result, params);
        const auto wall_end = std::chrono::steady_clock::now();
        if (!success) {
            std::fprintf(stderr, "%s\n", metal.error().c_str());
            break;
        }

        const uint64_t wall_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                wall_end - wall_start).count());
        // endRead may add one when sink's high bit is set; remove that increment.
        const uint32_t ticks = result_words[1] - result_words[0] -
                               (result_words[2] >> 31);
        const double ns_per_tick = ticks == 0
            ? 0.0
            : static_cast<double>(wall_ns) / ticks;
        tick_periods.push_back(ns_per_tick);
        csv << trial << ',' << ticks << ',' << wall_ns << ',' << ns_per_tick << '\n';
        std::printf("trial %u: %u ticks, %llu ns wall, %.3f ns/tick\n",
                    trial, ticks, static_cast<unsigned long long>(wall_ns), ns_per_tick);
    }

    result->release();
    params->release();
    pipeline->release();
    csv.close();
    if (!success) return 1;

    const double typical_period = median(tick_periods);
    std::printf("Median: %.3f ns/tick (%.6f ticks/ns)\n",
                typical_period, typical_period > 0.0 ? 1.0 / typical_period : 0.0);
    std::printf("Wrote %s\n", options.output.c_str());
    return 0;
}
