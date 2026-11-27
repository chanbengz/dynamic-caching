#pragma once

#include <Metal.hpp>

#include <cstddef>
#include <cstdint>
#include <string>

namespace agx {

constexpr uint32_t kTimerThreadCount = 1024;
constexpr uint32_t kTimerWarpSize = 32;
constexpr size_t kTimerStateBytes = 16;

class MetalContext {
public:
    MetalContext() = default;
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    bool initialize(const std::string& metallib_path);
    MTL::ComputePipelineState* createPipeline(const char* kernel_name);
    MTL::Buffer* createBuffer(size_t bytes, bool zero_initialize = true);

    // Bindings 0, 1, and optional 2 are followed by timer/stop threadgroup
    // memory at indices 0 and 1. Both allocations are mandatory on AGX.
    bool dispatchTimerKernel(MTL::ComputePipelineState* pipeline,
                             MTL::Buffer* buffer0,
                             MTL::Buffer* buffer1,
                             MTL::Buffer* buffer2 = nullptr);

    MTL::Device* device() const { return device_; }
    const std::string& error() const { return error_; }

private:
    bool fail(const std::string& message);

    MTL::Device* device_ = nullptr;
    MTL::CommandQueue* queue_ = nullptr;
    MTL::Library* library_ = nullptr;
    std::string error_;
};

} // namespace agx
