#include "common.hpp"
#include "metal_context.hpp"

#include <cstring>
#include <sstream>

namespace agx {
namespace {

std::string describeError(NS::Error* error) {
    if (!error) {
        return "unknown Metal error";
    }
    NS::String* description = error->localizedDescription();
    return description ? description->utf8String() : "unknown Metal error";
}

} // namespace

MetalContext::~MetalContext() {
    if (library_) library_->release();
    if (queue_) queue_->release();
    if (device_) device_->release();
}

bool MetalContext::fail(const std::string& message) {
    error_ = message;
    return false;
}

bool MetalContext::initialize(const std::string& metallib_path) {
    device_ = MTL::CreateSystemDefaultDevice();
    if (!device_) {
        return fail("No default Metal device. Run on a Mac with Metal support.");
    }

    queue_ = device_->newCommandQueue();
    if (!queue_) {
        return fail("Could not create a Metal command queue.");
    }

    NS::String* path = NS::String::string(
        metallib_path.c_str(), NS::ASCIIStringEncoding);
    NS::Error* library_error = nullptr;
    library_ = device_->newLibrary(path, &library_error);
    path->release();
    if (!library_) {
        return fail("Could not load " + metallib_path + ": " +
                    describeError(library_error));
    }
    return true;
}

MTL::ComputePipelineState* MetalContext::createPipeline(const char* kernel_name) {
    NS::String* name = NS::String::string(kernel_name, NS::ASCIIStringEncoding);
    MTL::Function* function = library_->newFunction(name);
    name->release();
    if (!function) {
        fail(std::string("Metal kernel not found: ") + kernel_name);
        return nullptr;
    }

    NS::Error* pipeline_error = nullptr;
    MTL::ComputePipelineState* pipeline =
        device_->newComputePipelineState(function, &pipeline_error);
    function->release();
    if (!pipeline) {
        fail(std::string("Could not create pipeline for ") + kernel_name +
             ": " + describeError(pipeline_error));
        return nullptr;
    }
    if (pipeline->maxTotalThreadsPerThreadgroup() < kTimerThreadCount) {
        std::ostringstream message;
        message << kernel_name << " supports only "
                << pipeline->maxTotalThreadsPerThreadgroup()
                << " threads per threadgroup; this timer requires "
                << kTimerThreadCount << ".";
        pipeline->release();
        fail(message.str());
        return nullptr;
    }
    return pipeline;
}

MTL::Buffer* MetalContext::createBuffer(size_t bytes, bool zero_initialize) {
    MTL::Buffer* buffer = device_->newBuffer(bytes, MTL::ResourceStorageModeShared);
    if (!buffer) {
        fail("Could not allocate a Metal buffer.");
        return nullptr;
    }
    if (zero_initialize) {
        std::memset(buffer->contents(), 0, bytes);
    }
    return buffer;
}

bool MetalContext::dispatchTimerKernel(MTL::ComputePipelineState* pipeline,
                                       MTL::Buffer* buffer0,
                                       MTL::Buffer* buffer1,
                                       MTL::Buffer* buffer2) {
    MTL::CommandBuffer* command_buffer = queue_->commandBuffer();
    if (!command_buffer) {
        return fail("Could not create a Metal command buffer.");
    }
    MTL::ComputeCommandEncoder* encoder = command_buffer->computeCommandEncoder();
    if (!encoder) {
        command_buffer->release();
        return fail("Could not create a Metal compute encoder.");
    }

    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(buffer0, 0, 0);
    encoder->setBuffer(buffer1, 0, 1);
    if (buffer2) encoder->setBuffer(buffer2, 0, 2);
    encoder->setThreadgroupMemoryLength(kTimerStateBytes, 0);
    encoder->setThreadgroupMemoryLength(kTimerStateBytes, 1);
    encoder->dispatchThreads(MTL::Size(kTimerThreadCount, 1, 1),
                             MTL::Size(kTimerThreadCount, 1, 1));
    encoder->endEncoding();
    encoder->release();

    command_buffer->commit();
    command_buffer->waitUntilCompleted();
    const MTL::CommandBufferStatus status = command_buffer->status();
    NS::Error* command_error = command_buffer->error();
    const std::string error_description = describeError(command_error);
    command_buffer->release();

    if (status == MTL::CommandBufferStatusError) {
        return fail("Metal command failed: " + error_description);
    }
    if (status != MTL::CommandBufferStatusCompleted) {
        return fail("Metal command did not complete successfully.");
    }
    return true;
}

} // namespace agx
