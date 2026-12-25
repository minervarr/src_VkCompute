// SPDX-License-Identifier: AGPL-3.0-only
// Device: a logical Vulkan device with its compute queue, memory allocator and staging. Created by
// Context::create_device. Thread-safe (one internal lock; finer-grained queues arrive with Stream, V4).
// Lifetime: Devices and Buffers keep the Context's Vulkan instance alive, so destruction order is free.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "vkc/capabilities.hh"
#include "vkc/kernel.hh"
#include "vkc/graph.hh"
#include "vkc/memory.hh"
#include "vkc/stream.hh"
#include "vkc/status.hh"

namespace vkc {

struct DeviceCore;
struct ExternalDevice;

struct HeapBudget {
    std::uint64_t size = 0;     // heap size
    std::uint64_t budget = 0;   // what this process may use (VK_EXT_memory_budget; equals size if unavailable)
    std::uint64_t usage = 0;    // what this process uses now (driver-reported; 0 if unavailable)
    bool device_local = false, from_driver = false;
};

struct AllocatorStats {
    std::uint64_t bytes_in_use = 0;    // sum of live sub-allocations (aligned sizes)
    std::uint64_t bytes_reserved = 0;  // sum of Vulkan memory blocks held
    std::uint32_t blocks = 0;          // Vulkan allocations held (vkAllocateMemory count)
    std::uint32_t live_allocations = 0;
};

class Device {
public:
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    const Capabilities& capabilities() const;
    // Global queue priority really obtained (may be below the requested one: see the "queue_priority_reduced" advisory).
    QueuePriority queue_priority() const;

    Result<std::unique_ptr<Buffer>> create_buffer(const BufferDesc& desc);
    // Immediate (blocking) copies. Mapped buffers (Upload/Readback/Unified) are copied directly with no
    // GPU round trip; DeviceLocal ones go through a staging buffer in chunks. Needs kTransferDst / kTransferSrc.
    Status upload(Buffer& dst, const void* src, std::size_t bytes, std::size_t dst_offset = 0);
    Status download(const Buffer& src, void* dst, std::size_t bytes, std::size_t src_offset = 0);

    // Storage images (V9). Rows are tightly packed in the host arrays (width * texel_bytes per row).
    Result<std::unique_ptr<Image>> create_image(const ImageDesc& desc);
    Status upload_image(Image& dst, const void* src);
    Status download_image(const Image& src, void* dst);
    // Immediate run of a kernel that uses storage buffers (bindings 0..) and storage images (the following bindings).
    Status run(const Kernel& kernel, Dispatch groups, const std::vector<const Buffer*>& buffers, const std::vector<Image*>& images,
               const void* push = nullptr, std::size_t push_bytes = 0);

    // Picks the best eligible variant of the set (needs met, precision allowed, highest quality_rank) and compiles
    // its pipeline with the on-disk pipeline cache. Advisories explain every compromise.
    Result<std::unique_ptr<Kernel>> create_kernel(const KernelSet& set, const KernelOptions& opt = {}, std::vector<Advisory>* advisories = nullptr);
    // Immediate (blocking) dispatch. `buffers` are bound to bindings 0..n-1; `push` must be exactly
    // variant().push_constant_bytes. Memory barriers around the dispatch make results visible to later
    // copies, dispatches and host reads.
    Status run(const Kernel& kernel, Dispatch groups, const std::vector<const Buffer*>& buffers = {}, const void* push = nullptr,
               std::size_t push_bytes = 0);

    // Validates the graph, infers dependencies, groups independent nodes into levels, records the command
    // buffer with the minimal barriers (one per level boundary) and prepares descriptors.
    Result<std::unique_ptr<CompiledGraph>> compile(const Graph& graph);
    Result<std::unique_ptr<Stream>> create_stream(StreamPriority priority = StreamPriority::Normal);

    // Writes the pipeline cache to disk (also done when the Device is destroyed).
    Status save_pipeline_cache();
    std::size_t pipeline_cache_loaded_bytes() const;  // bytes read from disk when the Device was created

    std::vector<HeapBudget> budget() const;
    AllocatorStats allocator_stats() const;

private:
    friend class Context;
    friend Result<std::unique_ptr<Device>> import_device(const ExternalDevice&, std::vector<Advisory>*);
    Device();
    std::shared_ptr<DeviceCore> core_;
};

}  // namespace vkc
