// SPDX-License-Identifier: AGPL-3.0-only
// Internal (not installed): the state behind Device, Buffer and Kernel, shared by device.cc and graph.cc.
#pragma once
#include <filesystem>
#include <mutex>
#include <string>

#include "internal.hh"
#include "range_allocator.hh"
#include "vkc/device.hh"

namespace vkc {

inline constexpr std::uint64_t kBlockBytes = 64ull << 20;       // regular memory block
inline constexpr std::uint64_t kDedicatedAbove = 32ull << 20;   // larger buffers get their own allocation
inline constexpr std::uint64_t kStagingChunk = 16ull << 20;

inline std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }
inline std::uint64_t align_down(std::uint64_t v, std::uint64_t a) { return v / a * a; }

extern thread_local std::uint64_t tl_vk_entries;  // see vulkan_entries_on_this_thread()
#define VKC_ENTRY() (++::vkc::tl_vk_entries)

struct DevFns {
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkGetDeviceQueue get_queue = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements buffer_reqs = nullptr;
    PFN_vkAllocateMemory alloc_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindBufferMemory bind_buffer = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkFlushMappedMemoryRanges flush_ranges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges invalidate_ranges = nullptr;
    PFN_vkCreateCommandPool create_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_pool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmd = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd = nullptr;
    PFN_vkEndCommandBuffer end_cmd = nullptr;
    PFN_vkResetCommandBuffer reset_cmd = nullptr;
    PFN_vkCmdCopyBuffer cmd_copy = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkWaitForFences wait_fences = nullptr;
    PFN_vkResetFences reset_fences = nullptr;
    PFN_vkGetBufferDeviceAddress buffer_address = nullptr;
    PFN_vkDeviceWaitIdle wait_idle = nullptr;
    PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
    PFN_vkCreateShaderModule create_shader = nullptr;
    PFN_vkDestroyShaderModule destroy_shader = nullptr;
    PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
    PFN_vkCreatePipelineLayout create_pl = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pl = nullptr;
    PFN_vkCreateComputePipelines create_pipelines = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCreatePipelineCache create_cache = nullptr;
    PFN_vkGetPipelineCacheData get_cache_data = nullptr;
    PFN_vkDestroyPipelineCache destroy_cache = nullptr;
    PFN_vkCreateDescriptorPool create_dpool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_dpool = nullptr;
    PFN_vkResetDescriptorPool reset_dpool = nullptr;
    PFN_vkAllocateDescriptorSets alloc_sets = nullptr;
    PFN_vkUpdateDescriptorSets update_sets = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_sets = nullptr;
    PFN_vkCmdPushConstants cmd_push = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
    PFN_vkCreateSemaphore create_sem = nullptr;
    PFN_vkDestroySemaphore destroy_sem = nullptr;
    PFN_vkGetSemaphoreCounterValue sem_value = nullptr;
    PFN_vkWaitSemaphores wait_sems = nullptr;
    PFN_vkFreeCommandBuffers free_cmd = nullptr;
    PFN_vkCmdFillBuffer cmd_fill = nullptr;
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements image_reqs = nullptr;
    PFN_vkBindImageMemory bind_image = nullptr;
    PFN_vkCreateImageView create_view = nullptr;
    PFN_vkDestroyImageView destroy_view = nullptr;
    PFN_vkCmdCopyBufferToImage cmd_buf_to_image = nullptr;
    PFN_vkCmdCopyImageToBuffer cmd_image_to_buf = nullptr;
};

struct MemBlock {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    std::uint64_t size = 0;
    unsigned char* map = nullptr;
    bool dedicated = false;
    RangeAllocator ra;
    MemBlock(std::uint64_t s) : size(s), ra(s) {}
};

struct Alloc {
    MemBlock* block = nullptr;
    std::uint64_t offset = 0, size = 0;
    std::uint32_t type = 0;
};

struct DeviceCore {
    std::shared_ptr<ContextCore> ctx;
    Capabilities caps;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    DevFns d;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t family = 0, queue_index = 0;
    bool bda = false;
    bool owns_device = true;   // false for an imported (host-owned) VkDevice: never destroyed here
    QueuePriority queue_priority = QueuePriority::Normal;
    mutable std::mutex mu;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    std::vector<std::vector<std::unique_ptr<MemBlock>>> blocks;  // per memory type
    std::uint64_t in_use = 0, reserved = 0;
    std::uint32_t vk_allocs = 0, live = 0;

    struct Staging { VkBuffer buf = VK_NULL_HANDLE; Alloc a; std::uint64_t size = 0; };
    Staging up, down;

    VkPipelineCache pcache = VK_NULL_HANDLE;
    std::filesystem::path cache_file;     // empty = no disk cache
    std::size_t cache_loaded = 0;
    VkDescriptorPool dpool = VK_NULL_HANDLE;  // reset before every immediate run()
    std::vector<VkSemaphore> sems;            // timeline semaphore per stream; index = Ticket::stream_id - 1

    ~DeviceCore();

    int find_type(std::uint32_t bits, MemoryKind kind) const;
    Result<Alloc> allocate(const VkMemoryRequirements& req, std::uint32_t type);
    void release(const Alloc& a);
    Status make_buffer(std::uint64_t size, VkBufferUsageFlags usage, MemoryKind kind, VkBuffer* buf, Alloc* a);
    void destroy_buffer(VkBuffer buf, const Alloc& a);
    Status ensure_staging(Staging& s, MemoryKind kind, std::uint64_t want);
    void flush(const Alloc& a, std::uint64_t off, std::uint64_t n);
    void invalidate(const Alloc& a, std::uint64_t off, std::uint64_t n);
    Status copy_now(VkBuffer src, std::uint64_t so, VkBuffer dst, std::uint64_t dof, std::uint64_t n);
    Status begin_cmd();
    Status submit_and_wait();
    Status save_cache();
};

struct Buffer::Impl {
    std::shared_ptr<DeviceCore> core;
    VkBuffer buf = VK_NULL_HANDLE;
    Alloc a;
    std::uint64_t req_size = 0;
    MemoryKind kind = MemoryKind::DeviceLocal;
    std::uint32_t usage = 0;
    unsigned char* mapped = nullptr;
    std::uint64_t address = 0;
    std::string name;
};

struct Image::Impl {
    std::shared_ptr<DeviceCore> core;
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    Alloc a;
    ImageDesc desc;
    std::uint32_t texel = 4;
    ~Impl();
};

struct Kernel::Impl {
    std::shared_ptr<DeviceCore> core;
    KernelVariant variant;
    std::string name;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

}  // namespace vkc
