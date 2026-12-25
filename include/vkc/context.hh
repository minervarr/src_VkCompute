// SPDX-License-Identifier: AGPL-3.0-only
// Context: loads the Vulkan loader at run time (dlopen, no link dependency), enumerates devices,
// scores them and creates a Device. DESIGN CONTRACT: see docs/02_arquitectura.tex and docs/03_api.tex.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkc/capabilities.hh"
#include "vkc/device.hh"
#include "vkc/status.hh"

namespace vkc {

struct DeviceRequirements {
    bool need_fp64 = false, need_int64 = false;
    bool need_timeline_semaphore = true;
    bool prefer_discrete = true;
    bool want_strict_float = false;          // float_controls needed for bit-reproducible results
    std::uint64_t min_device_local_bytes = 0;
    std::string cache_dir;                   // pipeline cache directory; "" = default (VKC_CACHE_DIR, XDG cache); "-" = no disk cache
    QueuePriority queue_priority = QueuePriority::Normal;  // see QueuePriority; the achieved level is Device::queue_priority()
    int force_index = -1;                    // >=0 chooses by enumeration index (also env VKC_DEVICE)
};

// A Vulkan device that a HOST (typically a renderer) already created. vk_compute adopts it and shares it: one
// application, one VkInstance, one VkDevice. vk_compute never destroys the instance or the device; the host
// must keep both alive until every object created from the imported Device is gone. Handles are passed as
// opaque pointers so this header does not include vulkan.h (cast: VkInstance, VkPhysicalDevice, VkDevice and
// PFN_vkGetInstanceProcAddr are pointers on every supported platform).
struct ExternalDevice {
    void* get_instance_proc_addr = nullptr;  // PFN_vkGetInstanceProcAddr (the host's loader or its own dispatch)
    void* instance = nullptr;                // VkInstance
    void* physical_device = nullptr;         // VkPhysicalDevice
    void* device = nullptr;                  // VkDevice created from physical_device
    std::uint32_t queue_family = 0;          // a family with compute support
    std::uint32_t queue_index = 0;           // queue of that family reserved for vk_compute (see below)
    // What the host enabled in vkCreateDevice. Vulkan cannot be asked this afterwards, so the host states it;
    // capabilities() of the imported Device report the intersection with what the GPU supports. Timeline
    // semaphores (Vulkan 1.2 core) are mandatory; the device must be Vulkan 1.2 or newer.
    bool timeline_semaphore = true;
    bool fp64 = false, int64 = false, fp16 = false, int16 = false, int8 = false;
    bool storage_16bit = false, storage_8bit = false;
    bool buffer_device_address = false;
    bool memory_budget = false;              // VK_EXT_memory_budget enabled
    std::string cache_dir;                   // as DeviceRequirements::cache_dir
};

// Adopts a host-owned device (see ExternalDevice). The queue is submitted to from vk_compute's own thread(s):
// vkQueueSubmit needs external synchronization, so give vk_compute a queue of its own (a distinct queue_index
// requested with queueCount > 1) or serialize submissions on the host side. Destroying the returned Device
// waits for that queue only (vkQueueWaitIdle) and leaves the VkDevice and VkInstance untouched.
Result<std::unique_ptr<Device>> import_device(const ExternalDevice& ext, std::vector<Advisory>* advisories = nullptr);

class Context {
public:
    // Opens libvulkan.so.1 and creates the instance. Code::Unavailable if the loader or instance fails.
    static Result<std::unique_ptr<Context>> create();
    ~Context();

    std::vector<Capabilities> enumerate() const;
    // Picks the best device for the requirements; advisories explain every compromise.
    Result<std::unique_ptr<Device>> create_device(const DeviceRequirements& req, std::vector<Advisory>* advisories = nullptr);

private:
    Context();
    std::shared_ptr<struct ContextCore> impl_;  // shared: Devices and Buffers keep it alive
};

}  // namespace vkc
