// SPDX-License-Identifier: AGPL-3.0-only
// Internal (not installed): shared state of Context and Device. Vulkan headers required.
#pragma once
#include <dlfcn.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "vkc/context.hh"

namespace vkc {

template <class T>
T sty(VkStructureType t) { T x{}; x.sType = t; return x; }

inline DeviceKind kind_of(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return DeviceKind::Discrete;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return DeviceKind::Integrated;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return DeviceKind::Virtual;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return DeviceKind::Cpu;
        default: return DeviceKind::Other;
    }
}

struct Fns {
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkEnumerateInstanceVersion instance_version = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_devices = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 props2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 feats2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties mem_props = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties queue_props = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties dev_exts = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 mem_props2 = nullptr;
};

struct ContextCore {
    void* lib = nullptr;
    std::vector<Capabilities> caps;
    std::vector<VkPhysicalDevice> pds;
    Fns f;
    VkInstance instance = VK_NULL_HANDLE;
    bool owns_instance = true;   // false when the VkInstance belongs to a host (import_device)
    // Loads every instance-level entry point from f.gipa and `instance`.
    Status load_instance_fns();
    ~ContextCore() {
        if (instance && owns_instance && f.destroy_instance) f.destroy_instance(instance, nullptr);
        if (lib) dlclose(lib);
    }


    // Reads every property of one physical device into caps.
    void fill(VkPhysicalDevice pd, std::uint32_t index) {
        Capabilities c;
        c.index = index;
        VkPhysicalDeviceProperties base{};
        // Properties2 chain: the 1.1/1.2 structs are only valid on devices that report that version.
        VkPhysicalDeviceProperties2 p2 = sty<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        VkPhysicalDeviceVulkan11Properties p11 = sty<VkPhysicalDeviceVulkan11Properties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES);
        VkPhysicalDeviceVulkan12Properties p12 = sty<VkPhysicalDeviceVulkan12Properties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES);
        VkPhysicalDeviceProperties plain{};
        // First pass without a chain just to learn the API version.
        p2.pNext = nullptr;
        f.props2(pd, &p2);
        plain = p2.properties;
        const bool v12 = plain.apiVersion >= VK_API_VERSION_1_2;
        if (v12) { p2.pNext = &p11; p11.pNext = &p12; f.props2(pd, &p2); }
        base = p2.properties;
        c.name = base.deviceName;
        c.vendor_id = base.vendorID; c.device_id = base.deviceID;
        c.api_version = base.apiVersion; c.driver_version = base.driverVersion;
        std::memcpy(c.pipeline_cache_uuid, base.pipelineCacheUUID, 16);
        c.kind = kind_of(base.deviceType);
        c.max_workgroup_invocations = base.limits.maxComputeWorkGroupInvocations;
        for (int i = 0; i < 3; ++i) c.max_workgroup_size[i] = base.limits.maxComputeWorkGroupSize[i];
        c.max_shared_memory_bytes = base.limits.maxComputeSharedMemorySize;
        c.max_push_constants_bytes = base.limits.maxPushConstantsSize;
        c.max_storage_buffer_range = base.limits.maxStorageBufferRange;
        c.timestamp_period_ns = base.limits.timestampPeriod;
        c.non_coherent_atom_size = base.limits.nonCoherentAtomSize;
        c.max_memory_allocation_count = base.limits.maxMemoryAllocationCount;
        if (v12) {
            c.driver_name = p12.driverName; c.driver_info = p12.driverInfo;
            c.subgroup_size = p11.subgroupSize;
            c.subgroup_in_compute = (p11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
            const auto ops = p11.subgroupSupportedOperations;
            c.subgroup_arithmetic = (ops & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
            c.subgroup_shuffle = (ops & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
            c.subgroup_ballot = (ops & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;
            FloatControls& fc = c.float_controls;
            fc.denorm_preserve32 = p12.shaderDenormPreserveFloat32; fc.denorm_preserve64 = p12.shaderDenormPreserveFloat64;
            fc.denorm_flush32 = p12.shaderDenormFlushToZeroFloat32; fc.denorm_flush64 = p12.shaderDenormFlushToZeroFloat64;
            fc.rounding_rte32 = p12.shaderRoundingModeRTEFloat32; fc.rounding_rte64 = p12.shaderRoundingModeRTEFloat64;
            fc.rounding_rtz32 = p12.shaderRoundingModeRTZFloat32; fc.rounding_rtz64 = p12.shaderRoundingModeRTZFloat64;
            fc.signed_zero_inf_nan32 = p12.shaderSignedZeroInfNanPreserveFloat32;
            fc.signed_zero_inf_nan64 = p12.shaderSignedZeroInfNanPreserveFloat64;
            fc.denorm_independence_all = p12.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
            fc.rounding_independence_all = p12.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
            c.denorm_preserve_fp64 = fc.denorm_preserve64;
            c.rounding_rte_fp64 = fc.rounding_rte64;
            c.signed_zero_inf_nan_preserve_fp64 = fc.signed_zero_inf_nan64;
        }
        // Features.
        VkPhysicalDeviceFeatures2 f2 = sty<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
        VkPhysicalDeviceVulkan11Features f11 = sty<VkPhysicalDeviceVulkan11Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
        VkPhysicalDeviceVulkan12Features f12 = sty<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
        if (v12) { f2.pNext = &f11; f11.pNext = &f12; }
        f.feats2(pd, &f2);
        c.fp64 = f2.features.shaderFloat64; c.int64 = f2.features.shaderInt64; c.int16 = f2.features.shaderInt16;
        if (v12) {
            c.fp16 = f12.shaderFloat16; c.int8 = f12.shaderInt8;
            c.timeline_semaphore = f12.timelineSemaphore; c.buffer_device_address = f12.bufferDeviceAddress;
            c.storage_16bit = f11.storageBuffer16BitAccess; c.storage_8bit = f12.storageBuffer8BitAccess;
        }
        // Extensions.
        std::uint32_t n = 0;
        f.dev_exts(pd, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        f.dev_exts(pd, nullptr, &n, exts.data());
        for (const auto& e : exts) c.extensions.emplace_back(e.extensionName);
        std::sort(c.extensions.begin(), c.extensions.end());
        auto has = [&](const char* x) { return std::binary_search(c.extensions.begin(), c.extensions.end(), std::string(x)); };
        c.memory_budget = has("VK_EXT_memory_budget");
        c.global_priority = has("VK_KHR_global_priority") || has("VK_EXT_global_priority");
        if (!v12) { c.timeline_semaphore = has("VK_KHR_timeline_semaphore"); c.buffer_device_address = has("VK_KHR_buffer_device_address"); }
        // Memory.
        VkPhysicalDeviceMemoryProperties mp{};
        f.mem_props(pd, &mp);
        for (std::uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
            const bool dl = (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
            c.heaps.push_back({mp.memoryHeaps[i].size, dl});
            if (dl) c.device_local_bytes = std::max<std::uint64_t>(c.device_local_bytes, mp.memoryHeaps[i].size);
        }
        for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            const auto fl = mp.memoryTypes[i].propertyFlags;
            MemoryTypeInfo t;
            t.heap = mp.memoryTypes[i].heapIndex;
            t.device_local = fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            t.host_visible = fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            t.host_coherent = fl & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            t.host_cached = fl & VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            t.lazily_allocated = fl & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
            c.memory_types.push_back(t);
            if (t.device_local && t.host_visible && c.kind == DeviceKind::Integrated) c.unified_memory = true;
        }
        // Queues.
        std::uint32_t qn = 0;
        f.queue_props(pd, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        f.queue_props(pd, &qn, qs.data());
        for (const auto& q : qs) {
            QueueFamilyInfo qi;
            qi.graphics = q.queueFlags & VK_QUEUE_GRAPHICS_BIT; qi.compute = q.queueFlags & VK_QUEUE_COMPUTE_BIT;
            qi.transfer = q.queueFlags & VK_QUEUE_TRANSFER_BIT; qi.sparse = q.queueFlags & VK_QUEUE_SPARSE_BINDING_BIT;
            qi.count = q.queueCount; qi.timestamp_valid_bits = q.timestampValidBits;
            c.queue_families.push_back(qi);
            if (qi.compute) c.compute_queues += q.queueCount;
            if (qi.compute && !qi.graphics) c.dedicated_compute_queue = true;
            if (qi.transfer && !qi.compute && !qi.graphics) c.dedicated_transfer_queue = true;
        }
        caps.push_back(std::move(c));
    }

};

}  // namespace vkc
