// SPDX-License-Identifier: AGPL-3.0-only
// What a device can do, and honest advisories about what it cannot. The application decides how to
// show them (vk_compute returns codes + data + English text; apps localize and present).
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vkc {

enum class DeviceKind { Discrete, Integrated, Virtual, Cpu, Other };

// One bit per property of VK_KHR_shader_float_controls (core 1.2), for 32- and 64-bit floats.
struct FloatControls {
    bool denorm_preserve32 = false, denorm_preserve64 = false;
    bool denorm_flush32 = false, denorm_flush64 = false;
    bool rounding_rte32 = false, rounding_rte64 = false;
    bool rounding_rtz32 = false, rounding_rtz64 = false;
    bool signed_zero_inf_nan32 = false, signed_zero_inf_nan64 = false;
    bool denorm_independence_all = false, rounding_independence_all = false;
};

struct MemoryHeapInfo { std::uint64_t size = 0; bool device_local = false; };
struct MemoryTypeInfo { std::uint32_t heap = 0; bool device_local = false, host_visible = false, host_coherent = false, host_cached = false, lazily_allocated = false; };
struct QueueFamilyInfo { bool graphics = false, compute = false, transfer = false, sparse = false; std::uint32_t count = 0, timestamp_valid_bits = 0; };

struct Capabilities {
    std::uint32_t index = 0;          // enumeration order (what VKC_DEVICE / force_index refer to)
    std::string driver_name, driver_info;
    std::uint32_t driver_version = 0;
    FloatControls float_controls;
    bool subgroup_in_compute = false, storage_16bit = false, storage_8bit = false;
    std::vector<MemoryHeapInfo> heaps;
    std::vector<MemoryTypeInfo> memory_types;
    std::vector<QueueFamilyInfo> queue_families;
    std::vector<std::string> extensions;
    std::uint64_t non_coherent_atom_size = 1;
    std::uint32_t max_memory_allocation_count = 0;
    std::string name;
    std::uint32_t vendor_id = 0, device_id = 0, api_version = 0;
    std::uint8_t pipeline_cache_uuid[16] = {};
    DeviceKind kind = DeviceKind::Other;

    // arithmetic
    bool fp64 = false, int64 = false, fp16 = false, int16 = false, int8 = false;
    // VK_KHR_shader_float_controls (core 1.2): needed for strict reproducibility
    bool denorm_preserve_fp64 = false, rounding_rte_fp64 = false, signed_zero_inf_nan_preserve_fp64 = false;
    // execution model
    std::uint32_t subgroup_size = 0;
    bool subgroup_arithmetic = false, subgroup_shuffle = false, subgroup_ballot = false;
    std::uint32_t max_workgroup_invocations = 0, max_workgroup_size[3] = {}, max_shared_memory_bytes = 0;
    std::uint32_t max_push_constants_bytes = 0;
    std::uint64_t max_storage_buffer_range = 0;
    // synchronization and addressing
    bool timeline_semaphore = false, buffer_device_address = false, memory_budget = false, global_priority = false;
    // memory
    std::uint64_t device_local_bytes = 0;     // largest DEVICE_LOCAL heap
    bool unified_memory = false;              // host-visible AND device-local (integrated GPUs): no staging copies
    // queues
    std::uint32_t compute_queues = 0;
    bool dedicated_compute_queue = false, dedicated_transfer_queue = false;
    double timestamp_period_ns = 0.0;
};

// Global queue priority (VK_KHR_global_priority). Realtime/High may need privileges (CAP_SYS_NICE on Mesa); the
// library asks for the level, falls back one step at a time and reports the level it actually got.
enum class QueuePriority { Normal, High, Realtime };

enum class Severity { Info, Warning, Limit };  // Limit: the requested quality cannot be reached on this device

struct Advisory {
    std::string code;      // stable machine-readable id, e.g. "no_fp64", "slow_fp64", "no_float_controls"
    Severity severity = Severity::Info;
    std::string text;      // English, developer-facing
    std::vector<std::pair<std::string, double>> data;  // numbers the app may show (measured or reported)
};

}  // namespace vkc
