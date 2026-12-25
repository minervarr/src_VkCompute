// SPDX-License-Identifier: AGPL-3.0-only
// Low-latency path (V9). A worker thread replays a compiled graph period after period and copies each result
// into a preallocated single-producer/single-consumer ring in host memory. The consumer (an audio callback) only
// touches that ring: `pop` is lock-free, allocation-free and makes NO Vulkan call (guaranteed by construction: the
// ring does not know the Device; checked by tests through vulkan_entries_on_this_thread()).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "vkc/device.hh"

namespace vkc {

// Number of vkc entry points that talk to Vulkan (submit, wait, upload, download, run, create_buffer, compile...)
// called so far by the calling thread. A realtime consumer must see this number unchanged.
std::uint64_t vulkan_entries_on_this_thread() noexcept;

struct RealtimeConfig {
    CompiledGraph* graph = nullptr;        // renders ONE period into `output`
    const Buffer* output = nullptr;        // must be host-visible (Readback or Unified); period_bytes are read from offset 0
    std::size_t period_bytes = 0;
    std::size_t ring_periods = 4;          // ring depth (>= 2); more = more latency, fewer underruns
    // Called on the worker thread before each period is submitted (set push constants of the graph, etc.).
    std::function<void(std::uint64_t period)> prepare;
};

struct RealtimeStats {
    std::uint64_t produced = 0;    // periods rendered
    std::uint64_t consumed = 0;    // periods popped
    std::uint64_t underruns = 0;   // pop() found the ring empty
    double p50_us = 0, p99_us = 0, max_us = 0, mean_us = 0;  // submit -> result in ring, per period
};

// Ring depth (RealtimeConfig::ring_periods) that survives a GPU stall of `worst_stall_us`, with a safety factor.
// MEASURED (docs/10_investigacion.tex): a GPU shared with the desktop compositor stalls compute for up to ~10 ms
// (time slicing), so a ring shorter than that underruns however fast the kernel is. Use Realtime::stats().max_us
// from a trial run, or assume 12000 us on a GPU that also drives the display.
inline std::size_t suggest_ring_periods(double worst_stall_us, double period_us, double safety = 1.5) {
    const double need = worst_stall_us * safety / period_us;
    return static_cast<std::size_t>(need) + 2;  // +1 rounding up, +1 for the period being rendered
}

class Realtime {
public:
    ~Realtime();
    static Result<std::unique_ptr<Realtime>> create(Device& dev, RealtimeConfig cfg);
    Status start();
    void stop();
    // Real-time safe. Copies one period into `dst` (period_bytes) and returns true; returns false (and counts an
    // underrun) if none is ready. Single consumer thread only.
    bool pop(void* dst) noexcept;
    std::size_t ready() const noexcept;
    RealtimeStats stats() const;  // call after stop(), or accept slightly stale numbers while running

private:
    Realtime();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vkc
