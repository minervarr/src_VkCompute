// SPDX-License-Identifier: AGPL-3.0-only
// Streams, compiled graphs and tickets: ordered asynchronous work with automatic barriers.
// DESIGN CONTRACT: docs/02_arquitectura.tex (sections "Sincronización, Stream, Graph y Ticket" and "Camino de baja latencia").
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "vkc/graph.hh"
#include "vkc/status.hh"

namespace vkc {

enum class StreamPriority { Normal, Low, Realtime };  // accepted now; Realtime takes effect with the low-latency path (V9)

// A ticket is a timeline-semaphore value: cheap to copy, pollable without blocking, waitable.
// value == 0 means "nothing to wait for" (always done).
struct Ticket {
    std::uint64_t value = 0;
    std::uint32_t stream_id = 0;
};

// A Graph recorded once into a command buffer, replayed many times. Replaying costs no allocation; changing
// push constants (set_push) re-records the command buffer on the next submit, still without heap allocation.
class CompiledGraph {
public:
    ~CompiledGraph();
    CompiledGraph(const CompiledGraph&) = delete;
    CompiledGraph& operator=(const CompiledGraph&) = delete;

    const GraphInfo& info() const;
    // Replaces the push constants of a Dispatch node (same size as before).
    Status set_push(NodeId node, const void* push, std::size_t bytes);
    // Replaces the workgroup counts of a Dispatch node (re-recorded on the next submit, no allocation).
    Status set_groups(NodeId node, Dispatch groups);

private:
    friend class Device;
    friend class Stream;
    CompiledGraph();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Work submitted to one stream executes in order; streams run concurrently and synchronize through tickets.
// Not thread-safe: one per producer thread (the Device is).
class Stream {
public:
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    // Does not block. The graph starts after everything previously submitted to this stream and after every
    // ticket in `wait` (at most 6). Re-submitting a graph waits first for its previous run if it must re-record.
    Result<Ticket> submit(CompiledGraph& graph, const std::vector<Ticket>& wait = {});
    bool done(Ticket t) const;                                  // never blocks
    Status wait(Ticket t, std::uint64_t timeout_ns = ~0ull) const;  // Code::Timeout if not reached
    Ticket last() const;                                        // ticket of the latest submit
    std::uint32_t id() const;

private:
    friend class Device;
    Stream();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vkc
