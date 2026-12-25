// SPDX-License-Identifier: AGPL-3.0-only
// Graph: a task graph described on the host. Dependencies are INFERRED from the declared read/write sets
// (RAW, WAR and WAW on overlapping buffer ranges), never written by hand; `after` adds explicit ones.
// Sequential semantics: the result equals executing the nodes in insertion order, but independent nodes may
// run concurrently. Buffers and kernels must outlive every CompiledGraph made from the Graph.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "vkc/kernel.hh"
#include "vkc/memory.hh"

namespace vkc {

enum class Access { Read, Write, ReadWrite };
inline constexpr std::size_t kWholeBuffer = ~std::size_t{0};
using NodeId = std::uint32_t;

struct BufferUse {
    const Buffer* buffer = nullptr;
    Access access = Access::Read;
    std::size_t offset = 0, size = kWholeBuffer;  // byte range touched
};

struct GraphNode {
    enum class Kind { Dispatch, Copy, Fill } kind = Kind::Dispatch;
    const Kernel* kernel = nullptr;
    Dispatch groups;
    std::vector<BufferUse> uses;             // Dispatch: the first variant().storage_buffers are bound to bindings 0..n-1
    std::vector<unsigned char> push;         // Dispatch: initial push constants (changeable with CompiledGraph::set_push)
    std::size_t bytes = 0;                   // Copy / Fill
    std::size_t src_offset = 0, dst_offset = 0;
    std::uint32_t value = 0;                 // Fill
    std::vector<NodeId> after;               // explicit extra dependencies
};

struct GraphInfo {
    std::uint32_t nodes = 0, dispatches = 0;
    std::uint32_t levels = 0;    // groups of mutually independent nodes, executed in order
    std::uint32_t barriers = 0;  // pipeline barriers emitted (= levels - 1: one per boundary)
};

class Graph {
public:
    NodeId dispatch(const Kernel& k, Dispatch groups, std::vector<BufferUse> uses, const void* push = nullptr, std::size_t push_bytes = 0,
                    std::vector<NodeId> after = {}) {
        GraphNode n;
        n.kind = GraphNode::Kind::Dispatch;
        n.kernel = &k; n.groups = groups; n.uses = std::move(uses); n.after = std::move(after);
        if (push_bytes) n.push.assign(static_cast<const unsigned char*>(push), static_cast<const unsigned char*>(push) + push_bytes);
        return add(std::move(n));
    }
    // Copy between two DIFFERENT buffers (needs kTransferSrc / kTransferDst).
    NodeId copy(const Buffer& src, std::size_t src_offset, const Buffer& dst, std::size_t dst_offset, std::size_t bytes, std::vector<NodeId> after = {}) {
        GraphNode n;
        n.kind = GraphNode::Kind::Copy;
        n.bytes = bytes; n.src_offset = src_offset; n.dst_offset = dst_offset; n.after = std::move(after);
        n.uses = {{&src, Access::Read, src_offset, bytes}, {&dst, Access::Write, dst_offset, bytes}};
        return add(std::move(n));
    }
    // Fill with a 32-bit pattern; offset and bytes must be multiples of 4 (needs kTransferDst).
    NodeId fill(const Buffer& dst, std::size_t offset, std::size_t bytes, std::uint32_t value, std::vector<NodeId> after = {}) {
        GraphNode n;
        n.kind = GraphNode::Kind::Fill;
        n.bytes = bytes; n.dst_offset = offset; n.value = value; n.after = std::move(after);
        n.uses = {{&dst, Access::Write, offset, bytes}};
        return add(std::move(n));
    }
    const std::vector<GraphNode>& nodes() const { return nodes_; }

private:
    NodeId add(GraphNode n) { nodes_.push_back(std::move(n)); return static_cast<NodeId>(nodes_.size() - 1); }
    std::vector<GraphNode> nodes_;
};

}  // namespace vkc
