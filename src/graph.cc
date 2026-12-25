// SPDX-License-Identifier: AGPL-3.0-only
// Graph compilation (dependency inference, levels, minimal barriers), Stream (timeline semaphore), Ticket.
#include <algorithm>

#include "device_core.hh"
#include "vkc/stream.hh"

namespace vkc {
namespace {

struct CNode {
    GraphNode::Kind kind = GraphNode::Kind::Dispatch;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    Dispatch groups;
    std::vector<unsigned char> push;  // fixed size, never reallocated after compile
    VkBuffer src = VK_NULL_HANDLE, dst = VK_NULL_HANDLE;
    std::uint64_t src_off = 0, dst_off = 0, bytes = 0;
    std::uint32_t value = 0, level = 0;
    VkPipelineStageFlags stage = 0;
    VkAccessFlags reads = 0, writes = 0;
};

struct Barrier {
    VkPipelineStageFlags src_stage = 0, dst_stage = 0;
    VkAccessFlags src_access = 0, dst_access = 0;
};

struct Range { const Buffer* b; std::uint64_t off, size; bool write; };

bool conflict(const Range& a, const Range& b) {
    return a.b == b.b && (a.write || b.write) && a.off < b.off + b.size && b.off < a.off + a.size;
}

}  // namespace

struct CompiledGraph::Impl {
    std::shared_ptr<DeviceCore> core;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    std::vector<CNode> nodes;
    std::vector<std::uint32_t> order, level_start;  // node indices sorted by level; start of each level in `order`
    std::vector<Barrier> barriers;
    GraphInfo info;
    bool dirty = false;
    Ticket last;  // latest submit of this graph

    // Called with core->mu held and no pending execution of cmd.
    void record() {
        DeviceCore& c = *core;
        VkCommandBufferBeginInfo bi = sty<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
        c.d.reset_cmd(cmd, 0);
        c.d.begin_cmd(cmd, &bi);
        for (std::size_t lvl = 0; lvl + 1 < level_start.size(); ++lvl) {
            if (lvl > 0) {
                const Barrier& b = barriers[lvl - 1];
                VkMemoryBarrier mb = sty<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
                mb.srcAccessMask = b.src_access;
                mb.dstAccessMask = b.dst_access;
                c.d.cmd_barrier(cmd, b.src_stage, b.dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            for (std::uint32_t k = level_start[lvl]; k < level_start[lvl + 1]; ++k) {
                const CNode& n = nodes[order[k]];
                switch (n.kind) {
                    case GraphNode::Kind::Dispatch:
                        c.d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, n.pipeline);
                        if (n.set) c.d.cmd_bind_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, n.layout, 0, 1, &n.set, 0, nullptr);
                        if (!n.push.empty())
                            c.d.cmd_push(cmd, n.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, static_cast<std::uint32_t>(n.push.size()), n.push.data());
                        c.d.cmd_dispatch(cmd, n.groups.x, n.groups.y, n.groups.z);
                        break;
                    case GraphNode::Kind::Copy: {
                        VkBufferCopy r{n.src_off, n.dst_off, n.bytes};
                        c.d.cmd_copy(cmd, n.src, n.dst, 1, &r);
                        break;
                    }
                    case GraphNode::Kind::Fill:
                        c.d.cmd_fill(cmd, n.dst, n.dst_off, n.bytes, n.value);
                        break;
                }
            }
        }
        c.d.end_cmd(cmd);
    }
};

CompiledGraph::CompiledGraph() : impl_(std::make_unique<Impl>()) {}
const GraphInfo& CompiledGraph::info() const { return impl_->info; }

namespace {
Status wait_ticket(DeviceCore& c, Ticket t, std::uint64_t timeout_ns) {
    if (t.value == 0) return {};
    VkSemaphore sem = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(c.mu);
        if (t.stream_id == 0 || t.stream_id > c.sems.size()) return {};
        sem = c.sems[t.stream_id - 1];
    }
    if (!sem) return {};  // stream already destroyed: everything it did has completed
    VkSemaphoreWaitInfo wi = sty<VkSemaphoreWaitInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO);
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &t.value;
    VkResult r = c.d.wait_sems(c.dev, &wi, timeout_ns);
    if (r == VK_TIMEOUT) return Status{Code::Timeout, "ticket not reached before the timeout"};
    if (r == VK_ERROR_DEVICE_LOST) return Status{Code::DeviceLost, "device lost while waiting"};
    if (r != VK_SUCCESS) return Status{Code::Internal, "vkWaitSemaphores failed"};
    return {};
}
}  // namespace

CompiledGraph::~CompiledGraph() {
    if (!impl_ || !impl_->core) return;
    DeviceCore& c = *impl_->core;
    wait_ticket(c, impl_->last, ~0ull);
    std::lock_guard<std::mutex> lk(c.mu);
    if (impl_->cmd) c.d.free_cmd(c.dev, c.pool, 1, &impl_->cmd);
    if (impl_->dpool) c.d.destroy_dpool(c.dev, impl_->dpool, nullptr);
}

Status CompiledGraph::set_push(NodeId node, const void* push, std::size_t bytes) {
    Impl& g = *impl_;
    if (node >= g.nodes.size() || g.nodes[node].kind != GraphNode::Kind::Dispatch) return Status{Code::InvalidArgument, "not a dispatch node"};
    CNode& n = g.nodes[node];
    if (bytes != n.push.size() || (bytes && !push)) return Status{Code::InvalidArgument, "push-constant size differs from the node's"};
    if (bytes && std::memcmp(n.push.data(), push, bytes) != 0) {
        std::memcpy(n.push.data(), push, bytes);
        g.dirty = true;
    }
    return {};
}

Status CompiledGraph::set_groups(NodeId node, Dispatch groups) {
    Impl& g = *impl_;
    if (node >= g.nodes.size() || g.nodes[node].kind != GraphNode::Kind::Dispatch) return Status{Code::InvalidArgument, "not a dispatch node"};
    CNode& n = g.nodes[node];
    if (n.groups.x != groups.x || n.groups.y != groups.y || n.groups.z != groups.z) { n.groups = groups; g.dirty = true; }
    return {};
}

Result<std::unique_ptr<CompiledGraph>> Device::compile(const Graph& graph) {
    VKC_ENTRY();
    DeviceCore& c = *core_;
    const auto& gn = graph.nodes();
    if (gn.empty()) return Status{Code::InvalidArgument, "empty graph"};
    std::unique_ptr<CompiledGraph> out(new CompiledGraph());
    CompiledGraph::Impl& g = *out->impl_;
    g.nodes.resize(gn.size());
    std::vector<std::vector<Range>> ranges(gn.size());
    std::uint32_t total_bound = 0, dispatches = 0;

    // 1. validate and resolve
    for (std::size_t i = 0; i < gn.size(); ++i) {
        const GraphNode& n = gn[i];
        CNode& cn = g.nodes[i];
        cn.kind = n.kind;
        for (NodeId a : n.after) if (a >= i) return Status{Code::InvalidArgument, "'after' must name an earlier node"};
        for (const BufferUse& u : n.uses) {
            if (!u.buffer || u.buffer->impl_->core.get() != core_.get()) return Status{Code::InvalidArgument, "node uses a buffer of another device"};
            const std::uint64_t total = u.buffer->impl_->req_size;
            if (u.offset > total) return Status{Code::InvalidArgument, "buffer range out of bounds"};
            const std::uint64_t size = u.size == kWholeBuffer ? total - u.offset : u.size;
            if (u.offset + size > total) return Status{Code::InvalidArgument, "buffer range out of bounds"};
            ranges[i].push_back({u.buffer, u.offset, std::max<std::uint64_t>(size, 1), u.access != Access::Read});
        }
        switch (n.kind) {
            case GraphNode::Kind::Dispatch: {
                if (!n.kernel || n.kernel->impl_->core.get() != core_.get()) return Status{Code::InvalidArgument, "dispatch uses a kernel of another device"};
                const KernelVariant& v = n.kernel->impl_->variant;
                if (n.uses.size() < v.storage_buffers) return Status{Code::InvalidArgument, "too few buffers for " + n.kernel->impl_->name};
                if (n.push.size() != v.push_constant_bytes) return Status{Code::InvalidArgument, "wrong push-constant size for " + n.kernel->impl_->name};
                for (std::uint32_t b = 0; b < v.storage_buffers; ++b)
                    if (!(n.uses[b].buffer->impl_->usage & kStorage)) return Status{Code::InvalidArgument, "bound buffer lacks kStorage"};
                cn.pipeline = n.kernel->impl_->pipeline;
                cn.layout = n.kernel->impl_->layout;
                cn.groups = n.groups;
                cn.push = n.push;
                cn.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                for (const BufferUse& u : n.uses) {
                    cn.reads |= u.access != Access::Write ? VK_ACCESS_SHADER_READ_BIT : 0;
                    cn.writes |= u.access != Access::Read ? VK_ACCESS_SHADER_WRITE_BIT : 0;
                }
                total_bound += v.storage_buffers;
                ++dispatches;
                break;
            }
            case GraphNode::Kind::Copy: {
                const Buffer::Impl& s = *n.uses[0].buffer->impl_;
                const Buffer::Impl& d = *n.uses[1].buffer->impl_;
                if (&s == &d) return Status{Code::InvalidArgument, "copy within one buffer is not supported"};
                if (!(s.usage & kTransferSrc) || !(d.usage & kTransferDst)) return Status{Code::InvalidArgument, "copy needs kTransferSrc / kTransferDst"};
                if (n.src_offset + n.bytes > s.req_size || n.dst_offset + n.bytes > d.req_size || n.bytes == 0) return Status{Code::InvalidArgument, "copy range out of bounds"};
                cn.src = s.buf; cn.dst = d.buf; cn.src_off = n.src_offset; cn.dst_off = n.dst_offset; cn.bytes = n.bytes;
                cn.stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
                cn.reads = VK_ACCESS_TRANSFER_READ_BIT; cn.writes = VK_ACCESS_TRANSFER_WRITE_BIT;
                break;
            }
            case GraphNode::Kind::Fill: {
                const Buffer::Impl& d = *n.uses[0].buffer->impl_;
                if (!(d.usage & kTransferDst)) return Status{Code::InvalidArgument, "fill needs kTransferDst"};
                if (n.dst_offset % 4 || n.bytes % 4 || n.bytes == 0 || n.dst_offset + n.bytes > d.req_size) return Status{Code::InvalidArgument, "fill range must be non-empty, 4-byte aligned and in bounds"};
                cn.dst = d.buf; cn.dst_off = n.dst_offset; cn.bytes = n.bytes; cn.value = n.value;
                cn.stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
                cn.writes = VK_ACCESS_TRANSFER_WRITE_BIT;
                break;
            }
        }
    }

    // 2. dependencies -> levels (a node runs one level after the latest node it conflicts with)
    std::uint32_t levels = 0;
    for (std::size_t i = 0; i < gn.size(); ++i) {
        std::uint32_t lvl = 0;
        for (std::size_t j = 0; j < i; ++j) {
            bool dep = std::find(gn[i].after.begin(), gn[i].after.end(), j) != gn[i].after.end();
            for (std::size_t a = 0; a < ranges[i].size() && !dep; ++a)
                for (std::size_t b = 0; b < ranges[j].size() && !dep; ++b) dep = conflict(ranges[i][a], ranges[j][b]);
            if (dep) lvl = std::max(lvl, g.nodes[j].level + 1);
        }
        g.nodes[i].level = lvl;
        levels = std::max(levels, lvl + 1);
    }

    // 3. order by level, minimal barriers: one per boundary, covering exactly what crosses it
    g.level_start.assign(levels + 1, 0);
    for (const CNode& n : g.nodes) ++g.level_start[n.level + 1];
    for (std::uint32_t l = 0; l < levels; ++l) g.level_start[l + 1] += g.level_start[l];
    g.order.resize(gn.size());
    {
        std::vector<std::uint32_t> fill(g.level_start.begin(), g.level_start.end() - 1);
        for (std::uint32_t i = 0; i < gn.size(); ++i) g.order[fill[g.nodes[i].level]++] = i;
    }
    for (std::uint32_t l = 0; l + 1 < levels; ++l) {
        Barrier b;
        for (std::uint32_t k = g.level_start[l]; k < g.level_start[l + 1]; ++k) {
            const CNode& n = g.nodes[g.order[k]];
            b.src_stage |= n.stage;
            b.src_access |= n.writes;
        }
        for (std::uint32_t k = g.level_start[l + 1]; k < gn.size(); ++k) {
            const CNode& n = g.nodes[g.order[k]];
            b.dst_stage |= n.stage;
            b.dst_access |= n.reads | n.writes;
        }
        g.barriers.push_back(b);
    }
    g.info = {static_cast<std::uint32_t>(gn.size()), dispatches, levels, levels - 1};

    // 4. Vulkan objects: command buffer, descriptor pool and one set per dispatch with bound buffers
    std::lock_guard<std::mutex> lk(c.mu);
    VkCommandBufferAllocateInfo ai = sty<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    ai.commandPool = c.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if (c.d.alloc_cmd(c.dev, &ai, &g.cmd) != VK_SUCCESS) return Status{Code::Internal, "vkAllocateCommandBuffers failed"};
    g.core = core_;  // the destructor now owns cleanup
    if (total_bound) {
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_bound};
        VkDescriptorPoolCreateInfo dpi = sty<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        dpi.maxSets = dispatches;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        if (c.d.create_dpool(c.dev, &dpi, nullptr, &g.dpool) != VK_SUCCESS) return Status{Code::Internal, "vkCreateDescriptorPool failed"};
        for (std::size_t i = 0; i < gn.size(); ++i) {
            if (gn[i].kind != GraphNode::Kind::Dispatch) continue;
            const KernelVariant& v = gn[i].kernel->impl_->variant;
            if (v.storage_buffers == 0) continue;
            VkDescriptorSetAllocateInfo sai = sty<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
            sai.descriptorPool = g.dpool;
            sai.descriptorSetCount = 1;
            sai.pSetLayouts = &gn[i].kernel->impl_->dsl;
            if (c.d.alloc_sets(c.dev, &sai, &g.nodes[i].set) != VK_SUCCESS) return Status{Code::Internal, "vkAllocateDescriptorSets failed"};
            std::vector<VkDescriptorBufferInfo> infos(v.storage_buffers);
            std::vector<VkWriteDescriptorSet> writes(v.storage_buffers);
            for (std::uint32_t b = 0; b < v.storage_buffers; ++b) {
                infos[b] = {gn[i].uses[b].buffer->impl_->buf, 0, VK_WHOLE_SIZE};
                writes[b] = sty<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
                writes[b].dstSet = g.nodes[i].set;
                writes[b].dstBinding = b;
                writes[b].descriptorCount = 1;
                writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[b].pBufferInfo = &infos[b];
            }
            c.d.update_sets(c.dev, v.storage_buffers, writes.data(), 0, nullptr);
        }
    }
    g.record();
    return out;
}

// --- Stream ------------------------------------------------------------------------------------
struct Stream::Impl {
    std::shared_ptr<DeviceCore> core;
    std::uint32_t id = 0;
    std::uint64_t counter = 0;
    VkSemaphore sem = VK_NULL_HANDLE;
};

Stream::Stream() : impl_(std::make_unique<Impl>()) {}

Stream::~Stream() {
    if (!impl_ || !impl_->core) return;
    DeviceCore& c = *impl_->core;
    wait_ticket(c, last(), ~0ull);
    std::lock_guard<std::mutex> lk(c.mu);
    c.d.destroy_sem(c.dev, impl_->sem, nullptr);
    c.sems[impl_->id - 1] = VK_NULL_HANDLE;
}

std::uint32_t Stream::id() const { return impl_->id; }
Ticket Stream::last() const { return {impl_->counter, impl_->id}; }

bool Stream::done(Ticket t) const {
    DeviceCore& c = *impl_->core;
    VkSemaphore sem = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(c.mu);
        if (t.value == 0 || t.stream_id == 0 || t.stream_id > c.sems.size()) return true;
        sem = c.sems[t.stream_id - 1];
    }
    if (!sem) return true;
    std::uint64_t v = 0;
    c.d.sem_value(c.dev, sem, &v);
    return v >= t.value;
}

Status Stream::wait(Ticket t, std::uint64_t timeout_ns) const { VKC_ENTRY(); return wait_ticket(*impl_->core, t, timeout_ns); }

Result<Ticket> Stream::submit(CompiledGraph& graph, const std::vector<Ticket>& waits) {
    VKC_ENTRY();
    DeviceCore& c = *impl_->core;
    CompiledGraph::Impl& g = *graph.impl_;
    if (g.core.get() != impl_->core.get()) return Status{Code::InvalidArgument, "graph belongs to another device"};
    if (waits.size() > 6) return Status{Code::InvalidArgument, "at most 6 tickets to wait for"};
    if (g.dirty && g.last.value) {  // the command buffer must not be pending while it is re-recorded
        Status st = wait_ticket(c, g.last, ~0ull);
        if (!st.ok()) return st;
    }
    std::lock_guard<std::mutex> lk(c.mu);
    if (g.dirty) { g.record(); g.dirty = false; }
    VkSemaphore sems[7];
    std::uint64_t vals[7];
    VkPipelineStageFlags stages[7];
    std::uint32_t nw = 0;
    if (impl_->counter) { sems[nw] = impl_->sem; vals[nw] = impl_->counter; stages[nw++] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; }
    for (const Ticket& t : waits) {
        if (t.value == 0 || t.stream_id == 0 || t.stream_id > c.sems.size() || t.stream_id == impl_->id) continue;
        VkSemaphore s = c.sems[t.stream_id - 1];
        if (!s) continue;
        sems[nw] = s; vals[nw] = t.value; stages[nw++] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }
    const std::uint64_t signal = impl_->counter + 1;
    VkTimelineSemaphoreSubmitInfo ti = sty<VkTimelineSemaphoreSubmitInfo>(VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO);
    ti.waitSemaphoreValueCount = nw;
    ti.pWaitSemaphoreValues = vals;
    ti.signalSemaphoreValueCount = 1;
    ti.pSignalSemaphoreValues = &signal;
    VkSubmitInfo si = sty<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    si.pNext = &ti;
    si.waitSemaphoreCount = nw;
    si.pWaitSemaphores = sems;
    si.pWaitDstStageMask = stages;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g.cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &impl_->sem;
    VkResult r = c.d.queue_submit(c.queue, 1, &si, VK_NULL_HANDLE);
    if (r == VK_ERROR_DEVICE_LOST) return Status{Code::DeviceLost, "device lost on submit"};
    if (r != VK_SUCCESS) return Status{Code::Internal, "vkQueueSubmit failed"};
    impl_->counter = signal;
    g.last = {signal, impl_->id};
    return g.last;
}

Result<std::unique_ptr<Stream>> Device::create_stream(StreamPriority) {
    DeviceCore& c = *core_;
    if (!c.caps.timeline_semaphore) return Status{Code::Unsupported, "streams need timeline semaphores"};
    VkSemaphoreTypeCreateInfo ti = sty<VkSemaphoreTypeCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    ti.initialValue = 0;
    VkSemaphoreCreateInfo si = sty<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
    si.pNext = &ti;
    std::unique_ptr<Stream> s(new Stream());
    std::lock_guard<std::mutex> lk(c.mu);
    if (c.d.create_sem(c.dev, &si, nullptr, &s->impl_->sem) != VK_SUCCESS) return Status{Code::Internal, "vkCreateSemaphore failed"};
    c.sems.push_back(s->impl_->sem);
    s->impl_->id = static_cast<std::uint32_t>(c.sems.size());
    s->impl_->core = core_;
    return s;
}

}  // namespace vkc
