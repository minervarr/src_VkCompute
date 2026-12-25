// SPDX-License-Identifier: AGPL-3.0-only
// Device creation and selection, queue, own memory allocator (blocks + RangeAllocator), Buffer, staging.
#include "vkc/device.hh"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unistd.h>

#include "device_core.hh"

namespace vkc {
Buffer::Buffer() : impl_(std::make_unique<Impl>()) {}
Buffer::~Buffer() {
    if (!impl_ || !impl_->core) return;
    std::lock_guard<std::mutex> lk(impl_->core->mu);
    impl_->core->destroy_buffer(impl_->buf, impl_->a);
}
std::size_t Buffer::size() const { return impl_->req_size; }
MemoryKind Buffer::kind() const { return impl_->kind; }
void* Buffer::mapped() const { return impl_->mapped; }
std::uint64_t Buffer::device_address() const { return impl_->address; }
const std::string& Buffer::name() const { return impl_->name; }

Image::Image() : impl_(std::make_unique<Impl>()) {}
Image::~Image() {
    if (!impl_ || !impl_->core) return;
    std::lock_guard<std::mutex> lk(impl_->core->mu);
    DeviceCore& c = *impl_->core;
    if (impl_->view) c.d.destroy_view(c.dev, impl_->view, nullptr);
    if (impl_->image) c.d.destroy_image(c.dev, impl_->image, nullptr);
    if (impl_->a.block) c.release(impl_->a);
}
Image::Impl::~Impl() = default;
std::uint32_t Image::width() const { return impl_->desc.width; }
std::uint32_t Image::height() const { return impl_->desc.height; }
ImageFormat Image::format() const { return impl_->desc.format; }
std::size_t Image::texel_bytes() const { return impl_->texel; }

DeviceCore::~DeviceCore() {
    if (!dev) return;
    if (owns_device) d.wait_idle(dev);
    else d.queue_wait_idle(queue);  // host-owned device: wait only for our own queue
    save_cache();
    for (VkSemaphore sm : sems) if (sm) d.destroy_sem(dev, sm, nullptr);
    if (dpool) d.destroy_dpool(dev, dpool, nullptr);
    if (pcache) d.destroy_cache(dev, pcache, nullptr);
    destroy_buffer(up.buf, up.a);
    destroy_buffer(down.buf, down.a);
    for (auto& per_type : blocks)
        for (auto& b : per_type) d.free_memory(dev, b->mem, nullptr);
    if (fence) d.destroy_fence(dev, fence, nullptr);
    if (pool) d.destroy_pool(dev, pool, nullptr);
    if (owns_device) d.destroy_device(dev, nullptr);
}

int DeviceCore::find_type(std::uint32_t bits, MemoryKind kind) const {
    int best = -1, best_score = 0;
    for (std::uint32_t i = 0; i < caps.memory_types.size(); ++i) {
        if (!(bits & (1u << i))) continue;
        const MemoryTypeInfo& t = caps.memory_types[i];
        int score = 0;
        switch (kind) {
            case MemoryKind::DeviceLocal: score = t.device_local ? (t.host_visible ? 2 : 3) : 1; break;
            case MemoryKind::Upload: if (t.host_visible) score = 1 + 4 * t.host_coherent + 2 * !t.host_cached + t.device_local; break;
            case MemoryKind::Readback: if (t.host_visible) score = 1 + 4 * t.host_cached + t.host_coherent + 2 * !t.device_local; break;
            case MemoryKind::Unified: if (t.host_visible && t.device_local) score = 1; break;
        }
        if (score > best_score) { best_score = score; best = static_cast<int>(i); }
    }
    return best;
}

Result<Alloc> DeviceCore::allocate(const VkMemoryRequirements& req, std::uint32_t type) {
    const MemoryTypeInfo& ti = caps.memory_types[type];
    const bool visible = ti.host_visible;
    const std::uint64_t atom = visible && !ti.host_coherent ? caps.non_coherent_atom_size : 1;
    const std::uint64_t align = std::max<std::uint64_t>(req.alignment, atom);
    const std::uint64_t size = align_up(req.size, align);
    auto& list = blocks[type];
    if (size <= kDedicatedAbove) {
        for (auto& b : list) {
            if (b->dedicated) continue;
            const std::uint64_t off = b->ra.allocate(size, align);
            if (off != RangeAllocator::npos) { in_use += size; ++live; return Alloc{b.get(), off, size, type}; }
        }
    }
    if (caps.max_memory_allocation_count && vk_allocs + 1 >= caps.max_memory_allocation_count)
        return Status{Code::OutOfMemory, "maxMemoryAllocationCount reached"};
    const bool dedicated = size > kDedicatedAbove;
    std::uint64_t bsize = dedicated ? size : std::min<std::uint64_t>(kBlockBytes, std::max<std::uint64_t>(caps.heaps[ti.heap].size / 4, size));
    bsize = align_up(bsize, std::max<std::uint64_t>(atom, 1));
    auto blk = std::make_unique<MemBlock>(bsize);
    blk->dedicated = dedicated;
    VkMemoryAllocateFlagsInfo flags = sty<VkMemoryAllocateFlagsInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO);
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai = sty<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    ai.allocationSize = bsize;
    ai.memoryTypeIndex = type;
    if (bda) ai.pNext = &flags;
    VkResult r = d.alloc_memory(dev, &ai, nullptr, &blk->mem);
    if (r != VK_SUCCESS)
        return Status{r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY ? Code::OutOfMemory : Code::Internal,
                      "vkAllocateMemory failed for " + std::to_string(bsize) + " bytes (VkResult " + std::to_string(static_cast<int>(r)) + ")"};
    if (visible) {
        void* p = nullptr;
        if (d.map_memory(dev, blk->mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
            d.free_memory(dev, blk->mem, nullptr);
            return Status{Code::Internal, "vkMapMemory failed"};
        }
        blk->map = static_cast<unsigned char*>(p);
    }
    const std::uint64_t off = blk->ra.allocate(size, align);  // offset 0 in a fresh block
    ++vk_allocs;
    reserved += bsize;
    in_use += size;
    ++live;
    Alloc out{blk.get(), off, size, type};
    list.push_back(std::move(blk));
    return out;
}

void DeviceCore::release(const Alloc& a) {
    if (!a.block) return;
    a.block->ra.free(a.offset, a.size);
    in_use -= a.size;
    --live;
    auto& list = blocks[a.type];
    std::size_t regular = 0;
    for (auto& b : list) regular += !b->dedicated;
    if (a.block->ra.empty() && (a.block->dedicated || regular > 1)) {  // keep one regular block as a cache
        d.free_memory(dev, a.block->mem, nullptr);
        reserved -= a.block->size;
        --vk_allocs;
        list.erase(std::find_if(list.begin(), list.end(), [&](const auto& b) { return b.get() == a.block; }));
    }
}

Status DeviceCore::make_buffer(std::uint64_t size, VkBufferUsageFlags usage, MemoryKind kind, VkBuffer* buf, Alloc* a) {
    VkBufferCreateInfo bi = sty<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = d.create_buffer(dev, &bi, nullptr, buf);
    if (r != VK_SUCCESS) return Status{r == VK_ERROR_OUT_OF_DEVICE_MEMORY ? Code::OutOfMemory : Code::Internal, "vkCreateBuffer failed"};
    VkMemoryRequirements req{};
    d.buffer_reqs(dev, *buf, &req);
    const int type = find_type(req.memoryTypeBits, kind);
    if (type < 0) {
        d.destroy_buffer(dev, *buf, nullptr);
        *buf = VK_NULL_HANDLE;
        return Status{Code::Unsupported, "this device has no memory type for the requested MemoryKind"};
    }
    auto al = allocate(req, static_cast<std::uint32_t>(type));
    if (!al.ok()) {
        d.destroy_buffer(dev, *buf, nullptr);
        *buf = VK_NULL_HANDLE;
        return al.status();
    }
    *a = al.value();
    if (d.bind_buffer(dev, *buf, a->block->mem, a->offset) != VK_SUCCESS) {
        release(*a);
        d.destroy_buffer(dev, *buf, nullptr);
        *buf = VK_NULL_HANDLE;
        *a = Alloc{};
        return Status{Code::Internal, "vkBindBufferMemory failed"};
    }
    return {};
}

void DeviceCore::destroy_buffer(VkBuffer buf, const Alloc& a) {
    if (buf) d.destroy_buffer(dev, buf, nullptr);
    release(a);
}

Status DeviceCore::ensure_staging(Staging& s, MemoryKind kind, std::uint64_t want) {
    want = std::min<std::uint64_t>(std::max<std::uint64_t>(want, 4096), kStagingChunk);
    if (s.buf && s.size >= want) return {};
    destroy_buffer(s.buf, s.a);
    s = Staging{};
    Status st = make_buffer(want, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, kind, &s.buf, &s.a);
    if (st.ok()) s.size = want;
    return st;
}

void DeviceCore::flush(const Alloc& a, std::uint64_t off, std::uint64_t n) {
    if (caps.memory_types[a.type].host_coherent) return;
    const std::uint64_t atom = caps.non_coherent_atom_size;
    const std::uint64_t b = align_down(a.offset + off, atom), e = std::min(align_up(a.offset + off + n, atom), a.offset + a.size);
    VkMappedMemoryRange r = sty<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
    r.memory = a.block->mem; r.offset = b; r.size = e - b;
    d.flush_ranges(dev, 1, &r);
}

void DeviceCore::invalidate(const Alloc& a, std::uint64_t off, std::uint64_t n) {
    if (caps.memory_types[a.type].host_coherent) return;
    const std::uint64_t atom = caps.non_coherent_atom_size;
    const std::uint64_t b = align_down(a.offset + off, atom), e = std::min(align_up(a.offset + off + n, atom), a.offset + a.size);
    VkMappedMemoryRange r = sty<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
    r.memory = a.block->mem; r.offset = b; r.size = e - b;
    d.invalidate_ranges(dev, 1, &r);
}

Status DeviceCore::begin_cmd() {
    VkCommandBufferBeginInfo bi = sty<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    d.reset_cmd(cmd, 0);
    if (d.begin_cmd(cmd, &bi) != VK_SUCCESS) return Status{Code::Internal, "vkBeginCommandBuffer failed"};
    return {};
}

Status DeviceCore::submit_and_wait() {
    d.end_cmd(cmd);
    VkSubmitInfo si = sty<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    d.reset_fences(dev, 1, &fence);
    VkResult r = d.queue_submit(queue, 1, &si, fence);
    if (r == VK_ERROR_DEVICE_LOST) return Status{Code::DeviceLost, "device lost on submit"};
    if (r != VK_SUCCESS) return Status{Code::Internal, "vkQueueSubmit failed"};
    r = d.wait_fences(dev, 1, &fence, VK_TRUE, ~0ull);
    if (r == VK_ERROR_DEVICE_LOST) return Status{Code::DeviceLost, "device lost while waiting"};
    if (r != VK_SUCCESS) return Status{Code::Internal, "vkWaitForFences failed"};
    return {};
}

Status DeviceCore::copy_now(VkBuffer src, std::uint64_t so, VkBuffer dst, std::uint64_t dof, std::uint64_t n) {
    Status st = begin_cmd();
    if (!st.ok()) return st;
    VkBufferCopy c{so, dof, n};
    d.cmd_copy(cmd, src, dst, 1, &c);
    return submit_and_wait();
}

Status DeviceCore::save_cache() {
    if (!pcache || cache_file.empty()) return {};
    std::size_t n = 0;
    if (d.get_cache_data(dev, pcache, &n, nullptr) != VK_SUCCESS || n == 0) return {};
    std::vector<char> data(n);
    if (d.get_cache_data(dev, pcache, &n, data.data()) != VK_SUCCESS) return Status{Code::Internal, "vkGetPipelineCacheData failed"};
    std::error_code ec;
    std::filesystem::create_directories(cache_file.parent_path(), ec);
    const std::filesystem::path tmp = cache_file.string() + ".tmp" + std::to_string(::getpid());
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(data.data(), static_cast<std::streamsize>(n));
        if (!f) return Status{Code::Internal, "cannot write the pipeline cache file"};
    }
    std::filesystem::rename(tmp, cache_file, ec);  // atomic replace
    if (ec) return Status{Code::Internal, "cannot replace the pipeline cache file: " + ec.message()};
    return {};
}

Device::Device() = default;
Device::~Device() = default;
QueuePriority Device::queue_priority() const { return core_->queue_priority; }
const Capabilities& Device::capabilities() const { return core_->caps; }

Result<std::unique_ptr<Buffer>> Device::create_buffer(const BufferDesc& desc) {
    VKC_ENTRY();
    DeviceCore& c = *core_;
    if (desc.size == 0) return Status{Code::InvalidArgument, "buffer size is 0"};
    if ((desc.usage & kDeviceAddress) && !c.bda) return Status{Code::Unsupported, "kDeviceAddress needs bufferDeviceAddress"};
    VkBufferUsageFlags u = 0;
    if (desc.usage & kStorage) u |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (desc.usage & kTransferSrc) u |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (desc.usage & kTransferDst) u |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (desc.usage & kDeviceAddress) u |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!u) return Status{Code::InvalidArgument, "buffer usage is empty"};
    if (desc.size > c.caps.max_storage_buffer_range && (desc.usage & kStorage))
        return Status{Code::Unsupported, "size exceeds maxStorageBufferRange; split the data or use device addresses"};
    std::unique_ptr<Buffer> b(new Buffer());
    std::lock_guard<std::mutex> lk(c.mu);
    VkBuffer buf = VK_NULL_HANDLE;
    Alloc a;
    Status st = c.make_buffer(desc.size, u, desc.memory, &buf, &a);
    if (!st.ok()) return st;
    Buffer::Impl& im = *b->impl_;
    im.core = core_;
    im.buf = buf; im.a = a; im.req_size = desc.size; im.kind = desc.memory; im.usage = desc.usage; im.name = desc.debug_name;
    if (a.block->map) im.mapped = a.block->map + a.offset;
    if (desc.usage & kDeviceAddress) {
        VkBufferDeviceAddressInfo ai = sty<VkBufferDeviceAddressInfo>(VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO);
        ai.buffer = buf;
        im.address = c.d.buffer_address(c.dev, &ai);
    }
    return b;
}

Status Device::upload(Buffer& dst, const void* src, std::size_t bytes, std::size_t off) {
    VKC_ENTRY();
    DeviceCore& c = *core_;
    Buffer::Impl& b = *dst.impl_;
    if (b.core.get() != core_.get()) return Status{Code::InvalidArgument, "buffer belongs to another device"};
    if (off > b.req_size || bytes > b.req_size - off) return Status{Code::InvalidArgument, "upload out of range"};
    if (bytes == 0) return {};
    std::lock_guard<std::mutex> lk(c.mu);
    if (b.mapped) {
        std::memcpy(b.mapped + off, src, bytes);
        c.flush(b.a, off, bytes);
        return {};
    }
    if (!(b.usage & kTransferDst)) return Status{Code::InvalidArgument, "buffer lacks kTransferDst"};
    Status st = c.ensure_staging(c.up, MemoryKind::Upload, bytes);
    if (!st.ok()) return st;
    const auto* p = static_cast<const unsigned char*>(src);
    for (std::uint64_t done = 0; done < bytes;) {
        const std::uint64_t n = std::min<std::uint64_t>(bytes - done, c.up.size);
        std::memcpy(c.up.a.block->map + c.up.a.offset, p + done, n);
        c.flush(c.up.a, 0, n);
        st = c.copy_now(c.up.buf, 0, b.buf, off + done, n);
        if (!st.ok()) return st;
        done += n;
    }
    return {};
}

Status Device::download(const Buffer& src, void* dst, std::size_t bytes, std::size_t off) {
    VKC_ENTRY();
    DeviceCore& c = *core_;
    const Buffer::Impl& b = *src.impl_;
    if (b.core.get() != core_.get()) return Status{Code::InvalidArgument, "buffer belongs to another device"};
    if (off > b.req_size || bytes > b.req_size - off) return Status{Code::InvalidArgument, "download out of range"};
    if (bytes == 0) return {};
    std::lock_guard<std::mutex> lk(c.mu);
    if (b.mapped) {
        c.invalidate(b.a, off, bytes);
        std::memcpy(dst, b.mapped + off, bytes);
        return {};
    }
    if (!(b.usage & kTransferSrc)) return Status{Code::InvalidArgument, "buffer lacks kTransferSrc"};
    Status st = c.ensure_staging(c.down, MemoryKind::Readback, bytes);
    if (!st.ok()) return st;
    auto* p = static_cast<unsigned char*>(dst);
    for (std::uint64_t done = 0; done < bytes;) {
        const std::uint64_t n = std::min<std::uint64_t>(bytes - done, c.down.size);
        st = c.copy_now(b.buf, off + done, c.down.buf, 0, n);
        if (!st.ok()) return st;
        c.invalidate(c.down.a, 0, n);
        std::memcpy(p + done, c.down.a.block->map + c.down.a.offset, n);
        done += n;
    }
    return {};
}

std::vector<HeapBudget> Device::budget() const {
    const DeviceCore& c = *core_;
    std::vector<HeapBudget> out;
    for (const auto& h : c.caps.heaps) out.push_back({h.size, h.size, 0, h.device_local, false});
    if (!c.caps.memory_budget) return out;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bp = sty<VkPhysicalDeviceMemoryBudgetPropertiesEXT>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
    VkPhysicalDeviceMemoryProperties2 mp = sty<VkPhysicalDeviceMemoryProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2);
    mp.pNext = &bp;
    c.ctx->f.mem_props2(c.pd, &mp);
    for (std::size_t i = 0; i < out.size() && i < VK_MAX_MEMORY_HEAPS; ++i) { out[i].budget = bp.heapBudget[i]; out[i].usage = bp.heapUsage[i]; out[i].from_driver = true; }
    return out;
}

AllocatorStats Device::allocator_stats() const {
    std::lock_guard<std::mutex> lk(core_->mu);
    return {core_->in_use, core_->reserved, core_->vk_allocs, core_->live};
}

// --- kernels ------------------------------------------------------------------------------------
Kernel::Kernel() : impl_(std::make_unique<Impl>()) {}
Kernel::~Kernel() {
    if (!impl_ || !impl_->core) return;
    DeviceCore& c = *impl_->core;
    std::lock_guard<std::mutex> lk(c.mu);
    if (impl_->pipeline) c.d.destroy_pipeline(c.dev, impl_->pipeline, nullptr);
    if (impl_->layout) c.d.destroy_pl(c.dev, impl_->layout, nullptr);
    if (impl_->dsl) c.d.destroy_dsl(c.dev, impl_->dsl, nullptr);
}
const KernelVariant& Kernel::variant() const { return impl_->variant; }
const std::string& Kernel::name() const { return impl_->name; }

Result<std::unique_ptr<Kernel>> Device::create_kernel(const KernelSet& set, const KernelOptions& opt, std::vector<Advisory>* advisories) {
    DeviceCore& c = *core_;
    const Capabilities& cap = c.caps;
    auto note = [&](const char* code, Severity sev, std::string text) {
        if (advisories) advisories->push_back({code, sev, std::move(text), {}});
    };
    const KernelVariant* best = nullptr;
    int top_rank = -1000000;
    std::string best_missing;
    for (const KernelVariant& v : set.variants) {
        top_rank = std::max(top_rank, v.quality_rank);
        std::string why;
        if (!v.code.words || v.code.count == 0) why = "empty SPIR-V";
        else if (v.needs.fp64 && !cap.fp64) why = "needs fp64";
        else if (v.needs.int64 && !cap.int64) why = "needs int64";
        else if (v.needs.subgroup_arithmetic && !cap.subgroup_arithmetic) why = "needs subgroup arithmetic";
        else if (v.needs.buffer_device_address && !cap.buffer_device_address) why = "needs buffer device address";
        else if (v.needs.denorm_preserve_fp64 && !cap.float_controls.denorm_preserve64) why = "needs fp64 denormal preservation";
        else if (v.needs.min_shared_memory_bytes > cap.max_shared_memory_bytes) why = "needs more shared memory";
        else if (opt.precision == Precision::Strict && v.precision == Precision::Fast) why = "variant is Fast but Strict was requested";
        else if (v.push_constant_bytes > cap.max_push_constants_bytes) why = "push constants too large";
        else if (v.local_size[0] * v.local_size[1] * v.local_size[2] > cap.max_workgroup_invocations) why = "workgroup too large";
        if (!why.empty()) {
            note("variant_excluded", Severity::Info, set.name + "/" + v.name + " excluded on " + cap.name + ": " + why);
            continue;
        }
        if (!best || v.quality_rank > best->quality_rank) best = &v;
    }
    if (!best) {
        note("no_eligible_variant", Severity::Limit, "no variant of " + set.name + " can run on " + cap.name);
        return Status{Code::Unsupported, "no eligible variant of kernel " + set.name};
    }
    if (best->quality_rank < top_rank)
        note("kernel_variant_fallback", Severity::Warning, set.name + ": best variant not eligible on " + cap.name + "; using " + best->name + " (lower quality_rank)");

    std::unique_ptr<Kernel> k(new Kernel());
    Kernel::Impl& im = *k->impl_;
    im.variant = *best;
    im.name = set.name + "/" + best->name;
    std::lock_guard<std::mutex> lk(c.mu);
    VkShaderModuleCreateInfo smi = sty<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    smi.codeSize = best->code.count * 4;
    smi.pCode = best->code.words;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (c.d.create_shader(c.dev, &smi, nullptr, &sm) != VK_SUCCESS) return Status{Code::ShaderError, "vkCreateShaderModule rejected the SPIR-V of " + im.name};

    std::vector<VkDescriptorSetLayoutBinding> binds(best->storage_buffers + best->storage_images);
    for (std::uint32_t i = 0; i < binds.size(); ++i) {
        binds[i] = {};
        binds[i].binding = i;
        binds[i].descriptorType = i < best->storage_buffers ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli = sty<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    dli.bindingCount = static_cast<std::uint32_t>(binds.size());
    dli.pBindings = binds.data();
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, best->push_constant_bytes};
    VkPipelineLayoutCreateInfo pli = sty<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &im.dsl;
    pli.pushConstantRangeCount = best->push_constant_bytes ? 1 : 0;
    pli.pPushConstantRanges = &pcr;
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<std::uint32_t> values;
    for (const SpecConstant& sc : opt.spec) {
        entries.push_back({sc.id, static_cast<std::uint32_t>(values.size() * 4), 4});
        values.push_back(sc.value);
    }
    VkSpecializationInfo spi{static_cast<std::uint32_t>(entries.size()), entries.data(), values.size() * 4, values.data()};
    VkComputePipelineCreateInfo pi = sty<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    pi.stage = sty<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
    pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pi.stage.module = sm;
    pi.stage.pName = best->entry.c_str();
    pi.stage.pSpecializationInfo = entries.empty() ? nullptr : &spi;

    Status result;
    if (c.d.create_dsl(c.dev, &dli, nullptr, &im.dsl) != VK_SUCCESS) result = Status{Code::Internal, "vkCreateDescriptorSetLayout failed"};
    else if (pli.pSetLayouts = &im.dsl, c.d.create_pl(c.dev, &pli, nullptr, &im.layout) != VK_SUCCESS) result = Status{Code::Internal, "vkCreatePipelineLayout failed"};
    else {
        pi.layout = im.layout;
        VkResult r = c.d.create_pipelines(c.dev, c.pcache, 1, &pi, nullptr, &im.pipeline);
        if (r != VK_SUCCESS) result = Status{Code::ShaderError, "vkCreateComputePipelines failed for " + im.name + " (VkResult " + std::to_string(static_cast<int>(r)) + ")"};
    }
    c.d.destroy_shader(c.dev, sm, nullptr);
    im.core = core_;  // from here the destructor releases whatever was created
    if (!result.ok()) return result;
    return k;
}

Status Device::run(const Kernel& kernel, Dispatch g, const std::vector<const Buffer*>& buffers, const void* push, std::size_t push_bytes) {
    return run(kernel, g, buffers, std::vector<Image*>{}, push, push_bytes);
}

Status Device::run(const Kernel& kernel, Dispatch g, const std::vector<const Buffer*>& buffers, const std::vector<Image*>& images, const void* push, std::size_t push_bytes) {
    VKC_ENTRY();
    DeviceCore& c = *core_;
    const Kernel::Impl& k = *kernel.impl_;
    if (k.core.get() != core_.get()) return Status{Code::InvalidArgument, "kernel belongs to another device"};
    if (buffers.size() != k.variant.storage_buffers) return Status{Code::InvalidArgument, "wrong number of buffers for " + k.name};
    if (images.size() != k.variant.storage_images) return Status{Code::InvalidArgument, "wrong number of images for " + k.name};
    for (const Image* im : images) if (!im || im->impl_->core.get() != core_.get()) return Status{Code::InvalidArgument, "image belongs to another device"};
    if (push_bytes != k.variant.push_constant_bytes || (push_bytes && !push)) return Status{Code::InvalidArgument, "wrong push-constant size for " + k.name};
    for (const Buffer* b : buffers) {
        if (!b || b->impl_->core.get() != core_.get()) return Status{Code::InvalidArgument, "buffer belongs to another device"};
        if (!(b->impl_->usage & kStorage)) return Status{Code::InvalidArgument, "buffer lacks kStorage"};
    }
    std::lock_guard<std::mutex> lk(c.mu);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!buffers.empty() || !images.empty()) {
        if (!c.dpool) {
            VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16}};
            VkDescriptorPoolCreateInfo dpi = sty<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
            dpi.maxSets = 4;
            dpi.poolSizeCount = 2;
            dpi.pPoolSizes = ps;
            if (c.d.create_dpool(c.dev, &dpi, nullptr, &c.dpool) != VK_SUCCESS) return Status{Code::Internal, "vkCreateDescriptorPool failed"};
        }
        if (buffers.size() > 64 || images.size() > 16) return Status{Code::Unsupported, "more than 64 storage buffers in one immediate run"};
        c.d.reset_dpool(c.dev, c.dpool, 0);  // safe: the previous run() already waited for its fence
        VkDescriptorSetAllocateInfo ai = sty<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ai.descriptorPool = c.dpool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &k.dsl;
        if (c.d.alloc_sets(c.dev, &ai, &set) != VK_SUCCESS) return Status{Code::Internal, "vkAllocateDescriptorSets failed"};
        std::vector<VkDescriptorBufferInfo> infos(buffers.size());
        std::vector<VkDescriptorImageInfo> iinfos(images.size());
        std::vector<VkWriteDescriptorSet> writes(buffers.size() + images.size());
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            infos[i] = {buffers[i]->impl_->buf, 0, VK_WHOLE_SIZE};
            writes[i] = sty<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            writes[i].dstSet = set;
            writes[i].dstBinding = static_cast<std::uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        for (std::size_t i = 0; i < images.size(); ++i) {
            iinfos[i] = {VK_NULL_HANDLE, images[i]->impl_->view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet& w = writes[buffers.size() + i];
            w = sty<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            w.dstSet = set;
            w.dstBinding = static_cast<std::uint32_t>(buffers.size() + i);
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w.pImageInfo = &iinfos[i];
        }
        c.d.update_sets(c.dev, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
    Status st = c.begin_cmd();
    if (!st.ok()) return st;
    VkMemoryBarrier mb = sty<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    c.d.cmd_barrier(c.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    c.d.cmd_bind_pipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
    if (set) c.d.cmd_bind_sets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, 1, &set, 0, nullptr);
    if (push_bytes) c.d.cmd_push(c.cmd, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, static_cast<std::uint32_t>(push_bytes), push);
    c.d.cmd_dispatch(c.cmd, g.x, g.y, g.z);
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    c.d.cmd_barrier(c.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    return c.submit_and_wait();
}

Result<std::unique_ptr<Image>> Device::create_image(const ImageDesc& desc) {
    VKC_ENTRY();
    DeviceCore& c = *core_;
    if (desc.width == 0 || desc.height == 0) return Status{Code::InvalidArgument, "image size is 0"};
    std::unique_ptr<Image> img(new Image());
    Image::Impl& im = *img->impl_;
    im.desc = desc;
    im.texel = desc.format == ImageFormat::R32F ? 4 : 16;
    std::lock_guard<std::mutex> lk(c.mu);
    VkImageCreateInfo ci = sty<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = desc.format == ImageFormat::R32F ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT;
    ci.extent = {desc.width, desc.height, 1};
    ci.mipLevels = 1; ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = c.d.create_image(c.dev, &ci, nullptr, &im.image);
    if (r != VK_SUCCESS) return Status{r == VK_ERROR_OUT_OF_DEVICE_MEMORY ? Code::OutOfMemory : Code::Unsupported, "vkCreateImage failed (size or format not supported)"};
    VkMemoryRequirements req{};
    c.d.image_reqs(c.dev, im.image, &req);
    const int type = c.find_type(req.memoryTypeBits, MemoryKind::DeviceLocal);
    if (type < 0) { c.d.destroy_image(c.dev, im.image, nullptr); im.image = VK_NULL_HANDLE; return Status{Code::Unsupported, "no device-local memory type for images"}; }
    auto al = c.allocate(req, static_cast<std::uint32_t>(type));
    if (!al.ok()) { c.d.destroy_image(c.dev, im.image, nullptr); im.image = VK_NULL_HANDLE; return al.status(); }
    im.a = al.value();
    im.core = core_;  // from here the destructor of Image releases everything
    if (c.d.bind_image(c.dev, im.image, im.a.block->mem, im.a.offset) != VK_SUCCESS) return Status{Code::Internal, "vkBindImageMemory failed"};
    VkImageViewCreateInfo vi = sty<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
    vi.image = im.image; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = ci.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (c.d.create_view(c.dev, &vi, nullptr, &im.view) != VK_SUCCESS) return Status{Code::Internal, "vkCreateImageView failed"};
    Status st = c.begin_cmd();  // UNDEFINED -> GENERAL, once; the library keeps every image in GENERAL
    if (!st.ok()) return st;
    VkImageMemoryBarrier b = sty<VkImageMemoryBarrier>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER);
    b.srcAccessMask = 0; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im.image; b.subresourceRange = vi.subresourceRange;
    c.d.cmd_barrier(c.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    st = c.submit_and_wait();
    if (!st.ok()) return st;
    return img;
}

namespace {
// Transfers an image in bands of rows through the staging buffers.
struct ImageRef { VkImage image; std::uint32_t width, height, texel; };
Status image_transfer(DeviceCore& c, const ImageRef& im, void* host, bool up) {
    const std::uint64_t row = std::uint64_t{im.width} * im.texel, total = row * im.height;
    DeviceCore::Staging& s = up ? c.up : c.down;
    Status st = c.ensure_staging(s, up ? MemoryKind::Upload : MemoryKind::Readback, std::min<std::uint64_t>(total, kStagingChunk));
    if (!st.ok()) return st;
    const std::uint32_t rows_per = static_cast<std::uint32_t>(std::max<std::uint64_t>(1, std::min<std::uint64_t>(im.height, s.size / row)));
    if (row > s.size) return Status{Code::Unsupported, "image row larger than the staging buffer"};
    auto* p = static_cast<unsigned char*>(host);
    for (std::uint32_t y = 0; y < im.height; y += rows_per) {
        const std::uint32_t h = std::min(rows_per, im.height - y);
        const std::uint64_t bytes = row * h;
        if (up) { std::memcpy(s.a.block->map + s.a.offset, p + row * y, bytes); c.flush(s.a, 0, bytes); }
        st = c.begin_cmd();
        if (!st.ok()) return st;
        VkBufferImageCopy bc{};
        bc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bc.imageOffset = {0, static_cast<std::int32_t>(y), 0};
        bc.imageExtent = {im.width, h, 1};
        if (up) c.d.cmd_buf_to_image(c.cmd, s.buf, im.image, VK_IMAGE_LAYOUT_GENERAL, 1, &bc);
        else c.d.cmd_image_to_buf(c.cmd, im.image, VK_IMAGE_LAYOUT_GENERAL, s.buf, 1, &bc);
        st = c.submit_and_wait();
        if (!st.ok()) return st;
        if (!up) { c.invalidate(s.a, 0, bytes); std::memcpy(p + row * y, s.a.block->map + s.a.offset, bytes); }
    }
    return {};
}
}  // namespace

Status Device::upload_image(Image& dst, const void* src) {
    VKC_ENTRY();
    if (dst.impl_->core.get() != core_.get()) return Status{Code::InvalidArgument, "image belongs to another device"};
    std::lock_guard<std::mutex> lk(core_->mu);
    const Image::Impl& i = *dst.impl_;
    return image_transfer(*core_, {i.image, i.desc.width, i.desc.height, i.texel}, const_cast<void*>(src), true);
}

Status Device::download_image(const Image& src, void* dst) {
    VKC_ENTRY();
    if (src.impl_->core.get() != core_.get()) return Status{Code::InvalidArgument, "image belongs to another device"};
    std::lock_guard<std::mutex> lk(core_->mu);
    const Image::Impl& i = *src.impl_;
    return image_transfer(*core_, {i.image, i.desc.width, i.desc.height, i.texel}, dst, false);
}

Status Device::save_pipeline_cache() {
    std::lock_guard<std::mutex> lk(core_->mu);
    return core_->save_cache();
}
std::size_t Device::pipeline_cache_loaded_bytes() const { return core_->cache_loaded; }

// ---------------------------------------------------------------------------------------------
// Loads the device-level entry points and creates the command pool, fence and pipeline cache of a core whose
// VkDevice, queue family and caps are already set. Shared by Context::create_device and import_device.
template <class Note>
static Status init_core(DeviceCore& core_ref, ContextCore& cx, const std::string& cache_dir, const Note& note) {
    DeviceCore* core = &core_ref;
    const Capabilities& cap = core->caps;
    DevFns& d = core->d;
    auto L = [&](const char* n) { return cx.f.get_device_proc(core->dev, n); };
#define VKC_DLOAD(field, name) d.field = reinterpret_cast<PFN_##name>(L(#name))
    VKC_DLOAD(destroy_device, vkDestroyDevice); VKC_DLOAD(get_queue, vkGetDeviceQueue);
    VKC_DLOAD(create_buffer, vkCreateBuffer); VKC_DLOAD(destroy_buffer, vkDestroyBuffer);
    VKC_DLOAD(buffer_reqs, vkGetBufferMemoryRequirements); VKC_DLOAD(alloc_memory, vkAllocateMemory);
    VKC_DLOAD(free_memory, vkFreeMemory); VKC_DLOAD(bind_buffer, vkBindBufferMemory); VKC_DLOAD(map_memory, vkMapMemory);
    VKC_DLOAD(flush_ranges, vkFlushMappedMemoryRanges); VKC_DLOAD(invalidate_ranges, vkInvalidateMappedMemoryRanges);
    VKC_DLOAD(create_pool, vkCreateCommandPool); VKC_DLOAD(destroy_pool, vkDestroyCommandPool);
    VKC_DLOAD(alloc_cmd, vkAllocateCommandBuffers); VKC_DLOAD(begin_cmd, vkBeginCommandBuffer); VKC_DLOAD(end_cmd, vkEndCommandBuffer);
    VKC_DLOAD(reset_cmd, vkResetCommandBuffer); VKC_DLOAD(cmd_copy, vkCmdCopyBuffer); VKC_DLOAD(queue_submit, vkQueueSubmit);
    VKC_DLOAD(create_fence, vkCreateFence); VKC_DLOAD(destroy_fence, vkDestroyFence); VKC_DLOAD(wait_fences, vkWaitForFences);
    VKC_DLOAD(reset_fences, vkResetFences); VKC_DLOAD(buffer_address, vkGetBufferDeviceAddress); VKC_DLOAD(wait_idle, vkDeviceWaitIdle); VKC_DLOAD(queue_wait_idle, vkQueueWaitIdle);
    VKC_DLOAD(create_shader, vkCreateShaderModule); VKC_DLOAD(destroy_shader, vkDestroyShaderModule);
    VKC_DLOAD(create_dsl, vkCreateDescriptorSetLayout); VKC_DLOAD(destroy_dsl, vkDestroyDescriptorSetLayout);
    VKC_DLOAD(create_pl, vkCreatePipelineLayout); VKC_DLOAD(destroy_pl, vkDestroyPipelineLayout);
    VKC_DLOAD(create_pipelines, vkCreateComputePipelines); VKC_DLOAD(destroy_pipeline, vkDestroyPipeline);
    VKC_DLOAD(create_cache, vkCreatePipelineCache); VKC_DLOAD(get_cache_data, vkGetPipelineCacheData); VKC_DLOAD(destroy_cache, vkDestroyPipelineCache);
    VKC_DLOAD(create_dpool, vkCreateDescriptorPool); VKC_DLOAD(destroy_dpool, vkDestroyDescriptorPool); VKC_DLOAD(reset_dpool, vkResetDescriptorPool);
    VKC_DLOAD(alloc_sets, vkAllocateDescriptorSets); VKC_DLOAD(update_sets, vkUpdateDescriptorSets);
    VKC_DLOAD(cmd_bind_pipeline, vkCmdBindPipeline); VKC_DLOAD(cmd_bind_sets, vkCmdBindDescriptorSets); VKC_DLOAD(cmd_push, vkCmdPushConstants);
    VKC_DLOAD(cmd_dispatch, vkCmdDispatch); VKC_DLOAD(cmd_barrier, vkCmdPipelineBarrier);
    VKC_DLOAD(create_sem, vkCreateSemaphore); VKC_DLOAD(destroy_sem, vkDestroySemaphore); VKC_DLOAD(sem_value, vkGetSemaphoreCounterValue);
    VKC_DLOAD(wait_sems, vkWaitSemaphores); VKC_DLOAD(free_cmd, vkFreeCommandBuffers); VKC_DLOAD(cmd_fill, vkCmdFillBuffer);
    VKC_DLOAD(create_image, vkCreateImage); VKC_DLOAD(destroy_image, vkDestroyImage); VKC_DLOAD(image_reqs, vkGetImageMemoryRequirements);
    VKC_DLOAD(bind_image, vkBindImageMemory); VKC_DLOAD(create_view, vkCreateImageView); VKC_DLOAD(destroy_view, vkDestroyImageView);
    VKC_DLOAD(cmd_buf_to_image, vkCmdCopyBufferToImage); VKC_DLOAD(cmd_image_to_buf, vkCmdCopyImageToBuffer);
    // An imported device can sit under a Vulkan 1.1 instance with the KHR extensions enabled: the core 1.2
    // names then resolve to null, but the KHR ones work. Same entry points, same behaviour.
    if (!d.sem_value) d.sem_value = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(L("vkGetSemaphoreCounterValueKHR"));
    if (!d.wait_sems) d.wait_sems = reinterpret_cast<PFN_vkWaitSemaphores>(L("vkWaitSemaphoresKHR"));
    if (!d.buffer_address) d.buffer_address = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(L("vkGetBufferDeviceAddressKHR"));
#undef VKC_DLOAD
    d.get_queue(core->dev, core->family, core->queue_index, &core->queue);
    VkCommandPoolCreateInfo pi = sty<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = core->family;
    VkCommandBufferAllocateInfo ci = sty<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    VkFenceCreateInfo fi = sty<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    if (d.create_pool(core->dev, &pi, nullptr, &core->pool) != VK_SUCCESS) return Status{Code::Internal, "vkCreateCommandPool failed"};
    ci.commandPool = core->pool;
    ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ci.commandBufferCount = 1;
    if (d.alloc_cmd(core->dev, &ci, &core->cmd) != VK_SUCCESS) return Status{Code::Internal, "vkAllocateCommandBuffers failed"};
    if (d.create_fence(core->dev, &fi, nullptr, &core->fence) != VK_SUCCESS) return Status{Code::Internal, "vkCreateFence failed"};

    // Pipeline cache: file named after the device identity; the Vulkan header is validated before use.
    if (cache_dir != "-") {
        std::filesystem::path dir;
        if (!cache_dir.empty()) dir = cache_dir;
        else if (const char* e = std::getenv("VKC_CACHE_DIR"); e && *e) dir = e;
        else if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) dir = std::filesystem::path(x) / "vk_compute";
        else if (const char* h = std::getenv("HOME"); h && *h) dir = std::filesystem::path(h) / ".cache" / "vk_compute";
        if (!dir.empty()) {
            char name[96];
            std::snprintf(name, sizeof name, "%04x-%04x-", cap.vendor_id, cap.device_id);
            std::string fn = name;
            for (int i = 0; i < 16; ++i) { std::snprintf(name, sizeof name, "%02x", cap.pipeline_cache_uuid[i]); fn += name; }
            core->cache_file = dir / (fn + ".cache");
        }
    }
    std::vector<char> blob;
    if (!core->cache_file.empty()) {
        std::ifstream f(core->cache_file, std::ios::binary);
        if (f) blob.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        // VkPipelineCacheHeaderVersionOne: u32 size, u32 version(1), u32 vendor, u32 device, u8[16] uuid
        bool ok = blob.size() >= 32;
        if (ok) {
            std::uint32_t h[4];
            std::memcpy(h, blob.data(), 16);
            ok = h[0] >= 32 && h[0] <= blob.size() && h[1] == 1 && h[2] == cap.vendor_id && h[3] == cap.device_id &&
                 std::memcmp(blob.data() + 16, cap.pipeline_cache_uuid, 16) == 0;
        }
        if (!ok) blob.clear();
    }
    VkPipelineCacheCreateInfo pci = sty<VkPipelineCacheCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
    pci.initialDataSize = blob.size();
    pci.pInitialData = blob.empty() ? nullptr : blob.data();
    if (d.create_cache(core->dev, &pci, nullptr, &core->pcache) != VK_SUCCESS) {
        core->pcache = VK_NULL_HANDLE;
        blob.clear();
        note("no_pipeline_cache", Severity::Warning, "could not create a pipeline cache; pipelines compile from scratch every time");
    }
    core->cache_loaded = blob.size();

    return Status{};
}

// ---------------------------------------------------------------------------------------------
Result<std::unique_ptr<Device>> Context::create_device(const DeviceRequirements& req, std::vector<Advisory>* advisories) {
    auto note = [&](const char* code, Severity sev, std::string text, std::vector<std::pair<std::string, double>> data = {}) {
        if (advisories) advisories->push_back({code, sev, std::move(text), std::move(data)});
    };
    ContextCore& cx = *impl_;
    int forced = req.force_index;
    if (const char* e = std::getenv("VKC_DEVICE"); e && *e && forced < 0) forced = std::atoi(e);
    if (forced >= static_cast<int>(cx.caps.size())) return Status{Code::InvalidArgument, "device index out of range"};

    int best = -1;
    double best_score = -1;
    for (const Capabilities& c : cx.caps) {
        if (forced >= 0 && static_cast<int>(c.index) != forced) continue;
        const char* why = nullptr;
        if (c.api_version < VK_API_VERSION_1_2) why = "Vulkan API below 1.2";
        else if (req.need_fp64 && !c.fp64) why = "no double precision (shaderFloat64)";
        else if (req.need_int64 && !c.int64) why = "no 64-bit integers (shaderInt64)";
        else if (req.need_timeline_semaphore && !c.timeline_semaphore) why = "no timeline semaphores";
        else if (req.want_strict_float && !(c.float_controls.rounding_rte64 && c.float_controls.signed_zero_inf_nan64)) why = "no strict fp64 float controls (RTE, signed zero/inf/nan)";
        else if (c.device_local_bytes < req.min_device_local_bytes) why = "device-local memory below the requested minimum";
        else if (c.compute_queues == 0) why = "no compute queue";
        if (why) { note("device_excluded", Severity::Info, c.name + " excluded: " + why, {{"index", double(c.index)}}); continue; }
        double score = static_cast<double>(c.device_local_bytes) / (1ull << 40);  // tie-breaker: memory
        if (req.prefer_discrete && c.kind == DeviceKind::Discrete) score += 1000;
        if (c.fp64) score += 100;
        if (c.kind == DeviceKind::Cpu) score -= 500;
        if (score > best_score) { best_score = score; best = static_cast<int>(c.index); }
    }
    if (best < 0) {
        note("no_eligible_device", Severity::Limit, "no device meets the requirements");
        return Status{Code::Unsupported, "no device meets the requirements"};
    }
    const Capabilities& cap = cx.caps[best];
    VkPhysicalDevice pd = cx.pds[best];

    // queue family: prefer compute-only (does not compete with graphics), else any compute
    std::uint32_t fam = ~0u;
    for (std::uint32_t i = 0; i < cap.queue_families.size(); ++i)
        if (cap.queue_families[i].compute && !cap.queue_families[i].graphics) { fam = i; break; }
    if (fam == ~0u)
        for (std::uint32_t i = 0; i < cap.queue_families.size(); ++i)
            if (cap.queue_families[i].compute) { fam = i; break; }

    auto core = std::make_shared<DeviceCore>();
    core->ctx = impl_;
    core->caps = cap;
    core->pd = pd;
    core->family = fam;
    core->bda = cap.buffer_device_address;
    core->blocks.resize(cap.memory_types.size());

    VkPhysicalDeviceFeatures2 f2 = sty<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    VkPhysicalDeviceVulkan11Features f11 = sty<VkPhysicalDeviceVulkan11Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    VkPhysicalDeviceVulkan12Features f12 = sty<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    f2.pNext = &f11;
    f11.pNext = &f12;
    f2.features.shaderFloat64 = cap.fp64;
    f2.features.shaderInt64 = cap.int64;
    f2.features.shaderInt16 = cap.int16;
    f11.storageBuffer16BitAccess = cap.storage_16bit;
    f12.timelineSemaphore = cap.timeline_semaphore;
    f12.bufferDeviceAddress = cap.buffer_device_address;
    f12.shaderFloat16 = cap.fp16;
    f12.shaderInt8 = cap.int8;
    f12.storageBuffer8BitAccess = cap.storage_8bit;
    std::vector<const char*> exts;
    if (cap.memory_budget) exts.push_back("VK_EXT_memory_budget");
    const bool has_khr_gp = std::binary_search(cap.extensions.begin(), cap.extensions.end(), std::string("VK_KHR_global_priority"));
    const bool want_gp = req.queue_priority != QueuePriority::Normal && cap.global_priority;
    if (req.queue_priority != QueuePriority::Normal && !cap.global_priority)
        note("queue_priority_unavailable", Severity::Warning, "the device has no VK_KHR_global_priority: the queue runs at the default priority");

    const float prio = 1.0f;
    // Try the requested global priority first, then one step lower, then the default (step 2 = no extension).
    const VkQueueGlobalPriority ladder[2] = {VK_QUEUE_GLOBAL_PRIORITY_REALTIME, VK_QUEUE_GLOBAL_PRIORITY_HIGH};
    VkResult r = VK_ERROR_INITIALIZATION_FAILED;
    QueuePriority got = QueuePriority::Normal;
    for (int step = want_gp ? (req.queue_priority == QueuePriority::Realtime ? 0 : 1) : 2; step <= 2; ++step) {
        const bool use_gp = step < 2;
        VkDeviceQueueGlobalPriorityCreateInfo gp = sty<VkDeviceQueueGlobalPriorityCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
        if (use_gp) gp.globalPriority = ladder[step];
        VkDeviceQueueCreateInfo qi = sty<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        qi.pNext = use_gp ? &gp : nullptr;
        qi.queueFamilyIndex = fam;
        qi.queueCount = 1;
        qi.pQueuePriorities = &prio;
        std::vector<const char*> e = exts;
        if (use_gp) e.push_back(has_khr_gp ? "VK_KHR_global_priority" : "VK_EXT_global_priority");
        VkDeviceCreateInfo di = sty<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        di.pNext = &f2;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = static_cast<std::uint32_t>(e.size());
        di.ppEnabledExtensionNames = e.data();
        r = cx.f.create_device(pd, &di, nullptr, &core->dev);
        if (r == VK_SUCCESS) { got = step == 0 ? QueuePriority::Realtime : step == 1 ? QueuePriority::High : QueuePriority::Normal; break; }
        core->dev = VK_NULL_HANDLE;
        if (r != VK_ERROR_NOT_PERMITTED_KHR) break;  // only a refused priority is worth retrying
    }
    if (r != VK_SUCCESS)
        return Status{r == VK_ERROR_OUT_OF_DEVICE_MEMORY ? Code::OutOfMemory : Code::Unavailable, "vkCreateDevice failed (VkResult " + std::to_string(static_cast<int>(r)) + ")"};
    core->queue_priority = got;
    if (want_gp && got != req.queue_priority)
        note("queue_priority_reduced", Severity::Warning, "global queue priority reduced below the requested level (privileges missing?)",
             {{"requested", double(static_cast<int>(req.queue_priority))}, {"obtained", double(static_cast<int>(got))}});
    if (Status st = init_core(*core, cx, req.cache_dir, note); !st.ok()) return st;
    note("device_selected", Severity::Info, "selected " + cap.name, {{"index", double(cap.index)}});
    if (!cap.fp64) note("no_fp64", Severity::Warning, cap.name + " has no double precision: fp64 kernels are unavailable on it");
    if (!(cap.float_controls.rounding_rte64 && cap.float_controls.signed_zero_inf_nan64))
        note("no_strict_float", Severity::Info, "strict fp64 float controls are not fully available; bit-reproducibility across devices is not guaranteed");
    if (cap.unified_memory) note("unified_memory", Severity::Info, "host-visible device-local memory: uploads and downloads need no staging copy");
    if (cap.kind == DeviceKind::Cpu) note("software_device", Severity::Warning, "software Vulkan device: expect low throughput");

    std::unique_ptr<Device> dev(new Device());
    dev->core_ = std::move(core);
    return dev;
}

Result<std::unique_ptr<Device>> import_device(const ExternalDevice& ext, std::vector<Advisory>* advisories) {
    auto note = [&](const char* code, Severity sev, std::string text, std::vector<std::pair<std::string, double>> data = {}) {
        if (advisories) advisories->push_back({code, sev, std::move(text), std::move(data)});
    };
    if (!ext.get_instance_proc_addr || !ext.instance || !ext.physical_device || !ext.device)
        return Status{Code::InvalidArgument, "import_device: a handle is null"};
    if (!ext.timeline_semaphore) return Status{Code::Unsupported, "import_device: the host device must enable timeline semaphores"};
    auto cx = std::make_shared<ContextCore>();
    cx->owns_instance = false;
    cx->instance = static_cast<VkInstance>(ext.instance);
    cx->f.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(ext.get_instance_proc_addr);
    if (Status st = cx->load_instance_fns(); !st.ok()) return st;
    VkPhysicalDevice pd = static_cast<VkPhysicalDevice>(ext.physical_device);
    cx->pds = {pd};
    cx->fill(pd, 0);
    Capabilities cap = cx->caps.at(0);
    if (cap.api_version < VK_API_VERSION_1_2) return Status{Code::Unsupported, "import_device: the device is below Vulkan 1.2"};
    if (ext.queue_family >= cap.queue_families.size() || !cap.queue_families[ext.queue_family].compute)
        return Status{Code::InvalidArgument, "import_device: queue_family is out of range or has no compute support"};
    if (ext.queue_index >= cap.queue_families[ext.queue_family].count)
        return Status{Code::InvalidArgument, "import_device: queue_index is out of range for the family"};
    // Report only what the host really enabled.
    auto clamp = [&](bool& have, bool enabled, const char* what) {
        if (have && !enabled) note("import_feature_not_enabled", Severity::Info, std::string("the host did not enable ") + what + ": treated as unavailable");
        have = have && enabled;
    };
    clamp(cap.fp64, ext.fp64, "shaderFloat64"); clamp(cap.int64, ext.int64, "shaderInt64");
    clamp(cap.fp16, ext.fp16, "shaderFloat16"); clamp(cap.int16, ext.int16, "shaderInt16"); clamp(cap.int8, ext.int8, "shaderInt8");
    clamp(cap.storage_16bit, ext.storage_16bit, "storageBuffer16BitAccess"); clamp(cap.storage_8bit, ext.storage_8bit, "storageBuffer8BitAccess");
    clamp(cap.buffer_device_address, ext.buffer_device_address, "bufferDeviceAddress");
    clamp(cap.memory_budget, ext.memory_budget, "VK_EXT_memory_budget");
    cap.timeline_semaphore = true;
    cx->caps[0] = cap;

    auto core = std::make_shared<DeviceCore>();
    core->ctx = cx;
    core->caps = cap;
    core->pd = pd;
    core->dev = static_cast<VkDevice>(ext.device);
    core->owns_device = false;
    core->family = ext.queue_family;
    core->queue_index = ext.queue_index;
    core->bda = cap.buffer_device_address;
    core->blocks.resize(cap.memory_types.size());
    core->queue_priority = QueuePriority::Normal;
    if (Status st = init_core(*core, *cx, ext.cache_dir, note); !st.ok()) return st;
    note("device_imported", Severity::Info, "adopted a host-owned device: " + cap.name, {{"queue_family", double(ext.queue_family)}, {"queue_index", double(ext.queue_index)}});
    std::unique_ptr<Device> dev(new Device());
    dev->core_ = std::move(core);
    return dev;
}

}  // namespace vkc
