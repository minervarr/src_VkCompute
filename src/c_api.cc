// SPDX-License-Identifier: AGPL-3.0-only
// C ABI over the C++ API. No exception crosses it: every entry point catches everything.
#include <cstring>
#include <memory>
#include <type_traits>
#include <string>
#include <vector>

#include "vkc/blocks.hh"
#include "vkc/context.hh"
#include "vkc/realtime.hh"
#include "vkc/vkc.h"

namespace {
thread_local std::string g_error;
using namespace vkc;

vkc_status conv(const Status& s) {
    if (s.ok()) return VKC_OK;
    g_error = s.message;
    switch (s.code) {
        case Code::Unavailable: return VKC_UNAVAILABLE;
        case Code::Unsupported: return VKC_UNSUPPORTED;
        case Code::InvalidArgument: return VKC_INVALID_ARGUMENT;
        case Code::OutOfMemory: return VKC_OUT_OF_MEMORY;
        case Code::DeviceLost: return VKC_DEVICE_LOST;
        case Code::Timeout: return VKC_TIMEOUT;
        case Code::ShaderError: return VKC_SHADER_ERROR;
        default: return VKC_INTERNAL;
    }
}
vkc_status bad(const char* why) { g_error = why; return VKC_INVALID_ARGUMENT; }

template <class F> vkc_status guard(F&& f) noexcept {
    try { return f(); }
    catch (const std::exception& e) { g_error = e.what(); return VKC_INTERNAL; }
    catch (...) { g_error = "unknown exception"; return VKC_INTERNAL; }
}
}  // namespace

struct vkc_context { std::unique_ptr<Context> c; };
struct vkc_device { std::unique_ptr<Device> d; };
struct vkc_buffer { std::unique_ptr<Buffer> b; };
struct vkc_kernel { std::unique_ptr<Kernel> k; };
struct vkc_scan { std::unique_ptr<blocks::Scan> s; };
struct vkc_reduce { std::unique_ptr<blocks::Reduce> r; };
struct vkc_histogram { std::unique_ptr<blocks::Histogram> h; };
struct vkc_fft { std::unique_ptr<blocks::Fft> f; };
struct vkc_convolver { std::unique_ptr<blocks::Convolver> c; };
struct vkc_realtime {
    std::unique_ptr<Graph> graph;
    std::unique_ptr<CompiledGraph> compiled;
    std::unique_ptr<Realtime> rt;
    NodeId node = 0;
    std::vector<unsigned char> push;
};

extern "C" {

const char* vkc_last_error(void) { return g_error.c_str(); }

vkc_status vkc_context_create(vkc_context** out) {
    return guard([&] {
        if (!out) return bad("out is NULL");
        auto r = Context::create();
        if (!r.ok()) return conv(r.status());
        *out = new vkc_context{std::move(r.value())};
        return VKC_OK;
    });
}
void vkc_context_destroy(vkc_context* c) { delete c; }
uint32_t vkc_device_count(const vkc_context* c) { try { return c ? static_cast<uint32_t>(c->c->enumerate().size()) : 0; } catch (...) { return 0; } }

vkc_status vkc_device_name(const vkc_context* c, uint32_t index, char* name, size_t cap, int* has_fp64) {
    return guard([&] {
        if (!c || !name || cap == 0) return bad("bad arguments");
        const auto caps = c->c->enumerate();
        if (index >= caps.size()) return bad("device index out of range");
        std::strncpy(name, caps[index].name.c_str(), cap - 1);
        name[cap - 1] = 0;
        if (has_fp64) *has_fp64 = caps[index].fp64 ? 1 : 0;
        return VKC_OK;
    });
}

vkc_status vkc_device_create(vkc_context* c, const vkc_device_options* opt, vkc_device** out) {
    return guard([&] {
        if (!c || !out) return bad("NULL argument");
        DeviceRequirements req;
        if (opt) {
            req.force_index = opt->index;
            req.need_fp64 = opt->need_fp64 != 0;
            if (opt->cache_dir) req.cache_dir = opt->cache_dir;
        }
        auto r = c->c->create_device(req);
        if (!r.ok()) return conv(r.status());
        *out = new vkc_device{std::move(r.value())};
        return VKC_OK;
    });
}
void vkc_device_destroy(vkc_device* d) { delete d; }

vkc_status vkc_buffer_create(vkc_device* d, size_t bytes, vkc_memory kind, vkc_buffer** out) {
    return guard([&] {
        if (!d || !out) return bad("NULL argument");
        BufferDesc bd;
        bd.size = bytes;
        bd.memory = static_cast<MemoryKind>(kind);
        auto r = d->d->create_buffer(bd);
        if (!r.ok()) return conv(r.status());
        *out = new vkc_buffer{std::move(r.value())};
        return VKC_OK;
    });
}
void vkc_buffer_destroy(vkc_buffer* b) { delete b; }
size_t vkc_buffer_size(const vkc_buffer* b) { return b ? b->b->size() : 0; }
vkc_status vkc_buffer_upload(vkc_device* d, vkc_buffer* b, const void* src, size_t bytes, size_t off) {
    return guard([&] { return d && b ? conv(d->d->upload(*b->b, src, bytes, off)) : bad("NULL argument"); });
}
vkc_status vkc_buffer_download(vkc_device* d, const vkc_buffer* b, void* dst, size_t bytes, size_t off) {
    return guard([&] { return d && b ? conv(d->d->download(*b->b, dst, bytes, off)) : bad("NULL argument"); });
}

vkc_status vkc_kernel_create(vkc_device* d, const uint32_t* words, size_t count, uint32_t nbuf, uint32_t push, const uint32_t local[3], vkc_kernel** out) {
    return guard([&] {
        if (!d || !words || !count || !out) return bad("bad arguments");
        KernelSet set{"c_kernel", {}};
        KernelVariant v;
        v.name = "v";
        v.code = {words, count};
        v.storage_buffers = nbuf;
        v.push_constant_bytes = push;
        if (local) for (int i = 0; i < 3; ++i) v.local_size[i] = local[i];
        set.variants.push_back(v);
        auto r = d->d->create_kernel(set);
        if (!r.ok()) return conv(r.status());
        *out = new vkc_kernel{std::move(r.value())};
        return VKC_OK;
    });
}
void vkc_kernel_destroy(vkc_kernel* k) { delete k; }

vkc_status vkc_run(vkc_device* d, vkc_kernel* k, const uint32_t g[3], vkc_buffer* const* bufs, uint32_t n, const void* push, size_t pb) {
    return guard([&] {
        if (!d || !k || !g || (n && !bufs)) return bad("bad arguments");
        std::vector<const Buffer*> v;
        for (uint32_t i = 0; i < n; ++i) { if (!bufs[i]) return bad("NULL buffer"); v.push_back(bufs[i]->b.get()); }
        return conv(d->d->run(*k->k, {g[0], g[1], g[2]}, v, push, pb));
    });
}

vkc_status vkc_scan_create(vkc_device* d, vkc_scan_kind kind, const vkc_buffer* in, vkc_buffer* out, size_t max_n, vkc_scan** s) {
    return guard([&] {
        if (!d || !in || !out || !s) return bad("NULL argument");
        auto r = blocks::Scan::create(*d->d, kind == VKC_SCAN_SUM_U32 ? blocks::ScanKind::SumU32 : blocks::ScanKind::AffineF64, *in->b, *out->b, max_n);
        if (!r.ok()) return conv(r.status());
        *s = new vkc_scan{std::move(r.value())};
        return VKC_OK;
    });
}
vkc_status vkc_scan_run(vkc_scan* s, size_t n) { return guard([&] { return s ? conv(s->s->run(n)) : bad("NULL argument"); }); }
void vkc_scan_destroy(vkc_scan* s) { delete s; }

vkc_status vkc_reduce_create(vkc_device* d, vkc_scan_kind kind, const vkc_buffer* in, size_t max_n, vkc_reduce** rr) {
    return guard([&] {
        if (!d || !in || !rr) return bad("NULL argument");
        auto r = blocks::Reduce::create(*d->d, kind == VKC_SCAN_SUM_U32 ? blocks::ScanKind::SumU32 : blocks::ScanKind::AffineF64, *in->b, max_n);
        if (!r.ok()) return conv(r.status());
        *rr = new vkc_reduce{std::move(r.value())};
        return VKC_OK;
    });
}
vkc_status vkc_reduce_run(vkc_reduce* r, size_t n, void* result) { return guard([&] { return r && result ? conv(r->r->run(n, result)) : bad("NULL argument"); }); }
void vkc_reduce_destroy(vkc_reduce* r) { delete r; }

vkc_status vkc_histogram_create(vkc_device* d, const vkc_buffer* values, vkc_buffer* counts, size_t max_n, uint32_t bins, vkc_histogram** h) {
    return guard([&] {
        if (!d || !values || !counts || !h) return bad("NULL argument");
        auto r = blocks::Histogram::create(*d->d, *values->b, *counts->b, max_n, bins);
        if (!r.ok()) return conv(r.status());
        *h = new vkc_histogram{std::move(r.value())};
        return VKC_OK;
    });
}
vkc_status vkc_histogram_run(vkc_histogram* h, size_t n, uint32_t shift) { return guard([&] { return h ? conv(h->h->run(n, shift)) : bad("NULL argument"); }); }
void vkc_histogram_destroy(vkc_histogram* h) { delete h; }

vkc_status vkc_fft_create(vkc_device* d, int dbl, size_t n, size_t batch, const vkc_buffer* in, vkc_buffer* out, int inverse, vkc_fft** f) {
    return guard([&] {
        if (!d || !in || !out || !f) return bad("NULL argument");
        auto r = blocks::Fft::create(*d->d, dbl ? blocks::FftPrecision::F64 : blocks::FftPrecision::F32, n, batch, *in->b, *out->b, inverse != 0);
        if (!r.ok()) return conv(r.status());
        *f = new vkc_fft{std::move(r.value())};
        return VKC_OK;
    });
}
vkc_status vkc_fft_run(vkc_fft* f) { return guard([&] { return f ? conv(f->f->run()) : bad("NULL argument"); }); }
void vkc_fft_destroy(vkc_fft* f) { delete f; }

vkc_status vkc_convolver_create(vkc_device* d, int dbl, const vkc_buffer* h, size_t m, const vkc_buffer* x, vkc_buffer* y, size_t max_lx, vkc_convolver** c) {
    return guard([&] {
        if (!d || !h || !x || !y || !c) return bad("NULL argument");
        auto r = blocks::Convolver::create(*d->d, dbl ? blocks::FftPrecision::F64 : blocks::FftPrecision::F32, *h->b, m, *x->b, *y->b, max_lx);
        if (!r.ok()) return conv(r.status());
        *c = new vkc_convolver{std::move(r.value())};
        return VKC_OK;
    });
}
vkc_status vkc_convolver_run(vkc_convolver* c, size_t lx) { return guard([&] { return c ? conv(c->c->run(lx)) : bad("NULL argument"); }); }
void vkc_convolver_destroy(vkc_convolver* c) { delete c; }

vkc_status vkc_realtime_create(vkc_device* d, vkc_kernel* k, const uint32_t g[3], vkc_buffer* const* bufs, uint32_t n, size_t push_bytes,
                               vkc_buffer* output, size_t period_bytes, size_t ring_periods, vkc_prepare_fn prepare, void* user, vkc_realtime** out) {
    return guard([&] {
        if (!d || !k || !g || !output || !out || (n && !bufs)) return bad("bad arguments");
        auto rt = std::make_unique<vkc_realtime>();
        std::vector<BufferUse> uses;
        for (uint32_t i = 0; i < n; ++i) { if (!bufs[i]) return bad("NULL buffer"); uses.push_back({bufs[i]->b.get(), bufs[i]->b.get() == output->b.get() ? Access::Write : Access::ReadWrite}); }
        rt->push.assign(push_bytes, 0);
        rt->graph = std::make_unique<Graph>();
        rt->node = rt->graph->dispatch(*k->k, {g[0], g[1], g[2]}, uses, push_bytes ? rt->push.data() : nullptr, push_bytes);
        auto cg = d->d->compile(*rt->graph);
        if (!cg.ok()) return conv(cg.status());
        rt->compiled = std::move(cg.value());
        RealtimeConfig cfg;
        cfg.graph = rt->compiled.get(); cfg.output = output->b.get(); cfg.period_bytes = period_bytes; cfg.ring_periods = ring_periods;
        vkc_realtime* self = rt.get();
        if (prepare) cfg.prepare = [self, prepare, user](std::uint64_t period) {
            prepare(user, period, self->push.empty() ? nullptr : self->push.data(), self->push.size());
            if (!self->push.empty()) self->compiled->set_push(self->node, self->push.data(), self->push.size());
        };
        auto r = Realtime::create(*d->d, cfg);
        if (!r.ok()) return conv(r.status());
        rt->rt = std::move(r.value());
        *out = rt.release();
        return VKC_OK;
    });
}
vkc_status vkc_realtime_start(vkc_realtime* r) { return guard([&] { return r ? conv(r->rt->start()) : bad("NULL argument"); }); }
void vkc_realtime_stop(vkc_realtime* r) { if (r) r->rt->stop(); }
int vkc_realtime_pop(vkc_realtime* r, void* dst) { return r && r->rt->pop(dst) ? 1 : 0; }
void vkc_realtime_stats_get(const vkc_realtime* r, vkc_realtime_stats* out) {
    if (!r || !out) return;
    const RealtimeStats s = r->rt->stats();
    *out = {s.produced, s.consumed, s.underruns, s.p50_us, s.p99_us, s.max_us, s.mean_us};
}
void vkc_realtime_destroy(vkc_realtime* r) { delete r; }

}  // extern "C"
