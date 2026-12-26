// SPDX-License-Identifier: AGPL-3.0-only
// L2 blocks: Scan (three passes), Reduce, Histogram, as compiled graphs over the embedded kernels.
#include "vkc/blocks.hh"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "vkc/embedded.hh"
#include "twiddle.hh"

namespace vkc::blocks {
namespace {

constexpr std::uint32_t kThreads = 256;
std::uint32_t items_of(ScanKind k) { return k == ScanKind::SumU32 ? 8u : 2u; }

std::unique_ptr<Buffer> scratch(Device& dev, std::size_t bytes, Status* st) {
    BufferDesc d;
    d.size = std::max<std::size_t>(bytes, 16);
    auto b = dev.create_buffer(d);
    if (!b.ok()) { *st = b.status(); return nullptr; }
    return std::move(b.value());
}

Result<std::unique_ptr<Kernel>> kernel(Device& dev, const char* name, Spirv code, std::uint32_t buffers, std::uint32_t push, bool fp64,
                                       std::vector<Advisory>* adv, const std::vector<SpecConstant>& spec = {}) {
    KernelSet set{name, {}};
    KernelVariant v;
    v.name = "v";
    v.code = code;
    v.storage_buffers = buffers;
    v.push_constant_bytes = push;
    v.local_size[0] = kThreads;
    v.needs.fp64 = fp64;
    set.variants.push_back(v);
    KernelOptions o;
    o.spec = spec;
    return dev.create_kernel(set, o, adv);
}

}  // namespace

std::size_t element_bytes(ScanKind kind) { return kind == ScanKind::SumU32 ? 4 : 48; }

// ---------------------------------------------------------------- Scan
struct Scan::Impl {
    Device* dev = nullptr;
    ScanKind kind = ScanKind::SumU32;
    std::size_t max_n = 0;
    std::uint32_t block = 0;
    std::unique_ptr<Kernel> k0, k1, k2;
    std::unique_ptr<Buffer> partial, scanned;
    std::unique_ptr<CompiledGraph> graph;
    NodeId n0 = 0, n1 = 0, n2 = 0;
    std::unique_ptr<Stream> stream;

    Status prepare(std::size_t n) {
        if (n == 0 || n > max_n) return Status{Code::InvalidArgument, "n must be in 1..max_n"};
        const std::uint32_t nb = static_cast<std::uint32_t>((n + block - 1) / block), nn = static_cast<std::uint32_t>(n);
        Status st;
        if (!(st = graph->set_push(n0, &nn, 4)).ok() || !(st = graph->set_push(n1, &nb, 4)).ok() || !(st = graph->set_push(n2, &nn, 4)).ok()) return st;
        if (!(st = graph->set_groups(n0, {nb, 1, 1})).ok() || !(st = graph->set_groups(n2, {nb, 1, 1})).ok()) return st;
        return {};
    }
};

Scan::Scan() : impl_(std::make_unique<Impl>()) {}
Scan::~Scan() = default;
std::size_t Scan::block_elements() const { return impl_->block; }

Result<std::unique_ptr<Scan>> Scan::create(Device& dev, ScanKind kind, const Buffer& in, Buffer& out, std::size_t max_n, std::vector<Advisory>* adv) {
    if (max_n == 0) return Status{Code::InvalidArgument, "max_n is 0"};
    std::unique_ptr<Scan> s(new Scan());
    Impl& im = *s->impl_;
    im.dev = &dev; im.kind = kind; im.max_n = max_n;
    im.block = kThreads * items_of(kind);
    const bool f64 = kind == ScanKind::AffineF64;
    auto mk = [&](int pass) {
        static Spirv (*const u32[3])() noexcept = {embedded::scan_u32_p0, embedded::scan_u32_p1, embedded::scan_u32_p2};
        static Spirv (*const aff[3])() noexcept = {embedded::scan_aff_p0, embedded::scan_aff_p1, embedded::scan_aff_p2};
        return kernel(dev, "scan", (f64 ? aff : u32)[pass](), pass == 2 ? 3 : 2, 4, f64, adv);
    };
    auto r0 = mk(0), r1 = mk(1), r2 = mk(2);
    if (!r0.ok()) return r0.status();
    if (!r1.ok()) return r1.status();
    if (!r2.ok()) return r2.status();
    im.k0 = std::move(r0.value()); im.k1 = std::move(r1.value()); im.k2 = std::move(r2.value());
    const std::size_t nb = (max_n + im.block - 1) / im.block, eb = element_bytes(kind);
    Status st;
    im.partial = scratch(dev, nb * eb, &st);
    if (!st.ok()) return st;
    im.scanned = scratch(dev, nb * eb, &st);
    if (!st.ok()) return st;
    Graph g;
    const std::uint32_t nn = static_cast<std::uint32_t>(max_n), nbn = static_cast<std::uint32_t>(nb);
    im.n0 = g.dispatch(*im.k0, {nbn, 1, 1}, {{&in, Access::Read}, {im.partial.get(), Access::Write}}, &nn, 4);
    im.n1 = g.dispatch(*im.k1, {1, 1, 1}, {{im.partial.get(), Access::Read}, {im.scanned.get(), Access::Write}}, &nbn, 4);
    im.n2 = g.dispatch(*im.k2, {nbn, 1, 1}, {{&in, Access::Read}, {im.scanned.get(), Access::Read}, {&out, Access::Write}}, &nn, 4);
    auto cg = dev.compile(g);
    if (!cg.ok()) return cg.status();
    im.graph = std::move(cg.value());
    auto stream = dev.create_stream();
    if (!stream.ok()) return stream.status();
    im.stream = std::move(stream.value());
    return s;
}

Status Scan::run(std::size_t n) {
    Status st = impl_->prepare(n);
    if (!st.ok()) return st;
    auto t = impl_->stream->submit(*impl_->graph);
    if (!t.ok()) return t.status();
    return impl_->stream->wait(t.value());
}

Result<Ticket> Scan::submit(Stream& stream, std::size_t n, const std::vector<Ticket>& wait) {
    Status st = impl_->prepare(n);
    if (!st.ok()) return st;
    return stream.submit(*impl_->graph, wait);
}

// ---------------------------------------------------------------- Reduce
struct Reduce::Impl {
    Device* dev = nullptr;
    ScanKind kind = ScanKind::SumU32;
    std::size_t max_n = 0, eb = 0;
    std::uint32_t block = 0;
    std::unique_ptr<Kernel> k0, k1;
    std::unique_ptr<Buffer> partial, scanned;
    std::unique_ptr<CompiledGraph> graph;
    NodeId n0 = 0, n1 = 0;
    std::unique_ptr<Stream> stream;
};

Reduce::Reduce() : impl_(std::make_unique<Impl>()) {}
Reduce::~Reduce() = default;

Result<std::unique_ptr<Reduce>> Reduce::create(Device& dev, ScanKind kind, const Buffer& in, std::size_t max_n, std::vector<Advisory>* adv) {
    if (max_n == 0) return Status{Code::InvalidArgument, "max_n is 0"};
    std::unique_ptr<Reduce> r(new Reduce());
    Impl& im = *r->impl_;
    im.dev = &dev; im.kind = kind; im.max_n = max_n; im.eb = element_bytes(kind);
    im.block = kThreads * items_of(kind);
    const bool f64 = kind == ScanKind::AffineF64;
    auto a = kernel(dev, "reduce0", f64 ? embedded::scan_aff_p0() : embedded::scan_u32_p0(), 2, 4, f64, adv);
    auto b = kernel(dev, "reduce1", f64 ? embedded::scan_aff_p1() : embedded::scan_u32_p1(), 2, 4, f64, adv);
    if (!a.ok()) return a.status();
    if (!b.ok()) return b.status();
    im.k0 = std::move(a.value()); im.k1 = std::move(b.value());
    const std::size_t nb = (max_n + im.block - 1) / im.block;
    Status st;
    im.partial = scratch(dev, nb * im.eb, &st);
    if (!st.ok()) return st;
    im.scanned = scratch(dev, nb * im.eb, &st);
    if (!st.ok()) return st;
    Graph g;
    const std::uint32_t nn = static_cast<std::uint32_t>(max_n), nbn = static_cast<std::uint32_t>(nb);
    im.n0 = g.dispatch(*im.k0, {nbn, 1, 1}, {{&in, Access::Read}, {im.partial.get(), Access::Write}}, &nn, 4);
    im.n1 = g.dispatch(*im.k1, {1, 1, 1}, {{im.partial.get(), Access::Read}, {im.scanned.get(), Access::Write}}, &nbn, 4);
    auto cg = dev.compile(g);
    if (!cg.ok()) return cg.status();
    im.graph = std::move(cg.value());
    auto stream = dev.create_stream();
    if (!stream.ok()) return stream.status();
    im.stream = std::move(stream.value());
    return r;
}

Status Reduce::run(std::size_t n, void* result) {
    Impl& im = *impl_;
    if (n == 0 || n > im.max_n) return Status{Code::InvalidArgument, "n must be in 1..max_n"};
    const std::uint32_t nb = static_cast<std::uint32_t>((n + im.block - 1) / im.block), nn = static_cast<std::uint32_t>(n);
    Status st;
    if (!(st = im.graph->set_push(im.n0, &nn, 4)).ok() || !(st = im.graph->set_push(im.n1, &nb, 4)).ok()) return st;
    if (!(st = im.graph->set_groups(im.n0, {nb, 1, 1})).ok()) return st;
    auto t = im.stream->submit(*im.graph);
    if (!t.ok()) return t.status();
    if (!(st = im.stream->wait(t.value())).ok()) return st;
    return im.dev->download(*im.scanned, result, im.eb, (nb - 1) * im.eb);
}

// ---------------------------------------------------------------- Histogram
struct Histogram::Impl {
    std::unique_ptr<Kernel> k;
    std::unique_ptr<CompiledGraph> graph;
    NodeId nclear = 0, nhist = 0;
    std::unique_ptr<Stream> stream;
    std::size_t max_n = 0;
    std::uint32_t bins = 0;
};

Histogram::Histogram() : impl_(std::make_unique<Impl>()) {}
Histogram::~Histogram() = default;

Result<std::unique_ptr<Histogram>> Histogram::create(Device& dev, const Buffer& values, Buffer& counts, std::size_t max_n, std::uint32_t bins,
                                                     std::vector<Advisory>* adv) {
    if (bins == 0 || bins > 4096 || (bins & (bins - 1))) return Status{Code::InvalidArgument, "bins must be a power of two <= 4096"};
    if (max_n == 0 || counts.size() < bins * 4ull) return Status{Code::InvalidArgument, "max_n is 0 or the counts buffer is too small"};
    std::unique_ptr<Histogram> h(new Histogram());
    Impl& im = *h->impl_;
    im.max_n = max_n; im.bins = bins;
    auto k = kernel(dev, "hist", embedded::hist_u32(), 2, 8, false, adv, {{0, bins}});
    if (!k.ok()) return k.status();
    im.k = std::move(k.value());
    Graph g;
    const std::uint32_t p[2] = {static_cast<std::uint32_t>(max_n), 0};
    const std::uint32_t groups = static_cast<std::uint32_t>((max_n + 4095) / 4096);
    im.nclear = g.fill(counts, 0, bins * 4ull, 0);
    im.nhist = g.dispatch(*im.k, {groups, 1, 1}, {{&values, Access::Read}, {&counts, Access::ReadWrite, 0, bins * 4ull}}, p, 8);
    auto cg = dev.compile(g);
    if (!cg.ok()) return cg.status();
    im.graph = std::move(cg.value());
    auto stream = dev.create_stream();
    if (!stream.ok()) return stream.status();
    im.stream = std::move(stream.value());
    return h;
}

Status Histogram::run(std::size_t n, std::uint32_t shift) {
    Impl& im = *impl_;
    if (n == 0 || n > im.max_n) return Status{Code::InvalidArgument, "n must be in 1..max_n"};
    const std::uint32_t p[2] = {static_cast<std::uint32_t>(n), shift};
    Status st;
    if (!(st = im.graph->set_push(im.nhist, p, 8)).ok()) return st;
    if (!(st = im.graph->set_groups(im.nhist, {static_cast<std::uint32_t>((n + 4095) / 4096), 1, 1})).ok()) return st;
    auto t = im.stream->submit(*im.graph);
    if (!t.ok()) return t.status();
    return im.stream->wait(t.value());
}

// ---------------------------------------------------------------- FFT
namespace {

struct Dim { std::uint32_t gx, gy, gx_threads_groups; };
// Splits `total` threads into a 2-D grid of 256-thread groups under the per-dimension limit.
Dim dim2(std::uint64_t total) {
    const std::uint64_t groups = std::max<std::uint64_t>(1, (total + 255) / 256);
    const std::uint32_t gx = static_cast<std::uint32_t>(std::min<std::uint64_t>(groups, 32768));
    return {gx, static_cast<std::uint32_t>((groups + gx - 1) / gx), gx};
}

struct PassPush { std::uint32_t n, ns, total, gx, inverse; float scale; };
struct CmulPush { std::uint32_t n, total, gx; float scale; };
struct GatherPush { std::uint32_t n, total, gx, lx, hop, overlap; };
struct ScatterPush { std::uint32_t n, total, gx, hop, overlap; };

bool is_pow2(std::size_t n) { return n && !(n & (n - 1)); }
std::uint32_t log2_of(std::size_t n) { std::uint32_t l = 0; while ((std::size_t{1} << l) < n) ++l; return l; }

struct FftKernels {
    std::unique_ptr<Kernel> pass, pass4, cmul, gather, scatter;
};

Result<FftKernels> fft_kernels(Device& dev, FftPrecision prec, std::vector<Advisory>* adv) {
    const bool f64 = prec == FftPrecision::F64;
    FftKernels k;
    struct Def { std::unique_ptr<Kernel>* dst; const char* name; Spirv code; std::uint32_t buffers, push; };
    const Def defs[5] = {
        {&k.pass, "fft_pass", f64 ? embedded::fft_pass_f64() : embedded::fft_pass_f32(), 3, sizeof(PassPush)},
        {&k.pass4, "fft_pass4", f64 ? embedded::fft_pass4_f64() : embedded::fft_pass4_f32(), 3, sizeof(PassPush)},
        {&k.cmul, "fft_cmul", f64 ? embedded::fft_cmul_f64() : embedded::fft_cmul_f32(), 3, sizeof(CmulPush)},
        {&k.gather, "fft_gather", f64 ? embedded::fft_gather_f64() : embedded::fft_gather_f32(), 2, sizeof(GatherPush)},
        {&k.scatter, "fft_scatter", f64 ? embedded::fft_scatter_f64() : embedded::fft_scatter_f32(), 2, sizeof(ScatterPush)},
    };
    for (const Def& d : defs) {
        auto r = kernel(dev, d.name, d.code, d.buffers, d.push, f64, adv);
        if (!r.ok()) return r.status();
        *d.dst = std::move(r.value());
    }
    return k;
}

// tw[m] = exp(-2 pi i m / n), m < n/2, computed in long double and rounded once to the working precision.
Status upload_twiddles(Device& dev, FftPrecision prec, std::size_t n, Buffer& tw) {
    const std::size_t count = std::max<std::size_t>(n / 2, 1);
    const long double two_pi = 2.0L * std::acos(-1.0L);
    if (prec == FftPrecision::F32) {
        std::vector<float> t(2 * count);
        if (detail::twiddles_f32_octant(n, count, t.data())) return dev.upload(tw, t.data(), t.size() * 4);
        for (std::size_t m = 0; m < count; ++m) { const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n); t[2 * m] = static_cast<float>(std::cos(a)); t[2 * m + 1] = static_cast<float>(-std::sin(a)); }
        return dev.upload(tw, t.data(), t.size() * 4);
    }
    std::vector<double> t(2 * count);
    for (std::size_t m = 0; m < count; ++m) { const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n); t[2 * m] = static_cast<double>(std::cos(a)); t[2 * m + 1] = static_cast<double>(-std::sin(a)); }
    return dev.upload(tw, t.data(), t.size() * 8);
}

// The passes of one FFT of 2^L points: radix-4 while two bits remain (half the memory passes of radix 2, which is what
// bounds the speed: measured in docs/10_investigacion.tex), then one radix-2 pass if L is odd.
struct Step { bool r4; std::uint32_t ns; };
std::vector<Step> fft_steps(std::uint32_t L) {
    std::vector<Step> v;
    std::uint32_t ns = 1;
    for (std::uint32_t i = 0; i < L / 2; ++i) { v.push_back({true, ns}); ns *= 4; }
    if (L & 1u) v.push_back({false, ns});
    return v;
}
PassPush step_push(const Step& st, std::size_t n, std::size_t batch, std::uint32_t gx, bool inverse, bool last) {
    const std::size_t threads = batch * (n / (st.r4 ? 4 : 2));
    return PassPush{static_cast<std::uint32_t>(n), st.ns, static_cast<std::uint32_t>(threads), gx, inverse ? 1u : 0u,
                    (inverse && last) ? static_cast<float>(1.0 / static_cast<double>(n)) : 1.0f};
}
Dim step_dim(const Step& st, std::size_t n, std::size_t batch) { return dim2(batch * (n / (st.r4 ? 4 : 2))); }

// Appends the passes of one batched FFT to `g`, reading `start`; they alternate between `a` and `b`. Returns the buffer
// holding the result.
Buffer* add_passes(Graph& g, const FftKernels& k, const Buffer& tw, Buffer* start, Buffer* a, Buffer* b, std::uint32_t L, std::size_t n, std::size_t batch,
                   bool inverse, std::vector<NodeId>* ids) {
    const auto steps = fft_steps(L);
    Buffer* cur = start;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        Buffer* nxt = cur == a ? b : a;
        const Dim d = step_dim(steps[i], n, batch);
        const PassPush p = step_push(steps[i], n, batch, d.gx, inverse, i + 1 == steps.size());
        const NodeId id = g.dispatch(steps[i].r4 ? *k.pass4 : *k.pass, {d.gx, d.gy, 1}, {{cur, Access::Read}, {nxt, Access::Write}, {&tw, Access::Read}}, &p, sizeof p);
        if (ids) ids->push_back(id);
        cur = nxt;
    }
    return cur;
}

}  // namespace

std::size_t complex_bytes(FftPrecision p) { return p == FftPrecision::F32 ? 8 : 16; }

struct Fft::Impl {
    FftKernels k;
    std::unique_ptr<Buffer> tw, tmp;
    std::unique_ptr<CompiledGraph> graph;
    std::unique_ptr<Stream> stream;
};

Fft::Fft() : impl_(std::make_unique<Impl>()) {}
Fft::~Fft() = default;

Result<std::unique_ptr<Fft>> Fft::create(Device& dev, FftPrecision prec, std::size_t n, std::size_t batch, const Buffer& in, Buffer& out, bool inverse,
                                         std::vector<Advisory>* adv) {
    if (!is_pow2(n) || n > (std::size_t{1} << 26) || batch == 0) return Status{Code::InvalidArgument, "n must be a power of two <= 2^26 and batch >= 1"};
    if (&in == &out) return Status{Code::InvalidArgument, "in and out must be different buffers"};
    const std::size_t cb = complex_bytes(prec), bytes = n * batch * cb;
    if (in.size() < bytes || out.size() < bytes) return Status{Code::InvalidArgument, "buffers are smaller than batch * n complex values"};
    std::unique_ptr<Fft> f(new Fft());
    Impl& im = *f->impl_;
    auto ks = fft_kernels(dev, prec, adv);
    if (!ks.ok()) return ks.status();
    im.k = std::move(ks.value());
    Status st;
    im.tw = scratch(dev, std::max<std::size_t>(n / 2, 1) * cb, &st);
    if (!st.ok()) return st;
    st = upload_twiddles(dev, prec, n, *im.tw);
    if (!st.ok()) return st;
    const std::uint32_t L = log2_of(n);
    Graph g;
    if (L == 0) {
        g.copy(in, 0, out, 0, bytes);
    } else {
        // choose the scratch so that the last pass lands in `out`: passes alternate out/tmp backwards from the end
        im.tmp = scratch(dev, bytes, &st);
        if (!st.ok()) return st;
        // first pass reads `in`; the buffer written by pass i is out if (L-1-i) is even, else tmp
        const auto steps = fft_steps(L);
        const Buffer* src = &in;
        for (std::size_t i = 0; i < steps.size(); ++i) {
            Buffer* dst = ((steps.size() - 1 - i) % 2 == 0) ? &out : im.tmp.get();
            const Dim d = step_dim(steps[i], n, batch);
            const PassPush p = step_push(steps[i], n, batch, d.gx, inverse, i + 1 == steps.size());
            g.dispatch(steps[i].r4 ? *im.k.pass4 : *im.k.pass, {d.gx, d.gy, 1}, {{src, Access::Read}, {dst, Access::Write}, {im.tw.get(), Access::Read}}, &p, sizeof p);
            src = dst;
        }
    }
    auto cg = dev.compile(g);
    if (!cg.ok()) return cg.status();
    im.graph = std::move(cg.value());
    auto s = dev.create_stream();
    if (!s.ok()) return s.status();
    im.stream = std::move(s.value());
    return f;
}

Status Fft::run() {
    auto t = impl_->stream->submit(*impl_->graph);
    if (!t.ok()) return t.status();
    return impl_->stream->wait(t.value());
}
Result<Ticket> Fft::submit(Stream& stream, const std::vector<Ticket>& wait) { return stream.submit(*impl_->graph, wait); }

// ---------------------------------------------------------------- Convolver
struct Convolver::Impl {
    Device* dev = nullptr;
    FftPrecision prec = FftPrecision::F32;
    std::size_t m = 0, n = 0, hop = 0, max_lx = 0;
    FftKernels k;
    std::unique_ptr<Buffer> tw, spectrum, p, q;
    std::unique_ptr<CompiledGraph> graph;
    std::unique_ptr<Stream> stream;
    NodeId gather = 0, cmul = 0, scatter = 0;
    std::vector<NodeId> fwd, inv;
};

Convolver::Convolver() : impl_(std::make_unique<Impl>()) {}
Convolver::~Convolver() = default;
std::size_t Convolver::fft_size() const { return impl_->n; }

Result<std::unique_ptr<Convolver>> Convolver::create(Device& dev, FftPrecision prec, const Buffer& h, std::size_t m, const Buffer& x, Buffer& y,
                                                     std::size_t max_lx, std::vector<Advisory>* adv) {
    if (m == 0 || max_lx == 0) return Status{Code::InvalidArgument, "m and max_lx must be >= 1"};
    const std::size_t rb = prec == FftPrecision::F32 ? 4 : 8, cb = complex_bytes(prec);
    if (h.size() < m * rb || x.size() < max_lx * rb || y.size() < (max_lx + m - 1) * rb) return Status{Code::InvalidArgument, "buffers too small"};
    std::unique_ptr<Convolver> c(new Convolver());
    Impl& im = *c->impl_;
    im.dev = &dev; im.prec = prec; im.m = m; im.max_lx = max_lx;
    im.n = 2048;
    while (im.n < 4 * m) im.n <<= 1;
    if (im.n > (std::size_t{1} << 22)) return Status{Code::Unsupported, "kernel too long for one FFT block (m > 2^20)"};
    im.hop = im.n - (m - 1);
    auto ks = fft_kernels(dev, prec, adv);
    if (!ks.ok()) return ks.status();
    im.k = std::move(ks.value());
    Status st;
    im.tw = scratch(dev, im.n / 2 * cb, &st);
    if (!st.ok()) return st;
    if (!(st = upload_twiddles(dev, prec, im.n, *im.tw)).ok()) return st;
    // spectrum of h: pad to n, transform once (immediate)
    {
        std::vector<unsigned char> hr(m * rb), hc(im.n * cb, 0);
        if (!(st = dev.download(h, hr.data(), hr.size())).ok()) return st;
        for (std::size_t i = 0; i < m; ++i) std::memcpy(&hc[i * cb], &hr[i * rb], rb);  // real part; imaginary stays 0
        auto hin = scratch(dev, im.n * cb, &st);
        if (!st.ok()) return st;
        im.spectrum = scratch(dev, im.n * cb, &st);
        if (!st.ok()) return st;
        if (!(st = dev.upload(*hin, hc.data(), hc.size())).ok()) return st;
        auto f = Fft::create(dev, prec, im.n, 1, *hin, *im.spectrum, false, adv);
        if (!f.ok()) return f.status();
        if (!(st = f.value()->run()).ok()) return st;
    }
    const std::size_t max_blocks = (max_lx + m - 1 + im.hop - 1) / im.hop;
    im.p = scratch(dev, max_blocks * im.n * cb, &st);
    if (!st.ok()) return st;
    im.q = scratch(dev, max_blocks * im.n * cb, &st);
    if (!st.ok()) return st;
    const std::uint32_t L = log2_of(im.n);
    Graph g;
    const std::size_t nb = max_blocks;
    const Dim dg = dim2(nb * im.n), dc = dim2(nb * im.n), ds = dim2(max_lx + m - 1);
    const GatherPush gp{static_cast<std::uint32_t>(im.n), static_cast<std::uint32_t>(nb * im.n), dg.gx, static_cast<std::uint32_t>(max_lx), static_cast<std::uint32_t>(im.hop), static_cast<std::uint32_t>(m - 1)};
    im.gather = g.dispatch(*im.k.gather, {dg.gx, dg.gy, 1}, {{&x, Access::Read}, {im.p.get(), Access::Write}}, &gp, sizeof gp);
    Buffer* r1 = add_passes(g, im.k, *im.tw, im.p.get(), im.p.get(), im.q.get(), L, im.n, nb, false, &im.fwd);
    Buffer* o1 = r1 == im.p.get() ? im.q.get() : im.p.get();
    const CmulPush cp{static_cast<std::uint32_t>(im.n), static_cast<std::uint32_t>(nb * im.n), dc.gx, 1.0f};
    im.cmul = g.dispatch(*im.k.cmul, {dc.gx, dc.gy, 1}, {{r1, Access::Read}, {im.spectrum.get(), Access::Read}, {o1, Access::Write}}, &cp, sizeof cp);
    Buffer* r2 = add_passes(g, im.k, *im.tw, o1, im.p.get(), im.q.get(), L, im.n, nb, true, &im.inv);
    const ScatterPush sp{static_cast<std::uint32_t>(im.n), static_cast<std::uint32_t>(max_lx + m - 1), ds.gx, static_cast<std::uint32_t>(im.hop), static_cast<std::uint32_t>(m - 1)};
    im.scatter = g.dispatch(*im.k.scatter, {ds.gx, ds.gy, 1}, {{r2, Access::Read}, {&y, Access::Write}}, &sp, sizeof sp);
    auto cg = dev.compile(g);
    if (!cg.ok()) return cg.status();
    im.graph = std::move(cg.value());
    auto s = dev.create_stream();
    if (!s.ok()) return s.status();
    im.stream = std::move(s.value());
    return c;
}

Status Convolver::run(std::size_t lx) {
    Impl& im = *impl_;
    if (lx == 0 || lx > im.max_lx) return Status{Code::InvalidArgument, "lx must be in 1..max_lx"};
    const std::size_t ly = lx + im.m - 1, nb = (ly + im.hop - 1) / im.hop;
    const std::uint32_t n32 = static_cast<std::uint32_t>(im.n);
    Status st;
    auto setg = [&](NodeId id, const Dim& d) { return im.graph->set_groups(id, {d.gx, d.gy, 1}); };
    const Dim dg = dim2(nb * im.n), ds = dim2(ly);
    const GatherPush gp{n32, static_cast<std::uint32_t>(nb * im.n), dg.gx, static_cast<std::uint32_t>(lx), static_cast<std::uint32_t>(im.hop), static_cast<std::uint32_t>(im.m - 1)};
    if (!(st = im.graph->set_push(im.gather, &gp, sizeof gp)).ok() || !(st = setg(im.gather, dg)).ok()) return st;
    for (int dir = 0; dir < 2; ++dir) {
        const auto& ids = dir == 0 ? im.fwd : im.inv;
        const auto steps = fft_steps(log2_of(im.n));
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const Dim dh = step_dim(steps[i], im.n, nb);
            const PassPush pp = step_push(steps[i], im.n, nb, dh.gx, dir == 1, i + 1 == ids.size());
            if (!(st = im.graph->set_push(ids[i], &pp, sizeof pp)).ok() || !(st = setg(ids[i], dh)).ok()) return st;
        }
    }
    const CmulPush cp{n32, static_cast<std::uint32_t>(nb * im.n), dg.gx, 1.0f};
    if (!(st = im.graph->set_push(im.cmul, &cp, sizeof cp)).ok() || !(st = setg(im.cmul, dg)).ok()) return st;
    const ScatterPush sp{n32, static_cast<std::uint32_t>(ly), ds.gx, static_cast<std::uint32_t>(im.hop), static_cast<std::uint32_t>(im.m - 1)};
    if (!(st = im.graph->set_push(im.scatter, &sp, sizeof sp)).ok() || !(st = setg(im.scatter, ds)).ok()) return st;
    auto t = im.stream->submit(*im.graph);
    if (!t.ok()) return t.status();
    return im.stream->wait(t.value());
}

}  // namespace vkc::blocks
