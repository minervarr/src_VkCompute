// SPDX-License-Identifier: AGPL-3.0-only
#include "vkc/realtime.hh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

#include "device_core.hh"

namespace vkc {

thread_local std::uint64_t tl_vk_entries = 0;
std::uint64_t vulkan_entries_on_this_thread() noexcept { return tl_vk_entries; }

struct Realtime::Impl {
    Device* dev = nullptr;
    RealtimeConfig cfg;
    std::unique_ptr<Stream> stream;
    std::vector<unsigned char> ring;            // ring_periods * period_bytes
    alignas(64) std::atomic<std::uint64_t> head{0};   // written by the worker
    alignas(64) std::atomic<std::uint64_t> tail{0};   // written by the consumer
    std::atomic<std::uint64_t> underruns{0};
    std::atomic<bool> running{false};
    std::thread worker;
    std::vector<double> lat_us;                 // reserved up front; one entry per period (capped)
    std::atomic<std::uint64_t> lat_n{0};

    void loop() {
        std::uint64_t period = 0;
        while (running.load(std::memory_order_acquire)) {
            if (head.load(std::memory_order_relaxed) - tail.load(std::memory_order_acquire) >= cfg.ring_periods) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (cfg.prepare) cfg.prepare(period);
            auto t = stream->submit(*cfg.graph);
            if (!t.ok() || !stream->wait(t.value()).ok()) { running.store(false); return; }
            const Buffer::Impl& b = *cfg.output->impl_;
            b.core->invalidate(b.a, 0, cfg.period_bytes);
            const std::uint64_t h = head.load(std::memory_order_relaxed);
            std::memcpy(&ring[(h % cfg.ring_periods) * cfg.period_bytes], b.mapped, cfg.period_bytes);
            head.store(h + 1, std::memory_order_release);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            const std::uint64_t n = lat_n.load(std::memory_order_relaxed);
            if (n < lat_us.size()) { lat_us[n] = us; lat_n.store(n + 1, std::memory_order_release); }
            ++period;
        }
    }
};

Realtime::Realtime() : impl_(std::make_unique<Impl>()) {}
Realtime::~Realtime() { stop(); }

Result<std::unique_ptr<Realtime>> Realtime::create(Device& dev, RealtimeConfig cfg) {
    if (!cfg.graph || !cfg.output || cfg.period_bytes == 0 || cfg.ring_periods < 2) return Status{Code::InvalidArgument, "bad RealtimeConfig"};
    if (!cfg.output->mapped()) return Status{Code::InvalidArgument, "output must be host-visible (Readback or Unified)"};
    if (cfg.output->size() < cfg.period_bytes) return Status{Code::InvalidArgument, "output smaller than one period"};
    std::unique_ptr<Realtime> r(new Realtime());
    Impl& im = *r->impl_;
    im.dev = &dev;
    im.cfg = std::move(cfg);
    auto s = dev.create_stream(StreamPriority::Realtime);
    if (!s.ok()) return s.status();
    im.stream = std::move(s.value());
    im.ring.assign(im.cfg.ring_periods * im.cfg.period_bytes, 0);
    im.lat_us.assign(1u << 20, 0.0);
    return r;
}

Status Realtime::start() {
    Impl& im = *impl_;
    if (im.running.exchange(true)) return Status{Code::InvalidArgument, "already running"};
    im.worker = std::thread([&im] { im.loop(); });
    return {};
}

void Realtime::stop() {
    Impl& im = *impl_;
    im.running.store(false, std::memory_order_release);
    if (im.worker.joinable()) im.worker.join();
}

bool Realtime::pop(void* dst) noexcept {
    Impl& im = *impl_;
    const std::uint64_t t = im.tail.load(std::memory_order_relaxed);
    if (im.head.load(std::memory_order_acquire) == t) { im.underruns.fetch_add(1, std::memory_order_relaxed); return false; }
    std::memcpy(dst, &im.ring[(t % im.cfg.ring_periods) * im.cfg.period_bytes], im.cfg.period_bytes);
    im.tail.store(t + 1, std::memory_order_release);
    return true;
}

std::size_t Realtime::ready() const noexcept {
    return static_cast<std::size_t>(impl_->head.load(std::memory_order_acquire) - impl_->tail.load(std::memory_order_acquire));
}

RealtimeStats Realtime::stats() const {
    const Impl& im = *impl_;
    RealtimeStats s;
    s.produced = im.head.load();
    s.consumed = im.tail.load();
    s.underruns = im.underruns.load();
    const std::uint64_t n = im.lat_n.load(std::memory_order_acquire);
    if (n) {
        std::vector<double> v(im.lat_us.begin(), im.lat_us.begin() + static_cast<std::ptrdiff_t>(n));
        std::sort(v.begin(), v.end());
        double sum = 0;
        for (double x : v) sum += x;
        s.mean_us = sum / static_cast<double>(n);
        s.p50_us = v[n / 2];
        s.p99_us = v[std::min<std::uint64_t>(n - 1, static_cast<std::uint64_t>(0.99 * static_cast<double>(n)))];
        s.max_us = v.back();
    }
    return s;
}

}  // namespace vkc
