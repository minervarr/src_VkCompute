// SPDX-License-Identifier: AGPL-3.0-only
// L2 library blocks: ready-made kernels chained in compiled graphs. Each object binds its buffers at creation
// and can be run many times (blocking `run`) or submitted to a Stream. The Device and the buffers must outlive it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "vkc/device.hh"

namespace vkc::blocks {

enum class ScanKind {
    SumU32,     // uint32 elements, addition (exact; wraps modulo 2^32)
    AffineF64,  // 2x2 affine maps in double precision: struct {a00,a01,a10,a11,b0,b1} (48 bytes), composition
                // "earlier then later". The scan of the maps gives, for every k, the map of steps 0..k, which is how
                // a linear recursive filter (biquad, state-space) is computed in parallel. Needs shaderFloat64.
};
std::size_t element_bytes(ScanKind kind);

// Inclusive scan of n <= max_n elements, in place allowed (in == out). Fixed association: the result does not
// depend on thread scheduling, so repeating the call gives identical bits.
class Scan {
public:
    ~Scan();
    static Result<std::unique_ptr<Scan>> create(Device& dev, ScanKind kind, const Buffer& in, Buffer& out, std::size_t max_n,
                                                std::vector<Advisory>* advisories = nullptr);
    Status run(std::size_t n);
    Result<Ticket> submit(Stream& stream, std::size_t n, const std::vector<Ticket>& wait = {});
    std::size_t block_elements() const;  // elements covered by one workgroup

private:
    Scan();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Total of n <= max_n elements under the same operation. Exact for integers; for floating-point elements it equals
// the last element of Scan within rounding (the two associate the blocks differently), and is itself reproducible.
class Reduce {
public:
    ~Reduce();
    static Result<std::unique_ptr<Reduce>> create(Device& dev, ScanKind kind, const Buffer& in, std::size_t max_n,
                                                  std::vector<Advisory>* advisories = nullptr);
    Status run(std::size_t n, void* result);  // `result` receives element_bytes(kind) bytes

private:
    Reduce();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Histogram of 32-bit values: counts[(v >> shift) & (bins - 1)] += 1. `bins` is a power of two <= 4096. The
// counts buffer (bins u32) is cleared by every run. Integer counts: exact.
class Histogram {
public:
    ~Histogram();
    static Result<std::unique_ptr<Histogram>> create(Device& dev, const Buffer& values, Buffer& counts, std::size_t max_n, std::uint32_t bins,
                                                     std::vector<Advisory>* advisories = nullptr);
    Status run(std::size_t n, std::uint32_t shift = 0);

private:
    Histogram();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

enum class FftPrecision { F32, F64 };  // F64 needs shaderFloat64
std::size_t complex_bytes(FftPrecision p);  // 8 or 16: interleaved (re, im)

// Batched complex FFT of `batch` transforms of n = 2^k (1 <= n <= 2^26) points each, contiguous, interleaved (re, im).
// Stockham radix-2, out of place (in and out must be different buffers). Twiddles are computed in long double on the
// host and rounded once. The inverse transform includes the 1/n factor. Error stays within c * log2(n) * epsilon
// (measured against a long double reference in tests/fft_test.cc).
class Fft {
public:
    ~Fft();
    static Result<std::unique_ptr<Fft>> create(Device& dev, FftPrecision prec, std::size_t n, std::size_t batch, const Buffer& in, Buffer& out,
                                               bool inverse = false, std::vector<Advisory>* advisories = nullptr);
    Status run();
    Result<Ticket> submit(Stream& stream, const std::vector<Ticket>& wait = {});

private:
    Fft();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Linear (full) convolution of a real signal x (length lx <= max_lx) with a real kernel h (m taps): y has lx + m - 1
// samples. Overlap-save over blocks of one FFT size; the spectrum of h is computed once at creation. Equal to the
// direct sum within the FFT error bound. `h` is read at creation only.
class Convolver {
public:
    ~Convolver();
    static Result<std::unique_ptr<Convolver>> create(Device& dev, FftPrecision prec, const Buffer& h, std::size_t m, const Buffer& x, Buffer& y,
                                                     std::size_t max_lx, std::vector<Advisory>* advisories = nullptr);
    Status run(std::size_t lx);
    std::size_t fft_size() const;

private:
    Convolver();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vkc::blocks
