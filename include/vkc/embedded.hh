// SPDX-License-Identifier: AGPL-3.0-only
// SPIR-V of the kernels embedded in the library (generated at build time from shaders/kernels/*.comp).
// Each returns an empty Spirv when glslc was not available at build time (see has_embedded_kernels()).
#pragma once
#include "vkc/kernel.hh"

namespace vkc::embedded {

Spirv fill_u32() noexcept;   // descriptor: 1 storage buffer; push {u32 value, u32 count}; local 64
Spirv scale_u32() noexcept;  // descriptors: in, out; push {u32 count}; spec constant 0 = multiplier; local 64
Spirv fill_bda() noexcept;   // no descriptors; push {u64 address, u32 value, u32 count}; local 64

// Kernels of vkc_bench (see tools/vkc_bench). Bindings are storage buffers 0..n-1; push constants as in the GLSL.
Spirv bench_fma_f32() noexcept;      // out; push {u32 iters, f32 seed}; local 256
Spirv bench_fma_f64() noexcept;      // out; push {u32 iters, f32 seed}; local 256; needs shaderFloat64
Spirv bench_int64() noexcept;        // out; push {u32 iters, u32 seed}; local 256; needs shaderInt64
Spirv bench_copy() noexcept;         // in, out (uvec4); push {u32 count}; local 256
Spirv bench_write() noexcept;        // out (uvec4); push {u32 count}; local 256
Spirv bench_read() noexcept;         // in (uvec4), flag; push {u32 count}; local 256
Spirv bench_shared() noexcept;       // out; push {u32 iters}; local 256
Spirv bench_subgroup() noexcept;     // out; push {u32 iters}; local 256; needs subgroup arithmetic
Spirv bench_scan_naive() noexcept;   // in, out (u32); one 256-element block per workgroup
Spirv probe_f64() noexcept;          // a, b, c, out (double); push {u32 count}; local 64; needs shaderFloat64
Spirv probe_f32() noexcept;          // a, b, c, out (float); push {u32 count}; local 64

// Test kernels of the math64 / int128 / random libraries. push {u32 count, u32 pad, u64 key}; local 64.
Spirv test_math64() noexcept;  // A (u64), X, Y (double), OD (12 doubles/element); needs shaderFloat64 + shaderInt64
Spirv test_int64() noexcept;   // A, B (u64), OU (12 u64/element); needs shaderInt64 only

// Library blocks (see vkc/blocks.hh for the C++ wrappers that chain them).
Spirv scan_u32_p0() noexcept; Spirv scan_u32_p1() noexcept; Spirv scan_u32_p2() noexcept;  // passes 0,1,2 of the u32 sum scan
Spirv scan_aff_p0() noexcept; Spirv scan_aff_p1() noexcept; Spirv scan_aff_p2() noexcept;  // passes of the 2x2 affine scan (fp64)
Spirv hist_u32() noexcept;  // in, out counts; push {u32 n, u32 shift}; spec constant 0 = BINS

// FFT and block convolution kernels (see vkc/fft.glsl and vkc/blocks.hh): pass(src,dst,tw), cmul(x,h,out), gather(x,blocks), scatter(blocks,y).
Spirv fft_pass_f32() noexcept;
Spirv fft_pass4_f32() noexcept;  // radix-4 pass, same buffers and push as fft_pass
Spirv fft_cmul_f32() noexcept;
Spirv fft_gather_f32() noexcept;
Spirv fft_scatter_f32() noexcept;
Spirv fft_pass_f64() noexcept;
Spirv fft_pass4_f64() noexcept;
Spirv fft_cmul_f64() noexcept;
Spirv fft_gather_f64() noexcept;
Spirv fft_scatter_f64() noexcept;
Spirv matmul_f32() noexcept;  // C = A*B, 16x16 tiles; buffers A,B,C; push {M,N,K}; local_size 16x16
Spirv image_scale() noexcept;  // storage_images 2 (src r32f, dst r32f), push {float k}, local 8x8

}  // namespace vkc::embedded
