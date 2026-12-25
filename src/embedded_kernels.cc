// SPDX-License-Identifier: AGPL-3.0-only
// Embedded SPIR-V, generated at build time from shaders/kernels/*.comp (see cmake/VkcShaders.cmake).
#include "vkc/embedded.hh"

#ifdef VKC_HAS_EMBEDDED_KERNELS
#include "fill_bda.spv.inc"
#include "image_scale.spv.inc"
#include "matmul_f32.spv.inc"
#include "fft_pass_f32.spv.inc"
#include "fft_pass4_f32.spv.inc"
#include "fft_cmul_f32.spv.inc"
#include "fft_gather_f32.spv.inc"
#include "fft_scatter_f32.spv.inc"
#include "fft_pass_f64.spv.inc"
#include "fft_pass4_f64.spv.inc"
#include "fft_cmul_f64.spv.inc"
#include "fft_gather_f64.spv.inc"
#include "fft_scatter_f64.spv.inc"
#include "scan_u32_p0.spv.inc"
#include "scan_u32_p1.spv.inc"
#include "scan_u32_p2.spv.inc"
#include "scan_aff_p0.spv.inc"
#include "scan_aff_p1.spv.inc"
#include "scan_aff_p2.spv.inc"
#include "hist_u32.spv.inc"
#include "test_int64.spv.inc"
#include "test_math64.spv.inc"
#include "bench_fma_f32.spv.inc"
#include "bench_fma_f64.spv.inc"
#include "bench_int64.spv.inc"
#include "bench_copy.spv.inc"
#include "bench_write.spv.inc"
#include "bench_read.spv.inc"
#include "bench_shared.spv.inc"
#include "bench_subgroup.spv.inc"
#include "bench_scan_naive.spv.inc"
#include "probe_f64.spv.inc"
#include "probe_f32.spv.inc"
#include "fill_u32.spv.inc"
#include "scale_u32.spv.inc"
#endif

namespace vkc::embedded {

#ifdef VKC_HAS_EMBEDDED_KERNELS
#define VKC_EMBED(name) \
    Spirv name() noexcept { return Spirv{vkc_spirv_##name, vkc_spirv_##name##_count}; }
#else
#define VKC_EMBED(name) \
    Spirv name() noexcept { return Spirv{}; }
#endif
VKC_EMBED(fill_u32)
VKC_EMBED(scale_u32)
VKC_EMBED(fill_bda)
VKC_EMBED(image_scale)
VKC_EMBED(matmul_f32)
VKC_EMBED(fft_pass_f32)
VKC_EMBED(fft_pass4_f32)
VKC_EMBED(fft_cmul_f32)
VKC_EMBED(fft_gather_f32)
VKC_EMBED(fft_scatter_f32)
VKC_EMBED(fft_pass_f64)
VKC_EMBED(fft_pass4_f64)
VKC_EMBED(fft_cmul_f64)
VKC_EMBED(fft_gather_f64)
VKC_EMBED(fft_scatter_f64)
VKC_EMBED(scan_u32_p0)
VKC_EMBED(scan_u32_p1)
VKC_EMBED(scan_u32_p2)
VKC_EMBED(scan_aff_p0)
VKC_EMBED(scan_aff_p1)
VKC_EMBED(scan_aff_p2)
VKC_EMBED(hist_u32)
VKC_EMBED(test_math64)
VKC_EMBED(test_int64)
VKC_EMBED(bench_fma_f32)
VKC_EMBED(bench_fma_f64)
VKC_EMBED(bench_int64)
VKC_EMBED(bench_copy)
VKC_EMBED(bench_write)
VKC_EMBED(bench_read)
VKC_EMBED(bench_shared)
VKC_EMBED(bench_subgroup)
VKC_EMBED(bench_scan_naive)
VKC_EMBED(probe_f64)
VKC_EMBED(probe_f32)
#undef VKC_EMBED

}  // namespace vkc::embedded
