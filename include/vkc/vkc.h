/* SPDX-License-Identifier: AGPL-3.0-only */
/* C ABI of vk_compute, for C and C++17 hosts (Matrix_Player's audio_engine is C++17). Opaque handles, no
 * exceptions, every call returns a vkc_status; vkc_last_error() returns the message of the last failure on the
 * calling thread. The C++ API (the other vkc headers) is the primary one and has more (graphs, streams, tickets).
 *
 * Lifetime rules: destroy objects before the vkc_device that made them, except buffers and kernels, which keep
 * the device alive by themselves. Library blocks (scan, fft, convolver, ...) must be destroyed BEFORE the
 * buffers they were created with. Handles are not thread-safe individually; a vkc_device is. */
#ifndef VKC_H
#define VKC_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum vkc_status {
  VKC_OK = 0, VKC_UNAVAILABLE, VKC_UNSUPPORTED, VKC_INVALID_ARGUMENT, VKC_OUT_OF_MEMORY,
  VKC_DEVICE_LOST, VKC_TIMEOUT, VKC_SHADER_ERROR, VKC_INTERNAL
} vkc_status;

typedef struct vkc_context vkc_context;
typedef struct vkc_device vkc_device;
typedef struct vkc_buffer vkc_buffer;
typedef struct vkc_kernel vkc_kernel;
typedef struct vkc_scan vkc_scan;
typedef struct vkc_reduce vkc_reduce;
typedef struct vkc_histogram vkc_histogram;
typedef struct vkc_fft vkc_fft;
typedef struct vkc_convolver vkc_convolver;
typedef struct vkc_realtime vkc_realtime;

const char* vkc_version(void);
const char* vkc_last_error(void);

/* ---- context and devices ---- */
vkc_status vkc_context_create(vkc_context** out);
void vkc_context_destroy(vkc_context* c);
uint32_t vkc_device_count(const vkc_context* c);
/* Copies the name of device `index` (NUL-terminated, truncated to `cap`); *has_fp64 may be NULL. */
vkc_status vkc_device_name(const vkc_context* c, uint32_t index, char* name, size_t cap, int* has_fp64);

typedef struct vkc_device_options {
  int32_t index;          /* -1 = best device; >= 0 = that device (also env VKC_DEVICE) */
  int32_t need_fp64;      /* nonzero: refuse devices without double precision */
  const char* cache_dir;  /* NULL = default; "-" = no on-disk pipeline cache */
} vkc_device_options;
vkc_status vkc_device_create(vkc_context* c, const vkc_device_options* opt /* may be NULL */, vkc_device** out);
void vkc_device_destroy(vkc_device* d);

/* ---- buffers ---- */
typedef enum vkc_memory { VKC_MEMORY_DEVICE = 0, VKC_MEMORY_UPLOAD, VKC_MEMORY_READBACK, VKC_MEMORY_UNIFIED } vkc_memory;
vkc_status vkc_buffer_create(vkc_device* d, size_t bytes, vkc_memory kind, vkc_buffer** out);
void vkc_buffer_destroy(vkc_buffer* b);
size_t vkc_buffer_size(const vkc_buffer* b);
vkc_status vkc_buffer_upload(vkc_device* d, vkc_buffer* b, const void* src, size_t bytes, size_t offset);
vkc_status vkc_buffer_download(vkc_device* d, const vkc_buffer* b, void* dst, size_t bytes, size_t offset);

/* ---- your own compute kernels (SPIR-V compiled by you, e.g. with glslc) ---- */
vkc_status vkc_kernel_create(vkc_device* d, const uint32_t* spirv_words, size_t word_count, uint32_t storage_buffers,
                             uint32_t push_constant_bytes, const uint32_t local_size[3], vkc_kernel** out);
void vkc_kernel_destroy(vkc_kernel* k);
/* Blocking: dispatches groups[0..2] workgroups with `buffers` bound to bindings 0.. and waits. */
vkc_status vkc_run(vkc_device* d, vkc_kernel* k, const uint32_t groups[3], vkc_buffer* const* buffers, uint32_t buffer_count,
                   const void* push, size_t push_bytes);

/* ---- library blocks ---- */
typedef enum vkc_scan_kind { VKC_SCAN_SUM_U32 = 0, VKC_SCAN_AFFINE_F64 = 1 } vkc_scan_kind;
vkc_status vkc_scan_create(vkc_device* d, vkc_scan_kind kind, const vkc_buffer* in, vkc_buffer* out, size_t max_n, vkc_scan** s);
vkc_status vkc_scan_run(vkc_scan* s, size_t n);
void vkc_scan_destroy(vkc_scan* s);
vkc_status vkc_reduce_create(vkc_device* d, vkc_scan_kind kind, const vkc_buffer* in, size_t max_n, vkc_reduce** r);
vkc_status vkc_reduce_run(vkc_reduce* r, size_t n, void* result); /* element size: 4 (u32) or 48 (affine) bytes */
void vkc_reduce_destroy(vkc_reduce* r);
vkc_status vkc_histogram_create(vkc_device* d, const vkc_buffer* values, vkc_buffer* counts, size_t max_n, uint32_t bins, vkc_histogram** h);
vkc_status vkc_histogram_run(vkc_histogram* h, size_t n, uint32_t shift);
void vkc_histogram_destroy(vkc_histogram* h);

/* Complex values are interleaved (re, im) floats or doubles. n is a power of two <= 2^26. in != out. */
vkc_status vkc_fft_create(vkc_device* d, int use_double, size_t n, size_t batch, const vkc_buffer* in, vkc_buffer* out, int inverse, vkc_fft** f);
vkc_status vkc_fft_run(vkc_fft* f);
void vkc_fft_destroy(vkc_fft* f);
/* Linear convolution of real x (lx <= max_lx floats or doubles) with real h (m taps) into y (lx + m - 1 values). */
vkc_status vkc_convolver_create(vkc_device* d, int use_double, const vkc_buffer* h, size_t m, const vkc_buffer* x, vkc_buffer* y,
                                size_t max_lx, vkc_convolver** c);
vkc_status vkc_convolver_run(vkc_convolver* c, size_t lx);
void vkc_convolver_destroy(vkc_convolver* c);

/* ---- low-latency ring (see vkc/realtime.hh) ----
 * `prepare(user, period)` runs on the worker thread before each period; it must not call back into vkc with the
 * same graph. `render` kernel+buffers are given as one compute pass writing `output` (a VKC_MEMORY_READBACK buffer). */
typedef void (*vkc_prepare_fn)(void* user, uint64_t period, void* push, size_t push_bytes);
vkc_status vkc_realtime_create(vkc_device* d, vkc_kernel* k, const uint32_t groups[3], vkc_buffer* const* buffers, uint32_t buffer_count,
                               size_t push_bytes, vkc_buffer* output, size_t period_bytes, size_t ring_periods,
                               vkc_prepare_fn prepare, void* user, vkc_realtime** out);
vkc_status vkc_realtime_start(vkc_realtime* r);
void vkc_realtime_stop(vkc_realtime* r);
int vkc_realtime_pop(vkc_realtime* r, void* dst); /* real-time safe: 1 = a period was copied, 0 = underrun */
typedef struct vkc_realtime_stats { uint64_t produced, consumed, underruns; double p50_us, p99_us, max_us, mean_us; } vkc_realtime_stats;
void vkc_realtime_stats_get(const vkc_realtime* r, vkc_realtime_stats* out);
void vkc_realtime_destroy(vkc_realtime* r);

#ifdef __cplusplus
}
#endif
#endif
