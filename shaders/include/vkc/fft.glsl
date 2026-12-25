// SPDX-License-Identifier: AGPL-3.0-only
// vkc fft: kernels of the Stockham radix-2 FFT and of the block convolution (overlap-save), one source for
// single and double precision. The includer defines, before including:
//   VKC_R      real type (float | double)        VKC_C   complex type (vec2 | dvec2)
//   VKC_KERNEL 0 = FFT pass (radix 2), 4 = FFT pass (radix 4), 1 = pointwise multiply by a broadcast spectrum, 2 = gather overlapped blocks,
//              3 = scatter valid samples
// Complex numbers are interleaved (re, im). Work is addressed linearly over a 2-D dispatch so that very large
// transforms stay under the per-dimension workgroup limit: lin = (group.y * gx + group.x) * 256 + local.
#ifndef VKC_FFT_GLSL
#define VKC_FFT_GLSL
layout(local_size_x = 256) in;

VKC_C vkc_cmul(VKC_C a, VKC_C b) { return VKC_C(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

#if VKC_KERNEL == 0
// One Stockham pass of length-`ns` sub-transforms into length-`2 ns`. src, dst: batch*n complex; tw: n/2 entries
// tw[m] = exp(-2 pi i m / n). Forward uses tw, inverse its conjugate; `scale` multiplies the output (1/n on the last
// inverse pass, otherwise 1; a power of two, exact in both precisions).
layout(std430, binding = 0) readonly buffer VkcSrc { VKC_C src[]; };
layout(std430, binding = 1) writeonly buffer VkcDst { VKC_C dst[]; };
layout(std430, binding = 2) readonly buffer VkcTw { VKC_C tw[]; };
layout(push_constant) uniform VkcPush { uint n; uint ns; uint total; uint gx; uint inverse; float scale; } p;
void main() {
    uint lin = (gl_WorkGroupID.y * p.gx + gl_WorkGroupID.x) * 256u + gl_LocalInvocationID.x;
    if (lin >= p.total) return;
    uint half_n = p.n >> 1;
    uint b = lin / half_n, j = lin - b * half_n;
    uint base = b * p.n;
    uint k = j & (p.ns - 1u);
    VKC_C v0 = src[base + j], v1 = src[base + j + half_n];
    VKC_C w = tw[k * (p.n / (2u * p.ns))];
    if (p.inverse != 0u) w.y = -w.y;
    VKC_C t = vkc_cmul(v1, w);
    uint d = base + ((j - k) << 1u) + k;
    VKC_R s = VKC_R(p.scale);
    dst[d] = (v0 + t) * s;
    dst[d + p.ns] = (v0 - t) * s;
}
#elif VKC_KERNEL == 4
// One Stockham RADIX-4 pass: sub-transforms of length ns become length 4 ns, in half the memory passes of radix 2.
// Same buffers and push constants as kernel 0 (`total` = batch * n / 4 threads). Twiddles w^m, m = 1..3, with
// w = exp(-2 pi i k / (4 ns)), come from the n/2-entry table using tw[m + n/2] = -tw[m]; no extra rounding is added.
layout(std430, binding = 0) readonly buffer VkcSrc { VKC_C src[]; };
layout(std430, binding = 1) writeonly buffer VkcDst { VKC_C dst[]; };
layout(std430, binding = 2) readonly buffer VkcTw { VKC_C tw[]; };
layout(push_constant) uniform VkcPush { uint n; uint ns; uint total; uint gx; uint inverse; float scale; } p;
VKC_C vkc_tw(uint idx, uint half_n) {
    VKC_C w = idx < half_n ? tw[idx] : -tw[idx - half_n];
    if (p.inverse != 0u) w.y = -w.y;
    return w;
}
void main() {
    uint lin = (gl_WorkGroupID.y * p.gx + gl_WorkGroupID.x) * 256u + gl_LocalInvocationID.x;
    if (lin >= p.total) return;
    uint quarter = p.n >> 2, half_n = p.n >> 1;
    uint b = lin / quarter, j = lin - b * quarter;
    uint base = b * p.n;
    uint k = j & (p.ns - 1u);
    uint step = k * (p.n / (4u * p.ns));
    VKC_C y0 = src[base + j];
    VKC_C y1 = vkc_cmul(src[base + j + quarter], vkc_tw(step, half_n));
    VKC_C y2 = vkc_cmul(src[base + j + 2u * quarter], vkc_tw(2u * step, half_n));
    VKC_C y3 = vkc_cmul(src[base + j + 3u * quarter], vkc_tw(3u * step, half_n));
    VKC_C a0 = y0 + y2, a1 = y0 - y2, a2 = y1 + y3, d = y1 - y3;
    // multiply d by -i (forward) or +i (inverse)
    VKC_C a3 = p.inverse != 0u ? VKC_C(-d.y, d.x) : VKC_C(d.y, -d.x);
    uint o = base + ((j - k) << 2u) + k;
    VKC_R s = VKC_R(p.scale);
    dst[o] = (a0 + a2) * s;
    dst[o + p.ns] = (a1 + a3) * s;
    dst[o + 2u * p.ns] = (a0 - a2) * s;
    dst[o + 3u * p.ns] = (a1 - a3) * s;
}
#elif VKC_KERNEL == 1
// out[b*n + i] = x[b*n + i] * h[i] * scale
layout(std430, binding = 0) readonly buffer VkcX { VKC_C x[]; };
layout(std430, binding = 1) readonly buffer VkcH { VKC_C h[]; };
layout(std430, binding = 2) writeonly buffer VkcO { VKC_C o[]; };
layout(push_constant) uniform VkcPush { uint n; uint total; uint gx; float scale; } p;
void main() {
    uint lin = (gl_WorkGroupID.y * p.gx + gl_WorkGroupID.x) * 256u + gl_LocalInvocationID.x;
    if (lin >= p.total) return;
    o[lin] = vkc_cmul(x[lin], h[lin % p.n]) * VKC_R(p.scale);
}
#elif VKC_KERNEL == 2
// blocks[b*n + i] = (x[b*hop + i - overlap] or 0, 0): overlapped input blocks for overlap-save.
layout(std430, binding = 0) readonly buffer VkcX { VKC_R x[]; };
layout(std430, binding = 1) writeonly buffer VkcB { VKC_C blk[]; };
layout(push_constant) uniform VkcPush { uint n; uint total; uint gx; uint lx; uint hop; uint overlap; } p;
void main() {
    uint lin = (gl_WorkGroupID.y * p.gx + gl_WorkGroupID.x) * 256u + gl_LocalInvocationID.x;
    if (lin >= p.total) return;
    uint b = lin / p.n, i = lin - b * p.n;
    int idx = int(b * p.hop + i) - int(p.overlap);
    blk[lin] = VKC_C(idx >= 0 && idx < int(p.lx) ? x[idx] : VKC_R(0), VKC_R(0));
}
#else
// y[o] = re(blocks[(o / hop) * n + overlap + o % hop]): the samples of each block that are not circular wrap-around.
layout(std430, binding = 0) readonly buffer VkcB { VKC_C blk[]; };
layout(std430, binding = 1) writeonly buffer VkcY { VKC_R y[]; };
layout(push_constant) uniform VkcPush { uint n; uint total; uint gx; uint hop; uint overlap; } p;
void main() {
    uint lin = (gl_WorkGroupID.y * p.gx + gl_WorkGroupID.x) * 256u + gl_LocalInvocationID.x;
    if (lin >= p.total) return;
    uint b = lin / p.hop, j = lin - b * p.hop;
    y[lin] = blk[b * p.n + p.overlap + j].x;
}
#endif
#endif
