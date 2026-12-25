// SPDX-License-Identifier: AGPL-3.0-only
// vkc int128: 128-bit unsigned integers on two 64-bit halves. Exact integer arithmetic, identical on any device
// with shaderInt64 (no floating point involved). Included by math64.glsl; usable on its own.
#ifndef VKC_INT128_GLSL
#define VKC_INT128_GLSL
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

struct vkc_u128 { uint64_t lo, hi; };

vkc_u128 vkc_add128(vkc_u128 a, vkc_u128 b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t carry = lo < a.lo ? 1ul : 0ul;
    return vkc_u128(lo, a.hi + b.hi + carry);
}
vkc_u128 vkc_sub128(vkc_u128 a, vkc_u128 b) {
    uint64_t borrow = a.lo < b.lo ? 1ul : 0ul;
    return vkc_u128(a.lo - b.lo, a.hi - b.hi - borrow);
}
vkc_u128 vkc_mul64(uint64_t a, uint64_t b) {  // full 64x64 -> 128 product
    const uint64_t M = 0xFFFFFFFFul;
    uint64_t a0 = a & M, a1 = a >> 32, b0 = b & M, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & M) + (p10 & M);
    return vkc_u128((p00 & M) | (mid << 32), p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32));
}
vkc_u128 vkc_shl128(vkc_u128 a, uint n) {  // 0 <= n < 128
    if (n == 0u) return a;
    if (n >= 64u) return vkc_u128(0ul, a.lo << (n - 64u));
    return vkc_u128(a.lo << n, (a.hi << n) | (a.lo >> (64u - n)));
}
vkc_u128 vkc_shr128(vkc_u128 a, uint n) {  // 0 <= n < 128
    if (n == 0u) return a;
    if (n >= 64u) return vkc_u128(a.hi >> (n - 64u), 0ul);
    return vkc_u128((a.lo >> n) | (a.hi << (64u - n)), a.hi >> n);
}

#endif
