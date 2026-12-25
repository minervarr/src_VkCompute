// SPDX-License-Identifier: AGPL-3.0-only
// vkc random: stateless counter-based random numbers. (key, counter) -> value, nothing else; the same pair
// gives the same bits on any device, in any order of evaluation, so results never depend on how the work is
// split among threads. 64-bit integer mixing only (SplitMix64 finalizer, own derivation in docs/05).
#ifndef VKC_RANDOM_GLSL
#define VKC_RANDOM_GLSL
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

uint64_t vkc_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}
uint64_t vkc_random_u64(uint64_t key, uint64_t counter) {
    return vkc_mix64(key + counter * 0x9E3779B97F4A7C15ul);
}
// Uniform in [0, 1) with 53 random bits (every value exactly representable).
double vkc_random_unit(uint64_t key, uint64_t counter) {
    return double(vkc_random_u64(key, counter) >> 11) * 1.1102230246251565e-16lf;
}
#endif
