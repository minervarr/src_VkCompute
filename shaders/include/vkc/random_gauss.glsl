// SPDX-License-Identifier: AGPL-3.0-only
// Gaussian (mean 0, variance 1) from counter-based uniforms, Box-Muller with the library's own log, sqrt and
// sincos (phase in turns). Needs math64.glsl and random.glsl. Counter c uses stream positions 2c and 2c+1.
#ifndef VKC_RANDOM_GAUSS_GLSL
#define VKC_RANDOM_GAUSS_GLSL
#include "vkc/math64.glsl"
#include "vkc/random.glsl"
void vkc_random_gauss2(uint64_t key, uint64_t counter, out double g0, out double g1) {
    double u = (double(vkc_random_u64(key, 2ul * counter) >> 11) + 0.5lf) * 1.1102230246251565e-16lf;   // (0, 1)
    uint64_t phase = vkc_random_u64(key, 2ul * counter + 1ul);                                           // angle in turns
    double radius = vkc_sqrt(-2.0lf * vkc_log(u));
    double s, c;
    vkc_sincos_turns(phase, s, c);
    g0 = radius * c;
    g1 = radius * s;
}
#endif
