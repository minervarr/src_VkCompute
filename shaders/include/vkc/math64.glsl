// SPDX-License-Identifier: AGPL-3.0-only
// vkc math64: double-precision math built ONLY from add, multiply and fma (exactly rounded by IEEE 754 and
// required to be so by Vulkan for 64-bit add/mul), plus exact integer ops. No hardware division, square
// root or transcendental function is trusted, so the bits depend on the algorithm, not on the vendor.
// Every intermediate that must not be contracted or reassociated is declared `precise`.
// Needs shaderFloat64 and shaderInt64. Constants come from tools/gen/math64_coeffs.py.
#ifndef VKC_MATH64_GLSL
#define VKC_MATH64_GLSL
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "vkc/math64_consts.glsl"
#include "vkc/int128.glsl"

// ---- double-double (value = hi + lo, |lo| <= ulp(hi)/2) -------------------------------------------
struct vkc_dd { double hi, lo; };

vkc_dd vkc_two_sum(double a, double b) {
    precise double s = a + b;
    precise double bb = s - a;
    precise double t1 = s - bb;
    precise double t2 = a - t1;
    precise double t3 = b - bb;
    precise double e = t2 + t3;
    return vkc_dd(s, e);
}
vkc_dd vkc_fast_two_sum(double a, double b) {  // requires |a| >= |b|
    precise double s = a + b;
    precise double t = s - a;
    precise double e = b - t;
    return vkc_dd(s, e);
}
vkc_dd vkc_two_prod(double a, double b) {
    precise double p = a * b;
    double e = fma(a, b, -p);
    return vkc_dd(p, e);
}
vkc_dd vkc_dd_add(vkc_dd a, vkc_dd b) {
    vkc_dd s = vkc_two_sum(a.hi, b.hi);
    vkc_dd t = vkc_two_sum(a.lo, b.lo);
    precise double c = s.lo + t.hi;
    vkc_dd u = vkc_fast_two_sum(s.hi, c);
    precise double d = t.lo + u.lo;
    return vkc_fast_two_sum(u.hi, d);
}
vkc_dd vkc_dd_mul(vkc_dd a, vkc_dd b) {
    vkc_dd p = vkc_two_prod(a.hi, b.hi);
    precise double c1 = a.lo * b.hi;
    double c2 = fma(a.hi, b.lo, c1);
    precise double c3 = p.lo + c2;
    return vkc_fast_two_sum(p.hi, c3);
}

// ---- reciprocal, division, square root from fma only ---------------------------------------------
double vkc_recip(double d) {  // 1/d for normal d (|d| in [2^-1000, 2^1000]); seed + 4 Newton steps, error << 2^-60
    double a = abs(d);
    uint64_t bits = packUint2x32(unpackDouble2x32(a));
    double y = packDouble2x32(unpackUint2x32(0x7FDE623822FC16E6ul - bits));
    for (int i = 0; i < 4; ++i) {
        double e = fma(-a, y, 1.0lf);
        y = fma(y, e, y);
    }
    return d < 0.0lf ? -y : y;
}
double vkc_div(double a, double b) {  // a/b, one residual correction: correctly rounded except in rare ties
    double y = vkc_recip(b);
    precise double q = a * y;
    double r = fma(-b, q, a);
    return fma(r, y, q);
}
double vkc_sqrt(double a) {  // a > 0 normal; reciprocal square root Newton from a bit seed, then one residual step
    uint64_t bits = packUint2x32(unpackDouble2x32(a));
    double y = packDouble2x32(unpackUint2x32(0x5FE6EB50C7B537A9ul - (bits >> 1)));
    precise double ha = 0.5lf * a;
    for (int i = 0; i < 5; ++i) {
        precise double yy = y * y;
        double e = fma(-ha, yy, 0.5lf);
        y = fma(y, e, y);            // y <- y (3/2 - a y^2 / 2): Newton step for 1/sqrt(a)
    }
    precise double s = a * y;
    double r = fma(-s, s, a);
    precise double hy = 0.5lf * y;
    return fma(r, hy, s);
}

// ---- sin / cos of a PHASE in turns ---------------------------------------------------------------
// phase is an unsigned 64-bit integer: one full turn = 2^64. Integer wrap-around IS the reduction modulo a
// turn, so the argument is exact for any length of time; no pi appears until the final small angle.
void vkc_sincos_turns(uint64_t phase, out double s, out double c) {
    uint q = uint(phase >> 62);
    uint64_t f = phase & 0x3FFFFFFFFFFFFFFFul;
    bool swap = f >= 0x2000000000000000ul;
    uint64_t g = swap ? (0x4000000000000000ul - f) : f;            // 0 <= g <= 2^61: angle = g * (pi/2) * 2^-62
    double g_hi = double((g >> 31) << 31), g_lo = double(g & 0x7FFFFFFFul);   // both exact
    precise double p = g_hi * PI_2_62_HI;
    double e = fma(g_hi, PI_2_62_HI, -p);
    precise double t1 = g_hi * PI_2_62_LO;
    double t2 = fma(g_lo, PI_2_62_HI, t1);
    precise double lo = e + t2;
    precise double xh = p + lo;
    precise double dxh = xh - p;
    precise double xl = lo - dxh;                                  // angle = xh + xl, |xl| << ulp(xh)
    precise double z = xh * xh;
    double ps = VKC_SIN_C[7];
    for (int i = 6; i >= 0; --i) ps = fma(ps, z, VKC_SIN_C[i]);
    precise double xz = xh * z;
    double sx = fma(xz, ps, xh);
    double pc = VKC_COS_C[6];
    for (int i = 5; i >= 0; --i) pc = fma(pc, z, VKC_COS_C[i]);
    double cx = fma(z, fma(z, pc, -0.5lf), 1.0lf);
    double s0 = fma(xl, cx, sx);                                   // sin(xh + xl) = sin xh + xl cos xh
    double c0 = fma(-xl, sx, cx);
    if (swap) { double t = s0; s0 = c0; c0 = t; }
    if (q == 0u) { s = s0; c = c0; }
    else if (q == 1u) { s = c0; c = -s0; }
    else if (q == 2u) { s = -s0; c = -c0; }
    else { s = -c0; c = s0; }
}

// ---- exp / log ------------------------------------------------------------------------------------
double vkc_pow2(int k) { return packDouble2x32(uvec2(0u, uint(k + 1023) << 20)); }  // 2^k, -1022 <= k <= 1023

double vkc_exp(double x) {  // e^x; 0 for x <= -745, +inf for x >= 709.79; NaN not supported
    if (!(x > -745.0lf)) return 0.0lf;
    if (x > 709.78lf) return packDouble2x32(uvec2(0u, 0x7FF00000u));
    precise double xi = x * INV_LN2;
    double kf = roundEven(xi);
    double r = fma(-kf, LN2_HI, x);
    r = fma(-kf, LN2_LO, r);
    double p = VKC_EXP_C[11];
    for (int i = 10; i >= 0; --i) p = fma(p, r, VKC_EXP_C[i]);
    double er = fma(r, fma(r, p, 1.0lf), 1.0lf);
    int k = int(kf);
    int k1 = k / 2, k2 = k - k1;                                   // two exact scalings reach the subnormal range
    precise double v1 = er * vkc_pow2(k1);
    return v1 * vkc_pow2(k2);
}

double vkc_log(double x) {  // natural log of a positive normal number
    uvec2 w = unpackDouble2x32(x);
    int e = int((w.y >> 20) & 0x7FFu) - 1023;
    double m = packDouble2x32(uvec2(w.x, (w.y & 0x000FFFFFu) | 0x3FF00000u));      // [1, 2)
    if (m > 1.4142135623730951lf) { m = m * 0.5lf; e += 1; }                       // [sqrt(2)/2, sqrt 2)
    precise double f = m - 1.0lf;
    precise double den = 2.0lf + f;
    double s = vkc_div(f, den);
    precise double z = s * s;
    double p = VKC_LOG_C[9];
    for (int i = 8; i >= 0; --i) p = fma(p, z, VKC_LOG_C[i]);
    precise double s2 = 2.0lf * s;
    precise double t = s2 * z;
    double l = fma(t, p, s2);                                       // 2 atanh(s) = log m
    double ed = double(e);
    return fma(ed, LN2_HI, fma(ed, LN2_LO, l));
}
#endif
