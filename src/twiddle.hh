// SPDX-License-Identifier: AGPL-3.0-only
// Single-precision FFT twiddle table by octant symmetry.
//
// tw[m] = exp(-2 pi i m / n) for m < n/2, interleaved (re, im), each value the correctly rounded float of the long double value
// (first-octant values via double with a midpoint guard, see below). For n a multiple of 8, cos and sin are evaluated only for the angles of the first octant (m <= n/8); every
// other entry is the same long double value read from them by the identities cos(pi/2 - a) = sin a and
// cos(pi - a) = -cos a, so the table is 7 times cheaper to build. The entry m = n/4 is evaluated directly because the
// rounded angle 2 pi m / n is not exactly pi/2 and cos of it is -2.5e-20, not 0, in the original table.
//
// The result equals, bit for bit, the table made by evaluating cosl/sinl at every angle, for every n = 2^3 .. 2^24
// (checked exhaustively by test-vulkan-compute-engine/tests/twiddle_test.cc). It does NOT hold for double: there the
// two long double evaluations differ in about 0.1 % of the entries after rounding, so double keeps the direct form.
#pragma once
#include <cmath>
#include <cstddef>
#include <vector>

namespace vkc::detail {

// Returns false (and writes nothing) when n is not a multiple of 8 (or n < 16): the caller uses the direct form.
inline bool twiddles_f32_octant(std::size_t n, std::size_t count, float* t) {
    if (n < 16 || n % 8 != 0 || count > n / 2) return false;
    const long double two_pi = 2.0L * std::acos(-1.0L);
    const std::size_t q = n / 4, o = n / 8;
    // First-octant values: cos and sin are first taken in double (about 10 times cheaper than long double) and rounded to
    // float. The double value is within 4e-16 (relative) of the exact one, so its float rounding is the one the long double
    // value gets unless the value lies within 8e-16 of a rounding midpoint between two floats (about 3 in 100 million):
    // then the long double evaluation decides. The stored value is the float itself, widened.
    std::vector<float> c(o + 1), s(o + 1);
    auto f32 = [](double d, long double a, bool cosine) -> float {
        const float f = static_cast<float>(d);
        const float nb = std::nextafter(f, d > static_cast<double>(f) ? INFINITY : -INFINITY);
        const double mid = (static_cast<double>(f) + static_cast<double>(nb)) * 0.5;
        if (std::fabs(d - mid) <= 8e-16 * std::fabs(d)) return static_cast<float>(cosine ? std::cos(a) : std::sin(a));
        return f;
    };
    for (std::size_t m = 0; m <= o; ++m) {
        const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n);
        const double ad = static_cast<double>(a);
        c[m] = f32(std::cos(ad), a, true);
        s[m] = f32(std::sin(ad), a, false);
    }
    for (std::size_t m = 0; m < count; ++m) {
        float cc, ss;
        if (m == q) {
            const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n);
            cc = static_cast<float>(std::cos(a));
            ss = static_cast<float>(std::sin(a));
        } else if (m < q) {
            cc = m <= o ? c[m] : s[q - m];
            ss = m <= o ? s[m] : c[q - m];
        } else {  // q < m < n/2: angle pi - a, with a in (0, pi/2)
            const std::size_t r = 2 * q - m;
            cc = -(r <= o ? c[r] : s[q - r]);
            ss = r <= o ? s[r] : c[q - r];
        }
        t[2 * m] = cc;
        t[2 * m + 1] = -ss;
    }
    return true;
}

}  // namespace vkc::detail
