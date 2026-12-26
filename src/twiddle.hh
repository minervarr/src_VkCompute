// SPDX-License-Identifier: AGPL-3.0-only
// Single-precision FFT twiddle table by octant symmetry.
//
// tw[m] = exp(-2 pi i m / n) for m < n/2, interleaved (re, im), each value computed in long double and rounded once to
// float. For n a multiple of 8, cos and sin are evaluated only for the angles of the first octant (m <= n/8); every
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
    std::vector<long double> c(o + 1), s(o + 1);
    for (std::size_t m = 0; m <= o; ++m) {
        const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n);
        c[m] = std::cos(a);
        s[m] = std::sin(a);
    }
    for (std::size_t m = 0; m < count; ++m) {
        long double cc, ss;
        if (m == q) {
            const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n);
            cc = std::cos(a);
            ss = std::sin(a);
        } else if (m < q) {
            cc = m <= o ? c[m] : s[q - m];
            ss = m <= o ? s[m] : c[q - m];
        } else {  // q < m < n/2: angle pi - a, with a in (0, pi/2)
            const std::size_t r = 2 * q - m;
            cc = -(r <= o ? c[r] : s[q - r]);
            ss = r <= o ? s[r] : c[q - r];
        }
        t[2 * m] = static_cast<float>(cc);
        t[2 * m + 1] = static_cast<float>(-ss);
    }
    return true;
}

}  // namespace vkc::detail
