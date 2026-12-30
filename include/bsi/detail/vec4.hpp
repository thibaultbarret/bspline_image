// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Four values handled together, with SSE2 or AVX on x86 and plain loops elsewhere (host
/// only).
///
/// Every operation gives the same bits in all versions. `mul_add` is fused under the same
/// condition as `detail::mul_add` of layer 0.

#include <cmath>

#include "bsi/kernel/fma.hpp"

#if defined(__SSE2__) || defined(_M_X64)
#define BSI_VEC4_SSE2
#include <immintrin.h>
#endif

namespace bsi::detail {

/// @brief Four values of type `T`.
/// @tparam T Floating-point scalar type.
template <class T>
struct Vec4 {
    T v[4];  ///< The values.

    /// Four zeros.
    static Vec4 zero() noexcept { return {{T(0), T(0), T(0), T(0)}}; }
    /// Four copies of `x`.
    static Vec4 all(T x) noexcept { return {{x, x, x, x}}; }
    /// `p[0], p[Step], ...` for the first `N` values (1 to 4), then zeros. Reads nothing else.
    template <int N, int Step = 1>
    static Vec4 load(const T* p) noexcept {
        Vec4 r = zero();
        for (int i = 0; i < N; ++i) r.v[i] = p[i * Step];
        return r;
    }
    /// `a * b + c`, value by value.
    static Vec4 mul_add(Vec4 a, Vec4 b, Vec4 c) noexcept {
        Vec4 r;
        for (int i = 0; i < 4; ++i) r.v[i] = detail::mul_add(a.v[i], b.v[i], c.v[i]);
        return r;
    }
    /// `(v0 + v2) + (v1 + v3)`.
    T sum() const noexcept { return (v[0] + v[2]) + (v[1] + v[3]); }
};

#if defined(BSI_VEC4_SSE2)

/// `Vec4` of `float` in one SSE register.
template <>
struct Vec4<float> {
    __m128 v;  ///< The values.

    static Vec4 zero() noexcept { return {_mm_setzero_ps()}; }
    static Vec4 all(float x) noexcept { return {_mm_set1_ps(x)}; }
    template <int N, int Step = 1>
    static Vec4 load(const float* p) noexcept {
        if constexpr (N == 4 && Step == 1) {
            return {_mm_loadu_ps(p)};
        } else {
            return {_mm_set_ps(N > 3 ? p[N > 3 ? 3 * Step : 0] : 0.0F,
                               N > 2 ? p[N > 2 ? 2 * Step : 0] : 0.0F,
                               N > 1 ? p[N > 1 ? Step : 0] : 0.0F, p[0])};
        }
    }
    static Vec4 mul_add(Vec4 a, Vec4 b, Vec4 c) noexcept {
#if defined(FP_FAST_FMAF)
        return {_mm_fmadd_ps(a.v, b.v, c.v)};
#else
        return {_mm_add_ps(_mm_mul_ps(a.v, b.v), c.v)};
#endif
    }
    float sum() const noexcept {
        const __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
        return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
    }
};

#if defined(__AVX__)

/// `Vec4` of `double` in one AVX register.
template <>
struct Vec4<double> {
    __m256d v;  ///< The values.

    static Vec4 zero() noexcept { return {_mm256_setzero_pd()}; }
    static Vec4 all(double x) noexcept { return {_mm256_set1_pd(x)}; }
    template <int N, int Step = 1>
    static Vec4 load(const double* p) noexcept {
        if constexpr (N == 4 && Step == 1) {
            return {_mm256_loadu_pd(p)};
        } else {
            return {_mm256_set_pd(N > 3 ? p[N > 3 ? 3 * Step : 0] : 0.0,
                                  N > 2 ? p[N > 2 ? 2 * Step : 0] : 0.0,
                                  N > 1 ? p[N > 1 ? Step : 0] : 0.0, p[0])};
        }
    }
    static Vec4 mul_add(Vec4 a, Vec4 b, Vec4 c) noexcept {
#if defined(FP_FAST_FMA)
        return {_mm256_fmadd_pd(a.v, b.v, c.v)};
#else
        return {_mm256_add_pd(_mm256_mul_pd(a.v, b.v), c.v)};
#endif
    }
    double sum() const noexcept {
        const __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
    }
};

#else

/// `Vec4` of `double` in two SSE registers.
template <>
struct Vec4<double> {
    __m128d lo;  ///< Values 0 and 1.
    __m128d hi;  ///< Values 2 and 3.

    static Vec4 zero() noexcept { return {_mm_setzero_pd(), _mm_setzero_pd()}; }
    static Vec4 all(double x) noexcept { return {_mm_set1_pd(x), _mm_set1_pd(x)}; }
    template <int N, int Step = 1>
    static Vec4 load(const double* p) noexcept {
        return {pair<N, Step>(p), pair<N - 2, Step>(p + (N > 2 ? 2 * Step : 0))};
    }
    static Vec4 mul_add(Vec4 a, Vec4 b, Vec4 c) noexcept {
        return {_mm_add_pd(_mm_mul_pd(a.lo, b.lo), c.lo), _mm_add_pd(_mm_mul_pd(a.hi, b.hi), c.hi)};
    }
    double sum() const noexcept {
        const __m128d s = _mm_add_pd(lo, hi);
        return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
    }

private:
    template <int N, int Step>
    static __m128d pair([[maybe_unused]] const double* p) noexcept {
        if constexpr (N <= 0) {
            return _mm_setzero_pd();
        } else if constexpr (N == 1) {
            return _mm_load_sd(p);
        } else if constexpr (Step == 1) {
            return _mm_loadu_pd(p);
        } else {
            return _mm_loadh_pd(_mm_load_sd(p), p + Step);
        }
    }
};

#endif  // __AVX__
#endif  // BSI_VEC4_SSE2

}  // namespace bsi::detail

#undef BSI_VEC4_SSE2
