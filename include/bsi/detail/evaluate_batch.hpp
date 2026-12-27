// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Evaluation of many points, several at a time (host only).
///
/// The weights of `point_packet` points are computed together: every step of the recursion is the
/// same operation on independent points, which compilers turn into SIMD instructions. The sums
/// over the coefficients stay point by point, since each point reads its own window. The
/// operations and their order are those of `evaluate`, `evaluate_with_gradient` and
/// `evaluate_with_hessian`, so that the results are bit-identical.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "bsi/kernel/basis.hpp"
#include "bsi/kernel/evaluate.hpp"
#include "bsi/kernel/fma.hpp"
#include "bsi/types.hpp"

/// Force inlining: past degree 3 clang otherwise keeps calls that prevent the vectorisation.
#if defined(_MSC_VER) && !defined(__clang__)
#define BSI_FORCE_INLINE __forceinline
#else
#define BSI_FORCE_INLINE inline __attribute__((always_inline))
#endif

namespace bsi::detail {

/// Number of points whose weights are computed together.
inline constexpr int point_packet = 8;

/// Largest image side handled by packets: coordinates then fit in a 32-bit integer.
inline constexpr std::ptrdiff_t max_packet_side = std::ptrdiff_t{1} << 30;

#if defined(__AVX__)
inline constexpr bool has_avx = true;
#else
inline constexpr bool has_avx = false;
#endif

/// @brief True where packets are used; elsewhere `evaluate_batch` evaluates point by point.
///
/// The exceptions were at least 10 % slower with packets on one of the compilers measured (see
/// bench/RESULTS.md): values at degree 1, whose weights cost almost nothing, %Hessians at degree
/// 7, and gradients in `double` from degree 5 when only two values fit in a SIMD register.
/// @tparam Order Highest derivative: 0, 1 or 2.
template <class T, int Degree, int Order>
inline constexpr bool use_packets =
    !(Order == 0 && Degree == 1) && !(Order == 2 && Degree == 7) &&
    (has_avx || !(Order == 1 && Degree >= 5 && std::is_same_v<T, double>));

/// One value per point of a packet.
template <class T>
using Lanes = T[point_packet];

/// `raise_degree` for a packet: `v[j][q]` is the value `j` of point `q`.
template <class T, int From, int To>
BSI_FORCE_INLINE void raise_degree_packet([[maybe_unused]] const Lanes<T>& t,
                                          [[maybe_unused]] Lanes<T>* v) noexcept {
    if constexpr (From < To) {
        constexpr int m = From + 1;
        for (int q = 0; q < point_packet; ++q) v[m][q] = T(0);
        for (int j = m; j >= 1; --j) {
            for (int q = 0; q < point_packet; ++q) {
                const T s = t[q] + T(j);
                v[j][q] = mul_add(s, v[j][q], (T(m + 1) - s) * v[j - 1][q]);
            }
        }
        for (int q = 0; q < point_packet; ++q) v[0][q] = t[q] * v[0][q];
        raise_degree_packet<T, m, To>(t, v);
    }
}

/// @brief Weights of a packet along one axis, and their derivatives up to `Order`.
/// @tparam T Floating-point scalar type.
/// @tparam Degree Spline degree.
/// @tparam Order Highest derivative: 0, 1 or 2.
template <class T, int Degree, int Order>
struct PacketWeights {
    std::ptrdiff_t first[point_packet];  ///< First index of the window of each point.
    Lanes<T> d[Order + 1][Degree + 1];   ///< `d[o][k][q]`: derivative `o`, weight `k`, point `q`.

    /// @param x Coordinates, all in \f$[0, N-1]\f$ with \f$N \le\f$ `max_packet_side`.
    BSI_FORCE_INLINE explicit PacketWeights(const T* x) noexcept {
        Lanes<T> t;
        Lanes<T> v[Degree + 1];
        for (int q = 0; q < point_packet; ++q) {
            // x >= 0: the conversion truncates like floor. Adding 0 turns -0.0 into +0.0.
            constexpr T shift = Degree % 2 == 1 ? T(0) : T(0.5);
            const auto cell = static_cast<std::int32_t>(x[q] + shift);
            t[q] = x[q] - static_cast<T>(cell) + shift;
            first[q] = static_cast<std::ptrdiff_t>(cell) - Degree / 2;
            v[0][q] = T(1);
        }
        if constexpr (Order >= 2 && Degree >= 2) {
            raise_degree_packet<T, 0, Degree - 2>(t, v);
            second_derivatives(v);
            raise_degree_packet<T, Degree - 2, Degree - 1>(t, v);
        } else if constexpr (Degree >= 1) {
            raise_degree_packet<T, 0, Degree - 1>(t, v);
        }
        if constexpr (Order >= 1) derivatives(v);
        if constexpr (Degree >= 1) raise_degree_packet<T, Degree - 1, Degree>(t, v);
        constexpr T scale = T(1) / T(factorial(Degree));
        for (int k = 0; k <= Degree; ++k) {
            for (int q = 0; q < point_packet; ++q) d[0][k][q] = scale * v[Degree - k][q];
        }
        if constexpr (Order >= 2 && Degree < 2) {
            for (int k = 0; k <= Degree; ++k) {
                for (int q = 0; q < point_packet; ++q) d[2][k][q] = T(0);
            }
        }
    }

    /// Copy the weights (or derivatives) `o` of point `q` to `w`.
    BSI_FORCE_INLINE void copy(int o, int q, T* w) const noexcept {
        for (int k = 0; k <= Degree; ++k) w[k] = d[o][k][q];
    }

private:
    /// `derivatives_from_values` for a packet.
    BSI_FORCE_INLINE void derivatives(const Lanes<T>* v) noexcept {
        for (int k = 0; k <= Degree; ++k) {
            [[maybe_unused]] const int j = Degree - k;
            for (int q = 0; q < point_packet; ++q) {
                if constexpr (Degree == 0) {
                    d[1][k][q] = T(0);
                } else {
                    constexpr T scale = T(1) / T(factorial(Degree - 1));
                    const T hi = (j < Degree) ? v[j][q] : T(0);
                    const T lo = (j >= 1) ? v[j - 1][q] : T(0);
                    d[1][k][q] = scaled_difference(scale, hi, lo);
                }
            }
        }
    }

    /// `second_derivatives_from_values` for a packet.
    BSI_FORCE_INLINE void second_derivatives(const Lanes<T>* v) noexcept {
        constexpr T scale = T(1) / T(factorial(Degree - 2));
        for (int k = 0; k <= Degree; ++k) {
            const int j = Degree - k;
            for (int q = 0; q < point_packet; ++q) {
                const T c0 = (j <= Degree - 2) ? v[j][q] : T(0);
                const T c1 = (j >= 1 && j - 1 <= Degree - 2) ? v[j - 1][q] : T(0);
                const T c2 = (j >= 2) ? v[j - 2][q] : T(0);
                d[2][k][q] = scale * (c0 - T(2) * c1 + c2);
            }
        }
    }
};

/// Evaluate one point: value (`Order` 0), with gradient (1), with gradient and %Hessian (2).
template <class T, int Degree, int Order>
inline auto evaluate_point(CoeffView<const T> c, T x, T y) noexcept {
    if constexpr (Order == 0) {
        return evaluate<T, Degree>(c, x, y);
    } else if constexpr (Order == 1) {
        return evaluate_with_gradient<T, Degree>(c, x, y);
    } else {
        return evaluate_with_hessian<T, Degree>(c, x, y);
    }
}

/// Sums over the window of point `q`, in the order of the point-by-point functions.
template <class T, int Degree, int Order>
BSI_FORCE_INLINE auto packet_sums(CoeffView<const T> c, const PacketWeights<T, Degree, Order>& px,
                                  const PacketWeights<T, Degree, Order>& py, int q) noexcept {
    T wx[Order + 1][Degree + 1];
    T wy[Order + 1][Degree + 1];
    for (int o = 0; o <= Order; ++o) {
        px.copy(o, q, wx[o]);
        py.copy(o, q, wy[o]);
    }
    const std::ptrdiff_t i0 = px.first[q];
    const std::ptrdiff_t j0 = py.first[q];
    T value = T(0), dx = T(0), dy = T(0), dxx = T(0), dxy = T(0), dyy = T(0);
    for (int l = 0; l <= Degree; ++l) {
        const T r = row_sum<T, Degree>(c, i0, j0 + l, wx[0]);
        value = mul_add(wy[0][l], r, value);
        if constexpr (Order >= 1) {
            const T r_dx = row_sum<T, Degree>(c, i0, j0 + l, wx[1]);
            dy = mul_add(wy[1][l], r, dy);
            dx = mul_add(wy[0][l], r_dx, dx);
            if constexpr (Order >= 2) {
                const T r_dxx = row_sum<T, Degree>(c, i0, j0 + l, wx[2]);
                dyy = mul_add(wy[2][l], r, dyy);
                dxy = mul_add(wy[1][l], r_dx, dxy);
                dxx = mul_add(wy[0][l], r_dxx, dxx);
            }
        }
    }
    if constexpr (Order == 0) {
        return value;
    } else if constexpr (Order == 1) {
        return ValueAndGradient<T>{value, dx, dy};
    } else {
        return ValueGradientHessian<T>{value, dx, dy, dxx, dxy, dyy};
    }
}

/// True if the `point_packet` points are all inside the image (false for NaN).
template <class T>
inline bool packet_inside(CoeffView<const T> c, const T* x, const T* y) noexcept {
    const T x_max = static_cast<T>(c.width - 1);
    const T y_max = static_cast<T>(c.height - 1);
    int inside = 1;
    for (int q = 0; q < point_packet; ++q) {
        inside &= static_cast<int>(x[q] >= T(0)) & static_cast<int>(x[q] <= x_max) &
                  static_cast<int>(y[q] >= T(0)) & static_cast<int>(y[q] <= y_max);
    }
    return inside != 0;
}

/// @brief Evaluate `n` points and pass each result to `store(k, result)`.
///
/// `store` may overwrite `xs[k]` and `ys[k]`: the coordinates of a packet are read before its
/// results are stored.
/// @tparam Order 0, 1 or 2, see `evaluate_point`.
template <class T, int Degree, int Order, class Store>
void evaluate_batch(CoeffView<const T> c, const T* xs, const T* ys, std::size_t n, Store store) {
    std::size_t k = 0;
    if constexpr (use_packets<T, Degree, Order>) {
        const bool small = c.width <= max_packet_side && c.height <= max_packet_side;
        for (; small && n - k >= point_packet; k += point_packet) {
            if (packet_inside(c, xs + k, ys + k)) {
                const PacketWeights<T, Degree, Order> px(xs + k);
                const PacketWeights<T, Degree, Order> py(ys + k);
                for (int q = 0; q < point_packet; ++q) {
                    store(k + static_cast<std::size_t>(q),
                          packet_sums<T, Degree, Order>(c, px, py, q));
                }
            } else {
                for (std::size_t p = k; p < k + point_packet; ++p) {
                    store(p, evaluate_point<T, Degree, Order>(c, xs[p], ys[p]));
                }
            }
        }
    }
    for (; k < n; ++k) store(k, evaluate_point<T, Degree, Order>(c, xs[k], ys[k]));
}

}  // namespace bsi::detail

#undef BSI_FORCE_INLINE
