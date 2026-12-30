// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Evaluation of many points, several at a time (host only).
///
/// The weights of `point_packet` points are computed together: every step of the recursion is the
/// same operation on independent points, which compilers turn into SIMD instructions. The sums
/// over the coefficients are made point by point, since each point reads its own window, but over
/// four columns of the window at a time (`Vec4`). The operations and their order are those of
/// `evaluate`, `evaluate_with_gradient` and `evaluate_with_hessian`, so that the results are
/// bit-identical.

#include <cstddef>
#include <cstdint>

#include "bsi/detail/vec4.hpp"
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

/// The `Degree + 1` values of a window along one axis, in one or two `Vec4`.
template <class T, int Degree>
struct WindowRow {
    static constexpr int parts = Degree / 4 + 1;               ///< Number of `Vec4`.
    static constexpr int last = Degree + 1 - 4 * (parts - 1);  ///< Values in the last one.
    Vec4<T> v[parts];                                          ///< The values, then zeros.

    /// Read `p[0], p[Step], ...`.
    template <int Step = 1>
    static BSI_FORCE_INLINE WindowRow load(const T* p) noexcept {
        WindowRow r;
        if constexpr (parts == 2) r.v[0] = Vec4<T>::template load<4, Step>(p);
        r.v[parts - 1] = Vec4<T>::template load<last, Step>(p + 4 * (parts - 1) * Step);
        return r;
    }
};

/// Sums over the window of point `q`: `combine_rows` and `window_dot`, four columns at a time.
template <class T, int Degree, int Order>
BSI_FORCE_INLINE auto packet_sums(CoeffView<const T> c, const PacketWeights<T, Degree, Order>& px,
                                  const PacketWeights<T, Degree, Order>& py, int q) noexcept {
    using Row = WindowRow<T, Degree>;
    Vec4<T> a[Order + 1][Row::parts];
    for (int o = 0; o <= Order; ++o) {
        for (int i = 0; i < Row::parts; ++i) a[o][i] = Vec4<T>::zero();
    }
    for (int l = 0; l <= Degree; ++l) {
        const Row row = Row::load(&c.at(px.first[q], py.first[q] + l));
        for (int o = 0; o <= Order; ++o) {
            const Vec4<T> w = Vec4<T>::all(py.d[o][l][q]);
            for (int i = 0; i < Row::parts; ++i) {
                a[o][i] = Vec4<T>::mul_add(w, row.v[i], a[o][i]);
            }
        }
    }
    Row wx[Order + 1];
    for (int o = 0; o <= Order; ++o) wx[o] = Row::template load<point_packet>(&px.d[o][0][q]);
    const auto dot = [&](int ox, int oy) noexcept {
        Vec4<T> s = Vec4<T>::zero();
        for (int i = 0; i < Row::parts; ++i) s = Vec4<T>::mul_add(wx[ox].v[i], a[oy][i], s);
        return s.sum();
    };
    if constexpr (Order == 0) {
        return dot(0, 0);
    } else if constexpr (Order == 1) {
        return ValueAndGradient<T>{dot(0, 0), dot(1, 0), dot(0, 1)};
    } else {
        return ValueGradientHessian<T>{dot(0, 0), dot(1, 0), dot(0, 1),
                                       dot(2, 0), dot(1, 1), dot(0, 2)};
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
    const bool small = c.width <= max_packet_side && c.height <= max_packet_side;
    for (; small && n - k >= point_packet; k += point_packet) {
        if (packet_inside(c, xs + k, ys + k)) {
            const PacketWeights<T, Degree, Order> px(xs + k);
            const PacketWeights<T, Degree, Order> py(ys + k);
            for (int q = 0; q < point_packet; ++q) {
                store(k + static_cast<std::size_t>(q), packet_sums<T, Degree, Order>(c, px, py, q));
            }
        } else {
            for (std::size_t p = k; p < k + point_packet; ++p) {
                store(p, evaluate_point<T, Degree, Order>(c, xs[p], ys[p]));
            }
        }
    }
    for (; k < n; ++k) store(k, evaluate_point<T, Degree, Order>(c, xs[k], ys[k]));
}

}  // namespace bsi::detail

#undef BSI_FORCE_INLINE
