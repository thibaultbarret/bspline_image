// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Separable 2-D B-spline evaluation (value, gradient and %Hessian) from a coefficient
/// array.
///
/// The interpolated function is
/// \f$f(x, y) = \sum_{i,j} c_{i,j}\, \beta^n(x - i)\, \beta^n(y - j)\f$ where only the
/// \f$(n+1)^2\f$ coefficients around \f$(x, y)\f$ contribute. Being separable, it is computed
/// by combining the \f$n+1\f$ rows with the weights along y, then the \f$n+1\f$ results with the
/// weights along x. Coordinates outside the
/// image are folded back with the mirror symmetry (see `fold_mirror`).

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "bsi/config.hpp"
#include "bsi/kernel/basis.hpp"
#include "bsi/kernel/fma.hpp"
#include "bsi/kernel/mirror.hpp"
#include "bsi/types.hpp"

namespace bsi {

/// @addtogroup evaluation
/// @{

/// @brief Padding (cells per side) a coefficient array needs for degree `Degree`.
///
/// For an image of \f$N\f$ samples along an axis, the interpolation window around a folded
/// coordinate in \f$[0, N-1]\f$ reaches at most \f$\lfloor n/2 \rfloor + 1\f$ cells beyond the
/// image.
/// @tparam Degree Spline degree \f$n\f$.
template <int Degree>
inline constexpr std::ptrdiff_t required_pad = Degree / 2 + 1;

namespace detail {

/// @brief A quiet NaN of type `T`, built with `std::nan` of `<cmath>` only.
/// @tparam T Floating-point scalar type.
/// @return A NaN value.
template <class T>
BSI_HOST_DEVICE inline T make_nan() noexcept {
    return static_cast<T>(std::nan(""));
}

/// @brief Combine the rows of the window: \f$a_{o,k} = \sum_l w_{o,l}\, c(i_0 + k, j_0 + l)\f$.
///
/// The columns are independent, so that the batch evaluation can compute four of them at a time.
/// @tparam T      Floating-point scalar type.
/// @tparam Degree Spline degree.
/// @tparam Count  Number of weight sets: the weights along y, then their derivatives.
/// @param c Coefficient view.
/// @param i0 First column of the window.
/// @param j0 First row of the window.
/// @param w Weight sets, `Degree + 1` values each.
/// @param[out] a The `Degree + 1` combined values of each set.
template <class T, int Degree, int Count>
BSI_HOST_DEVICE inline void combine_rows(CoeffView<const T> c, std::ptrdiff_t i0, std::ptrdiff_t j0,
                                         const T (&w)[Count][Degree + 1],
                                         T (&a)[Count][Degree + 1]) noexcept {
    for (int o = 0; o < Count; ++o) {
        for (int k = 0; k <= Degree; ++k) a[o][k] = T(0);
    }
    for (int l = 0; l <= Degree; ++l) {
        const T* row = &c.at(i0, j0 + l);
        for (int o = 0; o < Count; ++o) {
            for (int k = 0; k <= Degree; ++k) a[o][k] = mul_add(w[o][l], row[k], a[o][k]);
        }
    }
}

/// @brief \f$\sum_k w_k a_k\f$ over the window, summed in the order of the batch evaluation.
///
/// Terms `k` and `k + 4` are added first, then the four partial sums two by two: this is the order
/// of `Vec4`, and changing it here only would break the equality of the two evaluations.
/// @tparam T      Floating-point scalar type.
/// @tparam Degree Spline degree.
/// @param w Weights along x (or their derivatives), `Degree + 1` values.
/// @param a Combined rows, `Degree + 1` values.
/// @return The weighted sum.
template <class T, int Degree>
BSI_HOST_DEVICE inline T window_dot(const T* w, const T* a) noexcept {
    T s[4] = {T(0), T(0), T(0), T(0)};
    for (int k = 0; k <= Degree; ++k) s[k % 4] = mul_add(w[k], a[k], s[k % 4]);
    return (s[0] + s[2]) + (s[1] + s[3]);
}

/// @brief Fold a coordinate into \f$[0, n-1]\f$, skipping the floating-point fold when it is
///        already inside.
///
/// For \f$0 \le x \le n-1\f$ the fold is the identity with orientation \f$+1\f$ (this
/// includes `-0.0`, which folds to `+0.0` with the same weights), so `x` is returned as is.
/// Any other value (including NaN) goes through `fold_mirror`.
/// @tparam T Floating-point scalar type.
/// @param x Coordinate of any value.
/// @param n Number of samples.
/// @return Same result as `fold_mirror(x, n)` up to the sign of a zero.
/// @pre \f$n \ge 1\f$.
template <class T>
BSI_HOST_DEVICE inline Folded<T> fold_fast(T x, std::ptrdiff_t n) noexcept {
    if (x >= T(0) && x <= static_cast<T>(n - 1)) {
        return Folded<T>{x, T(1)};
    }
    return fold_mirror(x, n);
}

}  // namespace detail

/// @brief Evaluate the interpolated value at (x, y).
///
/// Non-finite coordinates give NaN (checked before any conversion to an integer).
///
/// @tparam T      Floating-point scalar type.
/// @tparam Degree Spline degree \f$n\f$.
/// @param c Coefficients (output of the prefilter), mirror padding filled.
/// @param x Column coordinate (any value, pixel centers at integers).
/// @param y Row coordinate.
/// @return The interpolated value, or NaN if `x` or `y` is not finite.
/// @pre `c.pad >= required_pad<Degree>`, padding filled by `fill_mirror_padding`,
///      `c.width >= 1`, `c.height >= 1`.
template <class T, int Degree>
BSI_HOST_DEVICE inline T evaluate(CoeffView<const T> c, T x, T y) noexcept {
    static_assert(std::is_floating_point_v<T>, "evaluate: T must be floating point");
    if (!std::isfinite(x) || !std::isfinite(y)) {
        return detail::make_nan<T>();
    }
    const Folded<T> fx = detail::fold_fast(x, c.width);
    const Folded<T> fy = detail::fold_fast(y, c.height);

    T wx[Degree + 1];
    T wy[1][Degree + 1];
    const std::ptrdiff_t i0 = weights<T, Degree>(fx.x, wx);
    const std::ptrdiff_t j0 = weights<T, Degree>(fy.x, wy[0]);

    T a[1][Degree + 1];
    detail::combine_rows<T, Degree, 1>(c, i0, j0, wy, a);
    return detail::window_dot<T, Degree>(wx, a[0]);
}

/// @brief Evaluate the interpolated value and its gradient at (x, y).
///
/// Shares the weight computation between value and gradient. With \f$a_k\f$ the rows
/// combined with the weights along y and \f$a'_k\f$ with their derivatives:
/// \f$f = \sum_k w^x_k a_k\f$, \f$\partial_x f = s_x \sum_k dw^x_k a_k\f$ and
/// \f$\partial_y f = s_y \sum_k w^x_k a'_k\f$, where \f$s_x, s_y = \pm 1\f$ are the fold
/// orientations. The returned `value` is bit-identical to `evaluate`.
///
/// Non-finite coordinates give NaN for the value and both derivatives.
///
/// @tparam T      Floating-point scalar type.
/// @tparam Degree Spline degree \f$n\f$.
/// @param c Coefficients (output of the prefilter), mirror padding filled.
/// @param x Column coordinate.
/// @param y Row coordinate.
/// @return `{value, dx, dy}`; all NaN if `x` or `y` is not finite.
/// @pre `c.pad >= required_pad<Degree>`, padding filled by `fill_mirror_padding`,
///      `c.width >= 1`, `c.height >= 1`.
template <class T, int Degree>
BSI_HOST_DEVICE inline ValueAndGradient<T> evaluate_with_gradient(CoeffView<const T> c, T x,
                                                                  T y) noexcept {
    static_assert(std::is_floating_point_v<T>, "evaluate_with_gradient: T must be floating point");
    if (!std::isfinite(x) || !std::isfinite(y)) {
        const T nan = detail::make_nan<T>();
        return ValueAndGradient<T>{nan, nan, nan};
    }
    const Folded<T> fx = detail::fold_fast(x, c.width);
    const Folded<T> fy = detail::fold_fast(y, c.height);

    T wx[Degree + 1];
    T dwx[Degree + 1];
    T wy[2][Degree + 1];
    const std::ptrdiff_t i0 = weights_and_derivatives<T, Degree>(fx.x, wx, dwx);
    const std::ptrdiff_t j0 = weights_and_derivatives<T, Degree>(fy.x, wy[0], wy[1]);

    T a[2][Degree + 1];
    detail::combine_rows<T, Degree, 2>(c, i0, j0, wy, a);
    const T value = detail::window_dot<T, Degree>(wx, a[0]);
    const T sum_dx = detail::window_dot<T, Degree>(dwx, a[0]);
    const T sum_dy = detail::window_dot<T, Degree>(wx, a[1]);
    return ValueAndGradient<T>{value, fx.sign * sum_dx, fy.sign * sum_dy};
}

/// @brief Evaluate the interpolated value, gradient and %Hessian at (x, y).
///
/// Extends `evaluate_with_gradient` with the second derivatives. With \f$a_k\f$, \f$a'_k\f$
/// and \f$a''_k\f$ the rows combined with the weights along y and with their first and second
/// derivatives: \f$\partial_{xx} f = \sum_k ddw^x_k a_k\f$,
/// \f$\partial_{xy} f = s_x s_y \sum_k dw^x_k a'_k\f$ and
/// \f$\partial_{yy} f = \sum_k w^x_k a''_k\f$, where \f$s_x, s_y = \pm 1\f$ are the fold
/// orientations (second derivatives along one axis are even under the mirror fold). The
/// returned `value`, `dx` and `dy` are bit-identical to `evaluate_with_gradient`.
///
/// For degrees 0 to 2 the %Hessian is exact for the piecewise representation: 0 for degree 0;
/// for degree 1 (bilinear) \f$\partial_{xx} = \partial_{yy} = 0\f$ and \f$\partial_{xy}\f$ is
/// piecewise constant and generally non-zero; piecewise constant for degree 2 (right
/// derivative at the knots, in folded coordinates). Degrees >= 3 give a continuous Hessian.
///
/// Non-finite coordinates give NaN for all six outputs.
///
/// @tparam T      Floating-point scalar type.
/// @tparam Degree Spline degree \f$n\f$.
/// @param c Coefficients (output of the prefilter), mirror padding filled.
/// @param x Column coordinate.
/// @param y Row coordinate.
/// @return `{value, dx, dy, dxx, dxy, dyy}`; all NaN if `x` or `y` is not finite.
/// @pre `c.pad >= required_pad<Degree>`, padding filled by `fill_mirror_padding`,
///      `c.width >= 1`, `c.height >= 1`.
template <class T, int Degree>
BSI_HOST_DEVICE inline ValueGradientHessian<T> evaluate_with_hessian(CoeffView<const T> c, T x,
                                                                     T y) noexcept {
    static_assert(std::is_floating_point_v<T>, "evaluate_with_hessian: T must be floating point");
    if (!std::isfinite(x) || !std::isfinite(y)) {
        const T nan = detail::make_nan<T>();
        return ValueGradientHessian<T>{nan, nan, nan, nan, nan, nan};
    }
    const Folded<T> fx = detail::fold_fast(x, c.width);
    const Folded<T> fy = detail::fold_fast(y, c.height);

    T wx[Degree + 1];
    T dwx[Degree + 1];
    T ddwx[Degree + 1];
    T wy[3][Degree + 1];
    const std::ptrdiff_t i0 = weights_and_second_derivatives<T, Degree>(fx.x, wx, dwx, ddwx);
    const std::ptrdiff_t j0 = weights_and_second_derivatives<T, Degree>(fy.x, wy[0], wy[1], wy[2]);

    T a[3][Degree + 1];
    detail::combine_rows<T, Degree, 3>(c, i0, j0, wy, a);
    const T value = detail::window_dot<T, Degree>(wx, a[0]);
    const T sum_dx = detail::window_dot<T, Degree>(dwx, a[0]);
    const T sum_dy = detail::window_dot<T, Degree>(wx, a[1]);
    const T sum_dxx = detail::window_dot<T, Degree>(ddwx, a[0]);
    const T sum_dxy = detail::window_dot<T, Degree>(dwx, a[1]);
    const T sum_dyy = detail::window_dot<T, Degree>(wx, a[2]);
    return ValueGradientHessian<T>{
        value, fx.sign * sum_dx, fy.sign * sum_dy, sum_dxx, fx.sign * fy.sign * sum_dxy, sum_dyy};
}

/// @}

}  // namespace bsi
