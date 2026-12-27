// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Recursive 1D B-spline prefilter (samples to coefficients) with mirror boundaries.
///
/// Implements the Unser / Thevenaz-Blu-Unser algorithm. The transfer function of the
/// prefilter, \f$H(z) = 1/B^n(z)\f$ with \f$B^n(z) = \sum_k \beta^n(k) z^{-k}\f$, is
/// \f$H(z) = \lambda \prod_i \frac{-z_i}{(1 - z_i z^{-1})(1 - z_i z)}\f$, with the poles
/// \f$z_i\f$ of `bsi::pole` and gain
/// \f$\lambda = \prod_i (1 - z_i)(1 - 1/z_i)\f$. The factor \f$-z_i\f$ comes from the
/// anti-causal recursion \f$c^-_k = z_i (c^-_{k+1} - c^+_k)\f$, whose transfer function is
/// \f$-z_i/(1 - z_i z)\f$. The DC gain is \f$H(1) = 1\f$, since each pole contributes
/// \f$(1-z_i)(1-1/z_i)(-z_i)/(1-z_i)^2 = 1\f$: constants are preserved. Each pole is applied as a
/// causal first-order recursion followed by an anti-causal one. Boundaries are whole-sample
/// symmetric without repeating the edge sample (period \f$2N-2\f$, see
/// `bsi::mirror_index`). Computation is always done in `double`.

#include <cmath>
#include <cstddef>

#include "bsi/config.hpp"
#include "bsi/kernel/fma.hpp"
#include "bsi/kernel/poles.hpp"

namespace bsi {

/// @addtogroup prefilter
/// @{

namespace detail {

/// Machine epsilon of `double`, as a literal (no `<limits>` in layer 0).
inline constexpr double prefilter_epsilon = 2.220446049250313e-16;

/// @brief Initial values of the causal recursion for mirror-extended columns, written to row 0.
///
/// If the truncation horizon \f$h = \lceil \log\varepsilon / \log|z| \rceil\f$ is shorter than
/// `height`, the truncated sum \f$c_0 + \sum_{k=1}^{h-1} z^k c_k\f$ is used; otherwise the exact
/// sum over the period-\f$(2n-2)\f$ extension is evaluated, with \f$n\f$ = `height`.
/// @param c First sample of the first column; row 0 receives \f$c^+_0\f$ of every column.
/// @param width Number of columns.
/// @param height Number of samples per column, at least 2.
/// @param stride Distance between consecutive rows, in elements.
/// @param z Pole, \f$-1 < z < 0\f$.
BSI_HOST_DEVICE inline void initial_causal(double* c, std::ptrdiff_t width, std::ptrdiff_t height,
                                           std::ptrdiff_t stride, double z) noexcept {
    const std::ptrdiff_t horizon =
        static_cast<std::ptrdiff_t>(std::ceil(std::log(prefilter_epsilon) / std::log(std::abs(z))));
    if (horizon < height) {
        double zk = z;
        for (std::ptrdiff_t k = 1; k < horizon; ++k) {
            const double* row = c + k * stride;
            for (std::ptrdiff_t i = 0; i < width; ++i) c[i] += zk * row[i];
            zk *= z;
        }
        return;
    }
    double zn = z;
    const double iz = 1.0 / z;
    double z2n = std::pow(z, static_cast<double>(height - 1));
    const double* last = c + (height - 1) * stride;
    for (std::ptrdiff_t i = 0; i < width; ++i) c[i] += z2n * last[i];
    z2n = z2n * z2n * iz;
    for (std::ptrdiff_t k = 1; k <= height - 2; ++k) {
        const double* row = c + k * stride;
        const double weight = zn + z2n;
        for (std::ptrdiff_t i = 0; i < width; ++i) c[i] += weight * row[i];
        zn *= z;
        z2n *= iz;
    }
    // Explicitly fused if the target can: otherwise the rounding would depend on whether the
    // compiler knows `zn` in advance, and so on the function this one is inlined into.
    const double norm = mul_add(-zn, zn, 1.0);
    for (std::ptrdiff_t i = 0; i < width; ++i) c[i] /= norm;
}

}  // namespace detail

/// @brief In-place prefilter of every column of a row-major block.
///
/// Column \f$i\f$ holds the `height` values `c[i], c[i + stride], ...`, replaced by the
/// coefficients \f$c_k\f$ such that \f$s(m) = \sum_k c_{\mathrm{mirror}(k)} \beta^n(m-k)\f$ equals
/// the original samples at every integer \f$m \in [0, \mathrm{height}-1]\f$. Each sample is first
/// multiplied by the gain \f$\lambda = \prod_i (1-z_i)(1-1/z_i)\f$, then for each pole \f$z_i\f$:
/// causal pass \f$c^+_k = c_k + z_i c^+_{k-1}\f$ and anti-causal pass
/// \f$c^-_k = z_i (c^-_{k+1} - c^+_k)\f$, with mirror initial conditions at both ends.
/// For degrees 0 and 1 the filter is the identity.
///
/// The recursions advance one whole row at a time: memory is read contiguously and the loop over
/// the columns, which are independent, can be vectorised.
///
/// @tparam Degree Spline degree in [0, 7].
/// @param c Pointer to the first sample; must be valid for `height` rows of `width` elements.
/// @param width Number of columns. If `width <= 0` nothing is done.
/// @param height Number of samples per column. If `height <= 1` the data is left unchanged.
/// @param stride Distance between consecutive rows, in elements; at least `width`. The elements
///        between two rows are neither read nor written.
template <int Degree>
BSI_HOST_DEVICE void prefilter_columns(double* c, std::ptrdiff_t width, std::ptrdiff_t height,
                                       std::ptrdiff_t stride) noexcept {
    if constexpr (pole_count<Degree> > 0) {
        if (width <= 0 || height <= 1) return;

        double lambda = 1.0;
        for (int p = 0; p < pole_count<Degree>; ++p) {
            const double z = pole<Degree>(p);
            lambda *= (1.0 - z) * (1.0 - 1.0 / z);
        }
        for (std::ptrdiff_t k = 0; k < height; ++k) {
            double* row = c + k * stride;
            for (std::ptrdiff_t i = 0; i < width; ++i) row[i] *= lambda;
        }

        for (int p = 0; p < pole_count<Degree>; ++p) {
            const double z = pole<Degree>(p);
            detail::initial_causal(c, width, height, stride, z);
            for (std::ptrdiff_t k = 1; k < height; ++k) {
                double* row = c + k * stride;
                const double* previous = row - stride;
                for (std::ptrdiff_t i = 0; i < width; ++i) row[i] += z * previous[i];
            }
            double* last = c + (height - 1) * stride;
            const double* before_last = last - stride;
            const double gain = z / detail::mul_add(z, z, -1.0);  // see initial_causal
            for (std::ptrdiff_t i = 0; i < width; ++i) {
                last[i] = gain * (z * before_last[i] + last[i]);
            }
            for (std::ptrdiff_t k = height - 2; k >= 0; --k) {
                double* row = c + k * stride;
                const double* next = row + stride;
                for (std::ptrdiff_t i = 0; i < width; ++i) row[i] = z * (next[i] - row[i]);
            }
        }
    } else {
        (void)c;
        (void)width;
        (void)height;
        (void)stride;
    }
}

/// @brief In-place prefilter of one line: turns samples into B-spline coefficients.
///
/// Same filter as `prefilter_columns`, applied to the `n` values
/// `c[0], c[step], ..., c[(n-1)*step]`.
///
/// @tparam Degree Spline degree in [0, 7].
/// @param c Pointer to the first sample; must be non-null and valid for `n` strided
///        elements when `n >= 2`.
/// @param n Number of samples. If `n <= 1` the data is left unchanged.
/// @param step Stride between consecutive samples, in elements (non-zero).
template <int Degree>
BSI_HOST_DEVICE void prefilter_line(double* c, std::ptrdiff_t n, std::ptrdiff_t step) noexcept {
    prefilter_columns<Degree>(c, 1, n, step);
}

/// @}

}  // namespace bsi
