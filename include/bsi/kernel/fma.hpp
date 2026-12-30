// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Explicit multiply-add shared by the layer-0 kernels.

#include <cmath>
#include <type_traits>

#include "bsi/config.hpp"

namespace bsi::detail {

/// @brief `a * b + c`, fused explicitly when the target has fast hardware FMA.
///
/// Making the fusion explicit (instead of leaving it to the compiler's floating-point
/// contraction) keeps the value accumulation of `evaluate` and `evaluate_with_gradient`
/// bit-identical: contraction and SLP vectorisation may otherwise treat the two kernels
/// differently (`-march=haswell -ffp-contract=fast`). `__FMA__` is tested too, because clang 18 on
/// Linux does not define `FP_FAST_FMA`: it would fuse this expression, but not the instructions of
/// `Vec4`. Without fast FMA it is a plain multiply-add, which no contraction can alter.
/// @tparam T Floating-point scalar type.
/// @param a First factor.
/// @param b Second factor.
/// @param c Addend.
/// @return `a * b + c`.
template <class T>
BSI_HOST_DEVICE inline T mul_add(T a, T b, T c) noexcept {
#if defined(FP_FAST_FMA) || defined(__FMA__)
    if constexpr (std::is_same_v<T, double>) {
        return std::fma(a, b, c);
    }
#endif
#if defined(FP_FAST_FMAF) || defined(__FMA__)
    if constexpr (std::is_same_v<T, float>) {
        return std::fmaf(a, b, c);
    }
#endif
    return a * b + c;
}

/// @brief `scale * a - scale * b`, rounded the same way wherever it is inlined.
///
/// GCC fuses one of the two products when the target has FMA, and the one it picks depends on the
/// surrounding code: the point-by-point and batch evaluations would differ in the last bit. The
/// fused product is therefore imposed there. Clang does not fuse across statements by default, and
/// imposing it would slow its point-by-point gradients down by up to 20 %; with
/// `-ffp-contract=fast` it does, and the last bits may then differ.
/// @tparam T Floating-point scalar type.
/// @param scale Common factor.
/// @param a First term.
/// @param b Second term.
/// @return The scaled difference.
template <class T>
BSI_HOST_DEVICE inline T scaled_difference(T scale, T a, T b) noexcept {
    const T lo = scale * b;
#if defined(__GNUC__) && !defined(__clang__)
    return mul_add(scale, a, -lo);
#else
    const T hi = scale * a;
    return hi - lo;
#endif
}

}  // namespace bsi::detail
