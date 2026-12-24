// SPDX-License-Identifier: BSD-3-Clause
// Compile-only check of layer 0 in device code (CUDA and HIP): every public kernel is
// instantiated for every degree and both scalar types. Nothing is executed.

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include <cstddef>

#include "bsi/kernel/basis.hpp"
#include "bsi/kernel/evaluate.hpp"
#include "bsi/kernel/mirror.hpp"
#include "bsi/kernel/poles.hpp"
#include "bsi/kernel/prefilter.hpp"
#include "bsi/types.hpp"

namespace {

template <class T, int Degree>
__device__ void use_all_kernels(bsi::CoeffView<T> view, T x, T y, T* out, double* line) {
    const bsi::CoeffView<const T> c = view;
    const bsi::ValueAndGradient<T> vg = bsi::evaluate_with_gradient<T, Degree>(c, x, y);
    const bsi::ValueGradientHessian<T> vgh = bsi::evaluate_with_hessian<T, Degree>(c, x, y);
    const bsi::Folded<T> folded = bsi::fold_mirror(x, c.width);
    out[0] += bsi::evaluate<T, Degree>(c, x, y) + vg.dx + vgh.dxy + folded.x;

    T w[Degree + 1];
    T dw[Degree + 1];
    T ddw[Degree + 1];
    out[1] += static_cast<T>(bsi::weights<T, Degree>(x, w)) + w[0];
    out[2] += static_cast<T>(bsi::weights_and_derivatives<T, Degree>(x, w, dw)) + dw[0];
    out[3] +=
        static_cast<T>(bsi::weights_and_second_derivatives<T, Degree>(x, w, dw, ddw)) + ddw[0];
    out[4] += bsi::bspline<T, Degree>(x);
    out[5] += static_cast<T>(bsi::mirror_index(-3, c.width));

    bsi::prefilter_line<Degree>(line, c.width, 1);
    bsi::prefilter_columns<Degree>(line, c.width, c.height, c.width);
    bsi::fill_mirror_padding(view);
}

template <class T>
__device__ void use_all_degrees(bsi::CoeffView<T> view, T x, T y, T* out, double* line) {
    use_all_kernels<T, 0>(view, x, y, out, line);
    use_all_kernels<T, 1>(view, x, y, out, line);
    use_all_kernels<T, 2>(view, x, y, out, line);
    use_all_kernels<T, 3>(view, x, y, out, line);
    use_all_kernels<T, 4>(view, x, y, out, line);
    use_all_kernels<T, 5>(view, x, y, out, line);
    use_all_kernels<T, 6>(view, x, y, out, line);
    use_all_kernels<T, 7>(view, x, y, out, line);
}

static_assert(bsi::max_degree == 7, "instantiate the new degrees above");

}  // namespace

__global__ void bsi_compile_float(bsi::CoeffView<float> view, float x, float y, float* out,
                                  double* line) {
    use_all_degrees(view, x, y, out, line);
}

__global__ void bsi_compile_double(bsi::CoeffView<double> view, double x, double y, double* out,
                                   double* line) {
    use_all_degrees(view, x, y, out, line);
}
