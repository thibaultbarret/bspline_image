<!-- SPDX-License-Identifier: BSD-3-Clause -->
# Using the kernels on a GPU

The library has no GPU code in v1, but layer 0 (`bsi/kernel/`) is written so that the
mathematics can be reused unchanged in CUDA or HIP kernels. Layer-0 functions operate on
plain views and scalars, allocate nothing, and are qualified with `BSI_HOST_DEVICE`, which
expands to `__host__ __device__` under CUDA (`__CUDACC__`) or HIP (`__HIPCC__`) and to
nothing otherwise.

CI compiles every kernel, for every degree in `float` and `double`, with `nvcc` (CUDA 12.0) and
`hipcc` (HIP 5.7); see `tests/gpu/compile_kernels.cu`. The kernels are not *executed* on a GPU
in CI: check the results on your own device.

## Functions to reuse

- {bsi}`bsi::evaluate` and {bsi}`bsi::evaluate_with_gradient`: full 2-D value, or value and gradient,
  from a {bsi}`bsi::CoeffView` over `const T` and a position.
- {bsi}`bsi::weights` and {bsi}`bsi::weights_and_derivatives`: the 1-D weights (and derivatives) and
  the index of the first coefficient, if you write your own evaluation loop.
- {bsi}`bsi::weights_and_second_derivatives`: the 1-D weights with their first and second
  derivatives, for a custom Hessian loop.
- {bsi}`bsi::evaluate_with_hessian`: full 2-D value, gradient and Hessian (`dxx`, `dxy`, `dyy`).
- {bsi}`bsi::fold_mirror` and {bsi}`bsi::mirror_index`: mirror folding of real and integer
  coordinates.

## Moving the coefficients

{bsi}`bsi::BSplineImage::coefficients` returns a {bsi}`bsi::CoeffView` (over `const T`) with the fields
`origin`, `width`, `height`, `stride` and `pad`. The storage is a padded row-major array of
`stride * (height + 2 * pad)` elements, and `origin` points at coefficient (0, 0) inside
it, `pad * stride + pad` elements after the start. To use it on a device:

1. Copy the whole padded storage (starting `pad * stride + pad` elements before `origin`)
   into device memory.
2. Rebuild a view on the device with the same `width`, `height`, `stride` and `pad`, and
   with `origin` pointing at the same offset inside the device buffer.
3. Call {bsi}`bsi::evaluate` (`evaluate<T, Degree>(view, x, y)`) from the kernel.

The padding (`pad` equal to {bsi}`bsi::required_pad` of the degree) already holds the mirrored coefficients,
so the device code needs no border handling beyond `fold_mirror`, which `evaluate` calls.

## The prefilter stays on the host

The prefilter ({bsi}`bsi::prefilter_line` along rows, {bsi}`bsi::prefilter_columns` along columns)
is a recursion that is sequential along each line.
In v1 it runs on the host, inside the {bsi}`bsi::BSplineImage` constructor, always in `double`.
Only the evaluation, which is independent per point, is meant for the device.
