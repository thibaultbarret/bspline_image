<!-- SPDX-License-Identifier: BSD-3-Clause -->
bspline_image API reference {#mainpage}
=======================================

Sub-pixel values, gradients and Hessians of grey-level images, by B-spline interpolation of degree
0 to 7. This is the C++ reference; the [documentation site](../index.html) has the installation,
the [user guide](../user_guide.html), the [theory](../theory.html), executed
[examples](../examples/index.html) and the Python interface.

## Quick start

Include `bsi/bsi.hpp` to get everything.

@snippet quickstart.cpp fixed degree

## Where to look

| You want to | Use |
|---|---|
| interpolate an image, degree known at compile time | `bsi::BSplineImage` |
| choose the degree at run time | `bsi::AnyBSplineImage` |
| evaluate many points | the batch methods, e.g. `bsi::BSplineImage::values_and_gradients` |
| evaluate in a CUDA or HIP kernel | @ref evaluation, on a `bsi::CoeffView` |
| build something else from the weights or the prefilter | @ref basis, @ref prefilter |

## Conventions

- **Coordinates.** Pixel (i, j) sits at (x = i, y = j): x is the column, y the row.
- **Outside the image.** Coordinates are folded back by mirror symmetry about the first and last
  pixels, without repeating them (``mode='mirror'`` in SciPy). See @ref mirror.
- **Not finite.** A NaN or infinite coordinate gives NaN results.
- **Errors.** Constructors and batch methods throw `std::invalid_argument` on invalid arguments.
  Point evaluation and the @ref kernel never throw.
- **Threads.** Evaluation methods are `const` and share no hidden state: any number of threads may
  read the same object. The library starts no thread itself.
