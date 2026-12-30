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

- **Coordinates.** x is the column index and grows to the right, y is the row index and grows
  downwards. (0, 0) is the centre of the first pixel. See @ref image_axes.
- **Outside the image.** Coordinates are folded back by mirror symmetry about the first and last
  pixels, without repeating them (``mode='mirror'`` in SciPy). See @ref mirror.
- **Not finite.** A NaN or infinite coordinate gives NaN results.
- **Errors.** Constructors and batch methods throw `std::invalid_argument` on invalid arguments.
  Point evaluation and the @ref kernel never throw.
- **Threads.** Evaluation methods are `const` and share no hidden state: any number of threads may
  read the same object. The library starts threads only if you pass
  `n_threads` greater than 1.

## Code map

@dotfile code_map.dot "Headers, their main functions, and the calls between them"

Each box is a header, in blue the classes, in green the @ref kernel and in grey the internal code.
Hover a name to read what it does, click it to go there. An arrow is a call, made directly or
through helpers of the same header; a shaded bar groups methods that make the same calls. Calls
inside a header are not drawn. `types.hpp` (the views and results), `config.hpp` and
`kernel/fma.hpp` (multiply-add) are used almost everywhere and left out.

## Call graphs

The description of a function ends with the graphs of the functions it calls and of its callers.
Names work as in the map above. The internal functions (`bsi::detail`)
are left out, and so are the calls that go through them, such as those of the batch methods.

## Image axes {#image_axes}

@dotfile image_axes.dot "Axes of a 4 x 3 image (width 4, height 3); the dots are the pixel centres"

Along a row, x varies and y is fixed, so the row index is y. Every function takes x first, then y,
and derivatives come in the same order (`dx`, then `dy`). The storage is row-major: pixel (x, y) is
`data[y * stride + x]`.
