<!-- SPDX-License-Identifier: BSD-3-Clause -->
# User guide

## The three layers

- **Layer 0** (`bsi/kernel/`) holds free functions on plain views, usable on host and
  device (`BSI_HOST_DEVICE`); see {doc}`gpu`.
- **Layer 1** is {bsi}`bsi::BSplineImage`, an owning interpolator whose degree is a
  compile-time parameter.
- **Layer 2** is {bsi}`bsi::AnyBSplineImage`, a facade with a runtime degree and a
  `visit()` escape hatch for hot loops.

The Python class `bspline_image.BSplineImage` wraps layer 2
({bsi}`bsi::AnyBSplineImage`) behind a runtime-degree interface.

## Degrees and boundaries

Degrees 0 to 7 are supported, odd and even. For degree $n$, evaluation reads
$(n+1)^2$ coefficients.

| Degree | Interpolant | Prefilter | Poles | Support (samples) |
|---|---|---|---|---|
| 0 | nearest neighbour | no | 0 | 1 x 1 |
| 1 | bilinear | no | 0 | 2 x 2 |
| 2 to 7 | B-spline | yes | degree / 2 (integer division) | (degree + 1) x (degree + 1) |

The prefilter turns the samples into B-spline coefficients once, at construction (see
{doc}`theory`). Boundaries are mirrored: coordinates outside the image are folded back
by symmetry.

## Pixels and coordinates

Supported pixel types are `std::uint8_t`, `std::uint16_t`, `float` and `double`. A
{bsi}`bsi::ImageView` describes row-major data with a width, a height and a stride.

x is the **column index** and grows to the right; y is the **row index** and grows downwards:

```{graphviz} ../figures/image_axes.dot
:caption: Axes of a 4 x 3 image (width 4, height 3). The dots are the pixel centres.
:alt: Grid of 4 columns and 3 rows, x to the right, y downwards, pixel P at x = 2 and y = 1
```

Along a row, x varies and y is fixed: this is why the row index is y. Every method takes x
first, then y, and derivatives come in the same order (`dx`, then `dy`). Only direct access to
the array is reversed, because numpy indexes the row first:

```python
img[1, 2]                   # img[y, x]: row 1, column 2, the pixel P
spline.value(2, 1)          # value(x, y): the same pixel
height, width = img.shape
```

These are the axes of `matplotlib.pyplot.imshow` with its default settings. Two
differences are possible with other tools:

- **y axis upwards**, as in most finite element models: use
  `y_up = (height - 1) - y`, and change the sign of `dy`, `dxy` and vertical displacements.
- **Origin at the corner of the first pixel**: here (0, 0) is its centre. Subtract 0.5 from
  coordinates measured from the corner.

## Evaluating

In C++:

```cpp
#include <vector>
#include "bsi/bsi.hpp"

int main() {
    std::vector<double> pixels(64 * 64, 0.0);  // row-major, width 64, height 64
    const bsi::ImageView<const double> view{pixels.data(), 64, 64, 64};  // data, w, h, stride

    const bsi::BSplineImage<double, 3> spline(view);          // cubic, prefiltered once
    const auto vg = spline.value_and_gradient(10.25, 20.75);  // sub-pixel position
    // vg.value, vg.dx, vg.dy
    const auto h = spline.value_gradient_hessian(10.25, 20.75);     // adds second derivatives
    // h.value, h.dx, h.dy, h.dxx, h.dxy, h.dyy
}
```

For a degree chosen at run time, use `bsi::AnyBSplineImage<T>(view, degree)`.

In Python:

```python
import numpy as np
import bspline_image as bsi

img = np.random.default_rng(0).uniform(0, 255, (64, 48))   # shape (height, width)
spline = bsi.BSplineImage(img, degree=3)                   # prefiltered once
print(spline.value(10.25, 20.75))                          # x = column, y = row
xs, ys = np.array([1.5, 2.5]), np.array([3.5, 4.5])
values, dx, dy = spline.values_and_gradients(xs, ys)
v, dx, dy, dxx, dxy, dyy = spline.values_gradients_hessians(xs, ys)
```

The point methods are `value`, `gradient`, `value_and_gradient`, `hessian` and
`value_gradient_hessian`. The batch methods are `values`, `gradients`,
`values_and_gradients`, `hessians` and `values_gradients_hessians`; in Python `xs` and
`ys` may have any shape, provided it is identical for both. In C++ the batch methods take
`std::span`s of identical length and throw `std::invalid_argument` otherwise, before writing
anything. They give the same results as the point methods, bit for bit (unless you compile with
`-ffast-math`, or with clang and `-ffp-contract=fast`), but are usually faster because the points
are processed several at a time: prefer them whenever the points are known in advance. Values match SciPy: `s.values(xs, ys)` equals
`scipy.ndimage.map_coordinates(img, [ys, xs], order=degree, mode='mirror')` for degrees 0
to 5.

Second derivatives are exact for degrees 0 to 2 but of limited use there (degree 1 has
$\partial_{xx} = \partial_{yy} = 0$ and a piecewise-constant $\partial_{xy}$). Use degree
3 or more, and 5 for a full Newton iteration.

## float or double

In C++ the evaluation type is the first template parameter. In Python,
`BSplineImage(img, degree=3, dtype=np.float64)` is the default; with `np.float32` the
coefficients are stored in single precision and the coordinates are rounded to `float32`
too, which limits precision to about $10^{-3}$ px around $x = 4000$. Use `float64` for
large images.

(user-guide-threads)=
## Threads

All evaluation methods are `const`, so one interpolator can be read from several threads
at once without any lock; this is checked by a test suite that also runs under
ThreadSanitizer. There are two ways to use several cores; choose one, not both at once.

**Let the library share one large task**: a big image to filter, or millions of points in one call,
as when generating a synthetic image. Construction and the batch methods take the largest number of
threads as their last parameter, `n_threads`:

```python
spline = bsi.BSplineImage(img, degree=5, n_threads=8)
values = spline.values(xs, ys, n_threads=8)
```

```cpp
const bsi::BSplineImage<double, 5> spline(view, 8);
spline.values(xs, ys, out, 8);
```

The default is 1: everything then runs in the calling thread. The results are the same, bit for
bit, whatever `n_threads`. The threads are created for each call, so a small task uses fewer of
them, down to one: at degree 5 a thread is only added for each 1820 points, and a 31 x 31 subset
always stays in the calling thread. Values below 1 are rejected (`std::invalid_argument`,
`ValueError` in Python).

Measured on the machine described below with `float` pixels, degree 5 and `double`: evaluating
4 million points is about 6.4 times faster with 8 threads, but building a 2048 x 2048 image only
about twice, because the memory limits it; 4 threads are enough there.

**Share many small tasks in the caller**, with `n_threads` left at 1: in DIC, parallelise over the
**subsets**, since they are independent.

In Python the computation releases the interpreter lock, so a `ThreadPoolExecutor` sharing one
`BSplineImage` is enough:

```python
with ThreadPoolExecutor(max_workers=n_threads) as pool:
    results = list(pool.map(solve_subset, centres))
```

Use about as many threads as **physical** cores (`os.cpu_count()` counts hyper-threads, which add
little to this compute-bound kernel). The speed-up depends on the machine.
{doc}`examples/dic_parallel_subsets` runs this on a field of subsets and measures it, and its C++
counterpart uses `std::thread`.

Measured on one machine (Intel Core i9-9880H, 8 cores / 16 threads, macOS, 2026-11-15, 31 x 31
subsets, degree 5, `double`), the batch evaluation of a subset speeds up by about 6 with 8 threads
in C++ but only by about 2.5 from Python, and a full Python Newton solver by about 1.5, most
likely because with subsets this small the GIL is released and re-acquired on every call and the
NumPy code around the calls holds it (about a quarter of each Newton iteration). The scaling
improves with the number of points per call (about 4.6 at 8 threads for 101 x 101 points), so give
each task more work, or use C++, when you need the full speed-up.

The Python module is built with `-O3` (nanobind's `NOMINSIZE` option). For a further gain of
roughly a quarter in time per subset on the machine used for the measurements, the optional CMake
option `BSI_NATIVE` (`pip install . -Ccmake.define.BSI_NATIVE=ON` for Python) compiles for the
host CPU; the resulting binary only runs on compatible CPUs, so it is off by default. See
{ref}`the installation page <installation-native>`.

(user-guide-dic)=
## Digital image correlation

In DIC, a subset of the reference image is matched to the deformed image by minimising a
correlation criterion over sub-pixel displacements. The criterion needs grey levels and
gradients at non-integer positions, so interpolation error becomes measurement error: a
systematic **interpolation bias** that depends on the sub-pixel part of the displacement.

### Choosing the degree

The bias decreases quickly as the degree grows, because high-degree splines approximate
the ideal band-limited interpolator better {cite}`thevenaz2000interpolation`. Degree 1
(bilinear) is cheap but biased and gives piecewise-constant gradients; degree 3 is a
common compromise; degrees 5 and 7 further reduce the bias on well-resolved speckle
patterns. Odd degrees (3, 5, 7) are the usual choice. Even degrees are supported (the
index convention is $\lfloor x + \tfrac12 \rfloor$), but offer no advantage in typical
DIC.

### Cost

The window grows as $(n+1)^2$ coefficients, so cost rises with the degree. See
[`bench/RESULTS.md`](https://github.com/thibaultbarret/bspline_image/blob/main/bench/RESULTS.md) for measured numbers: per-point time is multiplied by about 1.5 to 2.2 from degree 3 to
degree 5 and rises again towards degree 7, while degree 1 is the cheapest. Building the
interpolator, prefilter included, is paid once per image: about 90 ms for a 2048 x 2048 image at
degree 5 before the rows were filtered in packets, about 60 ms since. The
numbers in [`bench/RESULTS.md`](https://github.com/thibaultbarret/bspline_image/blob/main/bench/RESULTS.md) come from one noisy laptop; treat them qualitatively.

### The visit pattern

{bsi}`bsi::AnyBSplineImage` selects the degree at runtime, but calling `value()` through
it dispatches on every call. For a hot loop, dispatch **once** with `visit()` and work on the
concrete {bsi}`bsi::BSplineImage` type, so the compiler can inline and unroll the fixed-length
evaluation:

```{literalinclude} ../../examples/dic_visit.cpp
:language: cpp
```

The callable passed to `visit()` must accept every supported degree and return the same
type for all of them. The batch methods of `AnyBSplineImage` itself also dispatch only once per
call: `visit()` matters when the loop makes many small calls, or calls the point methods.

### Hessian for Newton schemes

For a full Newton scheme, `value_gradient_hessian` and `values_gradients_hessians`
return $I$, $\nabla I$ and $\nabla^2 I$ in one pass. Use degree 3 or more (5 is
recommended): lower degrees have a trivial or discontinuous Hessian.

## Where next

- {doc}`theory` explains the model, the prefilter and the evaluation.
- {doc}`gpu` explains how to reuse the layer-0 kernels in device code.
