<!-- SPDX-License-Identifier: BSD-3-Clause -->
# bspline_image

`bspline_image` is a header-only C++20 library (namespace `bsi`) that interpolates
grey-level images at sub-pixel positions with cardinal B-splines. It targets synthetic
image generation and digital image correlation (DIC), where both the interpolated value
and its gradient are needed millions of times.

- **Three layers.** Layer 0 (`bsi/kernel/`) holds free functions on plain views, usable on
  host and device (`BSI_HOST_DEVICE`). Layer 1 is {bsi}`bsi::BSplineImage`, an owning
  interpolator with a compile-time degree. Layer 2 is {bsi}`bsi::AnyBSplineImage`, a
  facade with a runtime degree and a `visit()` escape hatch for hot loops.
- **Degrees 0 to 7**, odd and even.
- **Mirror boundaries**: coordinates outside the image are folded back by symmetry.
- **Optional threads** for construction and batch evaluation (`n_threads`, 1 by default).
- **No dependency** beyond the C++20 standard library and the system's threads.

Pixels are `std::uint8_t`, `std::uint16_t`, `float` or `double`. x is the column
index and y the row index, from the top left pixel (see {doc}`user_guide`).

```{toctree}
:maxdepth: 2
:caption: Contents

installation
user_guide
python_api
theory
examples/index
gpu
```

