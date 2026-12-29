# SPDX-License-Identifier: BSD-3-Clause
"""B-spline image interpolation for sub-pixel grey-level values, gradients and Hessians."""

from __future__ import annotations

import operator
from typing import Tuple

import numpy as np
import numpy.typing as npt

from . import _cpu


def _check_cpu() -> None:
    """Raise ImportError if ``_core`` may use instructions that this CPU lacks.

    Without this check, the first such instruction would kill the interpreter.
    """
    available = _cpu.cpu_features()
    missing = [name for name in _cpu.build_features() if name not in available]
    if missing:
        raise ImportError(
            "bspline_image was built for another CPU (option BSI_NATIVE or compiler "
            f"flags): this one does not support {', '.join(missing)}. Reinstall it on "
            "this machine, from a checkout of the repository: "
            "pip install --force-reinstall --no-cache-dir ."
        )


_check_cpu()

from . import _core  # noqa: E402

__version__ = "0.1.0"
__all__ = ["BSplineImage", "__version__"]


_NATIVE_PIXEL_DTYPES = tuple(
    np.dtype(t) for t in (np.uint8, np.uint16, np.float32, np.float64)
)


def _as_integer(value: object, message: str) -> int:
    """Return ``value`` as an int; ``ValueError`` if it is not an integer, or is a bool."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        return operator.index(value)  # type: ignore[call-overload]
    except TypeError:
        raise ValueError(message) from None


def _check_degree(degree: object) -> int:
    message = f"degree must be an integer in [0, 7], got {degree!r}"
    value = _as_integer(degree, message)
    if not 0 <= value <= 7:
        raise ValueError(message)
    return value


def _check_n_threads(n_threads: object) -> int:
    message = f"n_threads must be an integer of at least 1, got {n_threads!r}"
    value = _as_integer(n_threads, message)
    if value < 1:
        raise ValueError(message)
    return min(value, 2**31 - 1)  # a maximum, passed as a C++ int


def _normalise_image(img: npt.ArrayLike) -> np.ndarray:
    """Return a 2D array the core accepts: native supported dtype, unit column stride."""
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError(f"image must be 2D, got {img.ndim} dimension(s)")
    if img.size == 0:
        raise ValueError("image must not be empty")
    if img.dtype not in _NATIVE_PIXEL_DTYPES or not img.dtype.isnative:
        img = img.astype(np.float64)
    if (
        img.strides[1] != img.itemsize
        or img.strides[0] < img.shape[1] * img.itemsize
        or img.strides[0] % img.itemsize != 0
        or not img.flags.aligned
    ):
        # np.array(order="C") always yields normal strides, unlike
        # ascontiguousarray which keeps zero strides of broadcast views.
        img = np.array(img, order="C", copy=True)
    return img


class BSplineImage:
    """B-spline interpolant of a 2D image.

    Coordinates are (x = column index, y = row index), x to the right and y downwards:
    pixel ``img[y, x]`` sits at (x, y), and (0, 0) is the centre of the first pixel.

    Construction and the batch methods accept ``n_threads``, the largest number of
    threads they may use (``ValueError`` below 1). A small task uses fewer, and the
    results do not depend on it. Keep the default, 1, if you already run one Python
    thread or process per core. The interpreter lock is released during the
    computation: do not modify the arrays from another thread meanwhile.

    Args:
        img: 2D array-like. uint8, uint16, float32 and float64 (native byte
            order) are used as is; any other dtype is converted to float64.
        degree: spline degree, 0 to 7 (``ValueError`` otherwise).
        dtype: coefficient/evaluation precision, float64 (default) or float32. With
            float32 the coordinates are also rounded to float32 (precision
            about 1e-3 px around x = 4000); use float64 for large images.
        n_threads: largest number of threads used by the construction.
    """

    def __init__(
        self,
        img: npt.ArrayLike,
        degree: int = 3,
        dtype: npt.DTypeLike = np.float64,
        n_threads: int = 1,
    ) -> None:
        degree = _check_degree(degree)
        n_threads = _check_n_threads(n_threads)
        self._dtype = np.dtype(dtype)
        if self._dtype == np.float64:
            cls = _core.Spline64
        elif self._dtype == np.float32:
            cls = _core.Spline32
        else:
            raise ValueError("dtype must be float32 or float64")
        self._impl = cls(_normalise_image(img), degree, n_threads)

    @property
    def degree(self) -> int:
        """Spline degree, 0 to 7."""
        return self._impl.degree

    @property
    def width(self) -> int:
        """Number of columns of the image."""
        return self._impl.width

    @property
    def height(self) -> int:
        """Number of rows of the image."""
        return self._impl.height

    @property
    def dtype(self) -> np.dtype:
        """Coefficient and evaluation precision, float32 or float64."""
        return self._dtype

    def value(self, x: float, y: float) -> float:
        """Interpolated grey level at (x = column, y = row); NaN if non-finite."""
        return self._impl.value(x, y)

    def gradient(self, x: float, y: float) -> Tuple[float, float]:
        """Gradient ``(dx, dy)`` at (x = column, y = row), derivatives along x and y."""
        return self._impl.gradient(x, y)

    def value_and_gradient(self, x: float, y: float) -> Tuple[float, float, float]:
        """Return ``(value, dx, dy)`` at (x = column, y = row), bit-identical to
        ``value`` and ``gradient``."""
        return self._impl.value_and_gradient(x, y)

    def hessian(self, x: float, y: float) -> Tuple[float, float, float]:
        """Second derivatives ``(dxx, dxy, dyy)`` at (x = column, y = row).

        Degree 3 or more is recommended (5 for Newton-type refinement). Degree 0
        gives zeros; degree 1 (bilinear) gives ``dxx = dyy = 0`` and only the
        cross term ``dxy``.
        """
        return self._impl.hessian(x, y)

    def value_gradient_hessian(
        self, x: float, y: float
    ) -> Tuple[float, float, float, float, float, float]:
        """Return ``(value, dx, dy, dxx, dxy, dyy)`` at (x = column, y = row),
        bit-identical to ``value_and_gradient`` and ``hessian``.

        Degree 3 or more is recommended (5 for Newton-type refinement); degree 1
        has ``dxx = dyy = 0`` and a piecewise constant ``dxy``.
        """
        return self._impl.value_gradient_hessian(x, y)

    def _coords(
        self, xs: npt.ArrayLike, ys: npt.ArrayLike
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
        """Return flat contiguous coordinate arrays and the original shape."""
        xs = np.asarray(xs, dtype=self._dtype)
        ys = np.asarray(ys, dtype=self._dtype)
        if xs.shape != ys.shape:
            raise ValueError(f"xs and ys shapes differ: {xs.shape} vs {ys.shape}")
        return (
            np.ascontiguousarray(xs).ravel(),
            np.ascontiguousarray(ys).ravel(),
            xs.shape,
        )

    def _evaluate(self, method, n_outputs: int, xs, ys, n_threads: int):
        """Run a batch method of the extension and return its ``n_outputs`` arrays.

        Keeping the work done while the interpreter lock is held small matters when several
        threads evaluate the same interpolator, hence the fast path below.
        """
        n_threads = _check_n_threads(n_threads)
        if (
            type(xs) is np.ndarray
            and type(ys) is np.ndarray
            and xs.ndim == 1
            and xs.dtype == self._dtype
            and ys.dtype == self._dtype
            and xs.flags.c_contiguous
            and ys.flags.c_contiguous
            and xs.shape == ys.shape
        ):
            # Fast path (the usual 1-D batch): no conversion, no reshape.
            fx, fy, shape = xs, ys, None
        else:
            fx, fy, shape = self._coords(xs, ys)
        outputs = tuple(np.empty(fx.size, dtype=self._dtype) for _ in range(n_outputs))
        method(fx, fy, *outputs, n_threads)
        if shape is None:
            return outputs
        return tuple(out.reshape(shape) for out in outputs)

    def values(
        self, xs: npt.ArrayLike, ys: npt.ArrayLike, n_threads: int = 1
    ) -> np.ndarray:
        """Interpolated values at (xs = columns, ys = rows).

        ``xs`` and ``ys`` must have identical shapes (no broadcasting). Returns
        an array of that shape and of ``dtype``; 0-d inputs give a 0-d array.
        NaN where a coordinate is non-finite.

        At most ``n_threads`` threads are used; the results do not depend on it.
        """
        (v,) = self._evaluate(self._impl.values, 1, xs, ys, n_threads)
        return v

    def gradients(
        self, xs: npt.ArrayLike, ys: npt.ArrayLike, n_threads: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(dx, dy)`` arrays at (xs = columns, ys = rows).

        ``xs`` and ``ys`` must have identical shapes (no broadcasting); the
        outputs have that shape, and 0-d inputs give 0-d arrays.

        At most ``n_threads`` threads are used; the results do not depend on it.
        """
        return self._evaluate(self._impl.gradients, 2, xs, ys, n_threads)

    def values_and_gradients(
        self, xs: npt.ArrayLike, ys: npt.ArrayLike, n_threads: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(values, dx, dy)`` arrays at (xs = columns, ys = rows).

        ``xs`` and ``ys`` must have identical shapes (no broadcasting); the
        outputs have that shape, and 0-d inputs give 0-d arrays.

        At most ``n_threads`` threads are used; the results do not depend on it.
        """
        return self._evaluate(self._impl.values_and_gradients, 3, xs, ys, n_threads)

    def hessians(
        self, xs: npt.ArrayLike, ys: npt.ArrayLike, n_threads: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(dxx, dxy, dyy)`` arrays at (xs = columns, ys = rows).

        ``xs`` and ``ys`` must have identical shapes (no broadcasting); the
        outputs have that shape, and 0-d inputs give 0-d arrays.
        Degree 3 or more is recommended (5 for Newton-type refinement); degree 1
        has ``dxx = dyy = 0`` and a piecewise constant ``dxy``.

        At most ``n_threads`` threads are used; the results do not depend on it.
        """
        return self._evaluate(self._impl.hessians, 3, xs, ys, n_threads)

    def values_gradients_hessians(
        self, xs: npt.ArrayLike, ys: npt.ArrayLike, n_threads: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(values, dx, dy, dxx, dxy, dyy)`` arrays at (xs = columns, ys = rows).

        ``xs`` and ``ys`` must have identical shapes (no broadcasting); the
        outputs have that shape, and 0-d inputs give 0-d arrays.
        Degree 3 or more is recommended (5 for Newton-type refinement); degree 1
        has ``dxx = dyy = 0`` and a piecewise constant ``dxy``.

        At most ``n_threads`` threads are used; the results do not depend on it.
        """
        return self._evaluate(
            self._impl.values_gradients_hessians, 6, xs, ys, n_threads
        )
