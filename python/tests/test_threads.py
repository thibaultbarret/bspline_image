# SPDX-License-Identifier: BSD-3-Clause
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import bspline_image as bsi

BATCH_METHODS = (
    "values",
    "gradients",
    "values_and_gradients",
    "hessians",
    "values_gradients_hessians",
)


def image_and_points():
    # Large enough for the work to be shared between several threads.
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, (400, 350))
    return img, rng.uniform(-5, 355, 40000), rng.uniform(-5, 405, 40000)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_threads", [2, 3, 8])
def test_results_do_not_depend_on_n_threads(dtype, n_threads):
    img, xs, ys = image_and_points()
    one = bsi.BSplineImage(img, degree=5, dtype=dtype)
    many = bsi.BSplineImage(img, degree=5, dtype=dtype, n_threads=n_threads)
    for name in BATCH_METHODS:
        expected = np.asarray(getattr(one, name)(xs, ys))
        got = np.asarray(getattr(many, name)(xs, ys, n_threads=n_threads))
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("n_threads", [0, -1, True, 2.0, "2", None])
def test_invalid_n_threads(n_threads):
    img = np.arange(30.0).reshape(5, 6)
    with pytest.raises(ValueError, match="n_threads"):
        bsi.BSplineImage(img, n_threads=n_threads)
    s = bsi.BSplineImage(img)
    for name in BATCH_METHODS:
        with pytest.raises(ValueError, match="n_threads"):
            getattr(s, name)([1.0], [2.0], n_threads=n_threads)


def test_numpy_integer_n_threads():
    s = bsi.BSplineImage(np.arange(30.0).reshape(5, 6), n_threads=np.int64(2))
    assert s.values([1.0], [2.0], n_threads=np.int32(2)) == pytest.approx(13.0)


def test_n_threads_larger_than_a_c_int():
    s = bsi.BSplineImage(np.arange(30.0).reshape(5, 6), n_threads=2**40)
    assert s.values([1.0], [2.0], n_threads=2**70) == pytest.approx(13.0)


def test_images_built_concurrently():
    img, xs, ys = image_and_points()
    expected = bsi.BSplineImage(img, degree=5).values(xs, ys)
    with ThreadPoolExecutor(max_workers=4) as pool:
        splines = list(pool.map(lambda _: bsi.BSplineImage(img, degree=5), range(8)))
    for s in splines:
        np.testing.assert_array_equal(s.values(xs, ys), expected)
