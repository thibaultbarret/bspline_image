# SPDX-License-Identifier: BSD-3-Clause
import inspect

import pytest

import bspline_image as bsi

PUBLIC = {n: m for n, m in vars(bsi.BSplineImage).items() if not n.startswith("_")}


@pytest.mark.parametrize("name", PUBLIC)
def test_public_member_is_documented(name):
    assert (PUBLIC[name].__doc__ or "").strip()


@pytest.mark.parametrize(
    "name",
    [
        n
        for n, m in PUBLIC.items()
        if callable(m) and "n_threads" in inspect.signature(m).parameters
    ],
)
def test_n_threads_is_documented(name):
    assert "n_threads" in PUBLIC[name].__doc__
