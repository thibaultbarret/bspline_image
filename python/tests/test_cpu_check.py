# SPDX-License-Identifier: BSD-3-Clause
import subprocess
import sys

import pytest

from bspline_image import _cpu

# Imports the package with a simulated `_cpu`, in a new interpreter, and reports whether `_core`
# was loaded.
SCRIPT = """
import sys, types
fake = types.ModuleType("bspline_image._cpu")
fake.build_features = lambda: {built!r}
fake.cpu_features = lambda: {available!r}
sys.modules["bspline_image._cpu"] = fake
try:
    import bspline_image
except ImportError as error:
    print(error)
print("core loaded:", "bspline_image._core" in sys.modules)
"""


def import_with(built, available):
    code = SCRIPT.format(built=built, available=available)
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return done.stdout


def test_missing_instructions_are_reported_before_loading_the_core():
    out = import_with(["AVX", "AVX2", "FMA", "AVX512F"], ["AVX", "FMA"])
    assert "does not support AVX2, AVX512F." in out
    assert "pip install --force-reinstall --no-cache-dir ." in out
    assert "core loaded: False" in out


@pytest.mark.parametrize("built", [[], ["AVX", "AVX2"]])
def test_compatible_cpu_is_accepted(built):
    assert import_with(built, ["AVX", "AVX2", "FMA"]) == "core loaded: True\n"


def test_this_cpu_has_the_instructions_of_the_build():
    assert set(_cpu.build_features()) <= set(_cpu.cpu_features())
