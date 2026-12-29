# SPDX-License-Identifier: BSD-3-Clause
"""Sphinx configuration for the bspline_image documentation."""

import os
import tomllib
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SOURCE_DIR.parent.parent
BUILD_DIR = Path(os.environ.get("BSI_DOCS_BUILD_DIR", REPO_ROOT / "build" / "docs"))

# Notebook kernels inherit this: keep bytecode out of the source tree.
os.environ.setdefault("PYTHONPYCACHEPREFIX", str(BUILD_DIR / "pycache"))

with open(REPO_ROOT / "pyproject.toml", "rb") as pyproject:
    release = tomllib.load(pyproject)["project"]["version"]

for doxygen_output in (BUILD_DIR / "bsi.tag", BUILD_DIR / "extra"):
    if not doxygen_output.exists():
        raise RuntimeError(
            f"Doxygen output not found in {BUILD_DIR}: build the docs-api target first "
            f"(cmake --build <dir> --target docs-api); missing {doxygen_output}"
        )

project = "bspline_image"
copyright = "2026, Thibault BARRET"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.graphviz",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinxcontrib.bibtex",
    "sphinxcontrib.doxylink",
]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]

graphviz_output_format = "svg"

autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
# Keep these names in the signatures, instead of the private numpy types they stand for.
autodoc_type_aliases = {
    "npt.ArrayLike": "numpy.typing.ArrayLike",
    "npt.DTypeLike": "numpy.typing.DTypeLike",
}

templates_path = ["_templates"]
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
# The Doxygen HTML (built by the docs-api target) is published under api/.
html_extra_path = [str(BUILD_DIR / "extra")]

bibtex_bibfiles = ["references.bib"]

doxylink = {"bsi": (str(BUILD_DIR / "bsi.tag"), "api")}

nb_execution_mode = os.environ.get("BSI_DOCS_EXECUTION", "cache")
nb_execution_cache_path = str(BUILD_DIR / "jupyter_cache")
nb_execution_raise_on_error = True
nb_render_markdown_format = "myst"
nb_execution_timeout = 120

exclude_patterns = ["**.ipynb_checkpoints"]
