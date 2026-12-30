<!-- SPDX-License-Identifier: BSD-3-Clause -->
# Installation

`bspline_image` is header-only and needs a C++20 compiler and CMake. It has no other
dependency. The CMake target links the system's thread library (`Threads::Threads`); without
CMake, some Linux systems need the `-pthread` option.

## With FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(bspline_image
  GIT_REPOSITORY https://github.com/thibaultbarret/bspline_image.git
  GIT_TAG main)
FetchContent_MakeAvailable(bspline_image)
target_link_libraries(my_app PRIVATE bsi::bspline_image)
```

## From an installed copy

Install into a prefix, then use `find_package`:

```sh
cmake -S . -B build -G Ninja
cmake --install build --prefix <prefix>
```

```cmake
find_package(bspline_image 0.1 REQUIRED)
target_link_libraries(my_app PRIVATE bsi::bspline_image)
```

## Building and testing the repository

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBSI_WARNINGS_AS_ERRORS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

In-source builds are refused: always configure into a separate directory.

CMake presets (`dev`, `release`, `python`, `docs`, `sanitize`; list them with
`cmake --list-presets`) provide ready-made configurations, also usable from IDEs:

```sh
cmake --preset dev && cmake --build --preset dev && ctest --preset dev
```

Each preset builds in `build/<preset>`.

## Python module

The module is built with nanobind and is not published on PyPI. Install it from a
checkout, preferably in a virtual environment (it needs a C++20 compiler and CMake;
NumPy is required at run time):

```sh
python3 -m venv .venv && .venv/bin/pip install .
```

(installation-native)=
### Faster module for one machine

By default the module runs on any CPU of the same architecture. If it is only used on the machine
that builds it, let the compiler use all the instructions of its CPU:

```sh
.venv/bin/pip install . -Ccmake.define.BSI_NATIVE=ON
```

The gain depends on the compiler, the degree and the type; it is measured in `bench/RESULTS.md`.
MSVC ignores the option.

A module built this way may not run on another CPU. On x86, with GCC or clang on Linux and macOS,
importing it on a CPU that lacks AVX, AVX2, FMA or the main AVX-512 sets (F, BW, CD, DQ, VL) it was
built for raises an `ImportError` that names them. Other instruction sets are not checked: the
interpreter may then be killed with `Illegal instruction`.
Reinstall it on that machine, from a checkout (this gives the portable module; add the option again
to build for the new CPU):

```sh
.venv/bin/pip install --force-reinstall --no-cache-dir .
```

On a **cluster whose nodes have different CPUs**, either keep the default, or create one virtual
environment per type of node, each built on a node of that type. The login node often has another
CPU than the compute nodes.

Without the option, the same command installs the portable module again. (With
`--no-build-isolation`, pass `-Ccmake.define.BSI_NATIVE=OFF` explicitly.)

This option does not concern C++ projects that use the library: they choose their own compiler
flags, for example `-march=native`.

## Building this documentation

The site is built with Sphinx and the API reference with Doxygen and Graphviz (install
both with your system package manager; for correct call graphs, use Doxygen 1.15 to 1.17). The documentation toolchain needs Python 3.12
or newer (Sphinx 9.1.1, `tomllib`). The Python module must be installed in the same
environment, because the pages execute examples that import it:

```sh
python3 -m venv .venv
.venv/bin/pip install . -r docs/sphinx/requirements.txt
PATH="$PWD/.venv/bin:$PATH" cmake --preset docs
PATH="$PWD/.venv/bin:$PATH" cmake --build --preset docs --target docs
```

The site is written to `build/docs/docs/site/index.html`, and the Doxygen API
reference to `build/docs/docs/extra/api/index.html`.

Local builds cache notebook outputs keyed on the notebook text only. After changing the
helper modules (`speckle.py`, `dic_problem.py`) or the library, remove the doctrees and
re-execute everything:

```sh
rm -rf build/docs/docs/doctrees
PATH="$PWD/.venv/bin:$PATH" BSI_DOCS_EXECUTION=force cmake --build --preset docs --target docs
```
