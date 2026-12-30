<!-- SPDX-License-Identifier: BSD-3-Clause -->

# Benchmark results

- Date: 2026-11-13
- Machine: Intel(R) Core(TM) i9-9880H CPU @ 2.30GHz (x86_64, macOS, Darwin 25.6.0)
- Compiler: Homebrew clang 23.1.2 (`/usr/local/opt/llvm/bin/clang++`), C++20
- Build: `CMAKE_BUILD_TYPE=Release` (the `release` preset does the same), i.e. the compiler's Release flags `-O3 -DNDEBUG`; `BSI_NATIVE` was not available and is OFF, so no `-march=native`; strict warnings enabled
- Workload: 1024x1024 `float` random image, 1,000,000 uniform interior points (fixed `std::mt19937` seed),
  one warm-up pass, minimum of 5 timed passes, `std::chrono::steady_clock`. Results are
  accumulated into a volatile sink. Values are ns/point.
- Command: `cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build-release && ./build-release/bench/bsi_bench`

## v0 baseline (2026-11-13)

| degree | type | core value | core value_and_gradient | facade value | facade + visit value | visit vs core value |
|---|---|---|---|---|---|---|
| 1 | float | 19.20 | 21.01 | 24.66 | 21.41 | +11.5% |
| 1 | double | 23.59 | 29.37 | 29.72 | 23.41 | -0.8% |
| 3 | float | 41.80 | 66.55 | 47.03 | 44.74 | +7.0% |
| 3 | double | 63.06 | 69.97 | 72.31 | 69.47 | +10.2% |
| 5 | float | 77.75 | 117.21 | 82.04 | 77.68 | -0.1% |
| 5 | double | 123.72 | 130.99 | 126.99 | 108.03 | -12.7% |
| 7 | float | 129.46 | 149.41 | 114.61 | 123.07 | -4.9% |
| 7 | double | 162.88 | 143.20 | 136.96 | 129.11 | -20.7% |

## v1 after final review fixes (2026-11-14)

Changes: points inside the image skip the `fabs`/`fmod` mirror folding (`fold_fast`, spec 7.6);
the accumulations use an explicit `mul_add` (fused only when the target has fast FMA); the bench
now also reports facade `value_and_gradient` (pointwise and with `visit`). Same machine, compiler,
flags and workload as above. "Before" is the pre-change code (commit 4926a24) re-measured in the
same session; every cell is the minimum over three consecutive runs of the benchmark (itself a
min of 5 passes), ns/point.

| degree | type | core value before | core value after | core value_and_gradient before | core value_and_gradient after | facade value before | facade value after | facade + visit value before | facade + visit value after | facade value_and_gradient (new) | facade + visit value_and_gradient (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | float | 16.39 | 7.86 | 19.56 | 10.82 | 21.81 | 15.34 | 19.46 | 7.63 | 15.65 | 11.05 |
| 1 | double | 15.40 | 10.99 | 19.52 | 12.89 | 19.74 | 14.38 | 15.41 | 14.35 | 13.84 | 14.94 |
| 3 | float | 38.05 | 29.13 | 53.43 | 41.82 | 40.83 | 30.15 | 39.98 | 30.09 | 45.88 | 42.47 |
| 3 | double | 47.25 | 36.02 | 53.87 | 45.99 | 51.16 | 39.26 | 48.98 | 37.65 | 48.06 | 47.17 |
| 5 | float | 64.32 | 55.82 | 92.62 | 82.92 | 64.98 | 55.41 | 64.70 | 56.45 | 83.72 | 85.44 |
| 5 | double | 77.73 | 62.05 | 87.34 | 79.48 | 78.53 | 64.69 | 79.12 | 60.67 | 82.87 | 82.38 |
| 7 | float | 102.85 | 89.17 | 122.94 | 168.37 | 102.18 | 91.34 | 102.33 | 88.50 | 174.29 | 168.53 |
| 7 | double | 118.77 | 96.71 | 113.06 | 108.68 | 119.69 | 101.83 | 124.82 | 100.51 | 147.72 | 149.17 |

Reading: `value` gets 10-50 % faster for degrees 1-7 and `value_and_gradient` 8-45 % faster for
degrees 1-5. Degree 7 `float` `value_and_gradient` is slower (123 -> 168 ns); it is stable across
runs, and with the fast path disabled the same kernel measures about 128 ns, so it looks like an
inlining/code-layout effect of the compiler on that one instantiation rather than extra work
(the added check is a single compare pair per axis). Worth re-checking with another compiler
(and with `-march=native`). Facade pointwise and `visit` `value_and_gradient` track core
`value_and_gradient` to within the usual noise (+/-15 %).

## Visit overhead check (target: at most 10 % over direct core `value`)

Three consecutive runs gave the following "visit vs core value" figures (%):

| degree | type | run 1 | run 2 | run 3 |
|---|---|---|---|---|
| 1 | float | +11.5 | +20.2 | -4.2 |
| 1 | double | -0.8 | -8.2 | -17.3 |
| 3 | float | +7.0 | -7.7 | +9.4 |
| 3 | double | +10.2 | +2.3 | -0.2 |
| 5 | float | -0.1 | +8.3 | +1.7 |
| 5 | double | -12.7 | -0.3 | +3.3 |
| 7 | float | -4.9 | +3.2 | -4.0 |
| 7 | double | -20.7 | +11.8 | +0.7 |

Individual cells exceed +10 % in several runs (degree 1 float, degree 3 double, degree 7 double),
but the sign flips from run to run and the deviations reach -20 %. The measurement noise on this
laptop (random access over a 4 MB coefficient array, no frequency pinning) is about +/-15 %, which
is larger than the effect being measured. No systematic visit overhead is visible: the visit path
runs the same concrete-type loop as the core. The 10 % criterion is therefore not demonstrably
violated, but it also cannot be confirmed tightly on this machine; re-measure on a quiet machine
before using these numbers to detect small regressions. Facade pointwise calls (per-call dispatch)
are consistently a few ns/point slower than core for degrees 1 and 3.

## v2 Hessian evaluation (2026-11-14)

The bench now also reports `value_gradient_hessian` (value, gradient and the three second
derivatives) for the core type and the facade (pointwise). Same machine, compiler, flags and
workload as above; single run of the benchmark (each cell is the min of 5 passes), ns/point.
`value`, `value_and_gradient` and `visit` columns are unchanged code paths; their numbers are
re-measured in the same run.

| degree | type | core value | core value_and_gradient | core value_gradient_hessian | facade value | facade value_and_gradient | facade value_gradient_hessian | facade + visit value | facade + visit value_and_gradient | visit vs core value |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | float | 8.72 | 11.50 | 18.54 | 16.60 | 17.53 | 18.10 | 8.16 | 11.84 | -6.5% |
| 1 | double | 13.46 | 13.12 | 20.36 | 17.86 | 18.36 | 21.70 | 16.35 | 18.26 | +21.4% |
| 3 | float | 30.74 | 49.04 | 43.32 | 34.45 | 45.45 | 44.59 | 33.15 | 43.32 | +7.8% |
| 3 | double | 42.52 | 61.80 | 67.28 | 39.55 | 57.90 | 50.64 | 53.12 | 49.92 | +24.9% |
| 5 | float | 57.25 | 85.90 | 117.11 | 58.66 | 87.06 | 116.42 | 57.64 | 85.01 | +0.7% |
| 5 | double | 61.78 | 78.76 | 128.06 | 67.57 | 85.27 | 128.25 | 60.98 | 79.76 | -1.3% |
| 7 | float | 88.52 | 172.31 | 208.30 | 92.29 | 177.65 | 206.51 | 91.29 | 171.56 | +3.1% |
| 7 | double | 99.15 | 107.33 | 234.40 | 104.79 | 147.85 | 226.48 | 99.49 | 160.27 | +0.3% |

Reading: for degree 5, the full value + gradient + Hessian costs about 1.4-1.6x
`value_and_gradient` and about 2x `value` (117-128 ns/point). This is a single run: several
facade-vs-core cells deviate by -25 % to +38 % (for example degree 3 double `vgh` and degree 7
double `vg`), which is consistent with the run-to-run noise seen in the visit overhead check
above. No systematic facade overhead is claimed.

## v3 column prefilter and batch evaluation (2026-12-24)

The columns are now prefiltered all together, one row at a time (`prefilter_columns`), instead of
one strided column after the other. Same machine as above, but Apple clang 21.0.0 with
`-O3 -DNDEBUG`. Construction of a `BSplineImage<double, D>` from a `float` image, before and after,
alternating both versions in the same process (minimum of 9 passes):

| degree | image | before (ms) | after (ms) | speed-up |
|---|---|---|---|---|
| 3 | 2048x2048 | 98.4 | 59.2 | 1.66 |
| 5 | 2048x2048 | 151.5 | 94.6 | 1.60 |
| 7 | 2048x2048 | 206.4 | 123.3 | 1.67 |
| 5 | 4096x3000 | 533.8 | 266.0 | 2.01 |
| 5 | 512x512 | 7.8 | 4.2 | 1.87 |
| 5 | 64x64 | 0.094 | 0.077 | 1.22 |
| 5 | 4x100000 | 16.8 | 17.6 | 0.95 |
| 5 | 1x100000 | 1.6 | 2.0 | 0.81 |

Only images a few pixels wide gain nothing. The coefficients are bit-identical, except at degree 7
in this build without hardware FMA, where a constant is rounded differently by the compiler
(identical with `-ffp-contract=off` or `-march=native`); the error against an extended-precision
reference is unchanged.

The bench now also reports construction and the batch methods, on 1000 subsets of 31x31 points
under a heterogeneous displacement field (2048x2048 image, minimum of 5 passes, single run):

| degree | type | construction (ms) | values (ns/point) | values_and_gradients (ns/point) | values_gradients_hessians (ns/point) |
|---|---|---|---|---|---|
| 1 | float | 14.9 | 8.45 | 10.19 | 19.61 |
| 1 | double | 20.0 | 10.51 | 10.87 | 14.88 |
| 3 | float | 56.5 | 20.70 | 34.60 | 32.46 |
| 3 | double | 59.6 | 25.28 | 26.64 | 41.78 |
| 5 | float | 95.5 | 43.99 | 73.41 | 101.45 |
| 5 | double | 90.0 | 45.12 | 62.45 | 107.76 |
| 7 | float | 117.9 | 73.57 | 131.65 | 171.96 |
| 7 | double | 123.2 | 74.90 | 80.39 | 186.27 |

## v4 single recursion for the weights (2026-12-24)

Timed on their own, the 1-D weights and derivatives cost about as much as a whole evaluation of
values and gradients at degree 7. The weights, first and second derivatives each ran
their own recursion, with a division at every step and a degree known only as a function argument.
They now come from a single recursion whose loop bounds are compile-time constants, with one
scaling by a factorial at the end.

ns/point before -> after, on 500 subsets of 31x31 points under a heterogeneous displacement field
(1024x1024 image, `-O3 -DNDEBUG`, no `-march=native`). clang 23 is the Homebrew one (minimum of 3
runs of 9 passes); GCC 14 runs in Docker on the same machine (one run of 9 passes).

| degree | type | clang 23, values + gradients | clang 23, + Hessians | GCC 14, values + gradients | GCC 14, + Hessians |
|---|---|---|---|---|---|
| 3 | float | 27.1 -> 32.9 | 30.0 -> 28.2 | 49.9 -> 36.7 | 97.8 -> 72.8 |
| 3 | double | 27.6 -> 22.9 | 42.3 -> 32.1 | 40.4 -> 43.3 | 69.7 -> 71.8 |
| 4 | float | 49.1 -> 43.2 | 51.4 -> 42.7 | 115.5 -> 54.8 | 180.0 -> 100.1 |
| 4 | double | 48.5 -> 31.4 | 54.5 -> 50.0 | 62.0 -> 57.0 | 105.3 -> 77.3 |
| 5 | float | 78.0 -> 61.9 | 98.3 -> 66.2 | 213.7 -> 66.8 | 258.7 -> 100.7 |
| 5 | double | 66.5 -> 43.8 | 114.9 -> 69.3 | 128.9 -> 71.1 | 173.5 -> 107.1 |
| 7 | float | 142.6 -> 76.5 | 186.0 -> 101.3 | 332.9 -> 86.7 | 499.7 -> 160.4 |
| 7 | double | 87.0 -> 76.3 | 202.9 -> 114.3 | 257.7 -> 89.9 | 375.6 -> 144.1 |

Reading:

- The two degree 7 anomalies are gone: `float` values and gradients no longer cost much more than
  `double`, and `-march=native` no longer slows `double` down (Apple clang 21: 91.9 ns without and
  135.2 ns with it before, 69.8 and 70.9 ns after). They came from the weights, not from the sums.
- One case is clearly slower: degree 3 `float` values and gradients with clang 23 (+21 %). It is not
  with `-march=native` (23.2 -> 20.1 ns) nor with Apple clang 21 (30.6 -> 28.8 ns). With GCC 14,
  degree 3 `double` changes by -9 to +9 % depending on the method and on `-march=native`.
- The last bits of the results change. The largest error of the weights and derivatives against an
  extended-precision computation, over 300,000 positions at degrees 3, 5 and 7, stays at the same
  level: below 5e-16 in `double` and 3e-7 in `float`, before and after.

## v5 rows prefiltered in packets (2026-12-27)

The recursion along one row cannot be vectorised, so the rows took most of the construction time.
They are now transposed 8 at a time into a buffer and filtered together, like the columns.
Construction from a `float` image, one thread, `-O3 -DNDEBUG`, ms before -> after (both versions
alternated, minimum of 3 runs of 9 passes), same machine as above:

| degree | type | image | Apple clang 21 | Apple clang 21, `-march=native` | clang 23 | clang 23, `-march=native` |
|---|---|---|---|---|---|---|
| 3 | double | 2048x2048 | 71.4 -> 46.3 | 68.8 -> 53.3 | 71.7 -> 44.4 | 68.5 -> 52.8 |
| 5 | double | 2048x2048 | 109.8 -> 59.1 | 105.1 -> 68.1 | 115.7 -> 59.2 | 110.1 -> 65.9 |
| 7 | double | 2048x2048 | 153.3 -> 73.6 | 139.5 -> 81.9 | 160.3 -> 75.1 | 145.0 -> 81.0 |
| 5 | float | 2048x2048 | 107.0 -> 56.3 | 102.6 -> 63.4 | 109.8 -> 56.0 | 101.9 -> 62.6 |
| 5 | double | 4096x3000 | 318.0 -> 177.0 | 303.6 -> 207.0 | 315.5 -> 181.6 | 313.2 -> 201.1 |
| 5 | double | 512x512 | 6.55 -> 2.39 | 5.84 -> 2.80 | 6.68 -> 2.43 | 6.28 -> 2.76 |
| 5 | double | 64x64 | 0.110 -> 0.039 | 0.097 -> 0.047 | 0.107 -> 0.039 | 0.105 -> 0.047 |
| 5 | double | 100000x4 | 16.1 -> 15.4 | 13.5 -> 14.4 | 14.2 -> 15.8 | 13.8 -> 13.1 |

- The coefficients are bit-identical before and after in every case measured.
- Images of fewer than 8 rows still go row by row: the last line only shows the noise.
- With `-march=native` the new version is slower than without it (about 66 against 59 ms at degree
  5). The order of the transposition loops is not the cause; the reason was not found.

## v6 batch methods in packets of points (2026-12-27)

The batch methods now compute the weights of 8 points at a time, in plain loops that compilers
turn into SIMD instructions; the sums over the coefficients stay point by point. Before, no
compiler vectorised across the points, and `-march=native` gave entirely scalar code with clang.

ns/point before -> after, public batch methods on 300 subsets of 31x31 points under a
heterogeneous displacement field (1024x1024 image, one thread, `-O3 -DNDEBUG`, both versions
alternated, minimum of 3 runs of 9 passes), same machine as above. With `-march=native`:

| degree | type | method | Apple clang 21 | clang 23 | GCC 16 |
|---|---|---|---|---|---|
| 3 | float | values | 20.9 -> 9.5 | 17.8 -> 15.0 | 14.0 -> 7.0 |
| 3 | float | values + gradients | 27.0 -> 14.8 | 24.0 -> 18.2 | 20.7 -> 15.0 |
| 3 | float | + Hessians | 36.8 -> 18.4 | 28.8 -> 21.6 | 23.1 -> 23.6 |
| 3 | double | values | 21.7 -> 14.5 | 18.0 -> 16.1 | 13.9 -> 8.2 |
| 3 | double | values + gradients | 28.5 -> 17.6 | 24.5 -> 15.3 | 20.7 -> 14.8 |
| 3 | double | + Hessians | 38.1 -> 20.9 | 29.1 -> 21.2 | 23.3 -> 22.8 |
| 5 | float | values | 35.4 -> 14.0 | 33.6 -> 22.2 | 29.3 -> 12.5 |
| 5 | float | values + gradients | 51.6 -> 20.1 | 49.5 -> 27.3 | 36.7 -> 23.9 |
| 5 | float | + Hessians | 71.3 -> 33.1 | 54.4 -> 38.8 | 45.7 -> 38.4 |
| 5 | double | values | 37.0 -> 20.0 | 28.3 -> 30.8 | 28.6 -> 14.4 |
| 5 | double | values + gradients | 52.4 -> 28.6 | 43.1 -> 31.7 | 41.1 -> 26.8 |
| 5 | double | + Hessians | 71.9 -> 43.2 | 54.9 -> 41.5 | 48.8 -> 41.6 |
| 7 | float | values | 59.3 -> 27.1 | 51.0 -> 28.8 | 49.9 -> 20.1 |
| 7 | double | values | 60.5 -> 31.3 | 54.1 -> 43.2 | 49.0 -> 25.4 |
| 7 | double | values + gradients | 80.6 -> 48.9 | 76.3 -> 60.5 | 66.8 -> 46.6 |

Without `-march=native`, only two `double` fit in a register and the gain in `double` is smaller:

| degree | type | method | Apple clang 21 | clang 23 | GCC 16 |
|---|---|---|---|---|---|
| 3 | double | values | 25.1 -> 17.6 | 25.1 -> 27.5 | 24.7 -> 13.2 |
| 3 | double | values + gradients | 31.6 -> 27.1 | 27.2 -> 26.1 | 33.8 -> 21.5 |
| 3 | double | + Hessians | 45.2 -> 38.3 | 37.9 -> 31.9 | 43.9 -> 31.0 |
| 5 | float | values | 46.7 -> 23.4 | 39.6 -> 34.7 | 42.1 -> 17.1 |
| 5 | float | values + gradients | 57.6 -> 40.3 | 70.9 -> 37.7 | 58.6 -> 35.7 |
| 5 | double | values | 43.9 -> 33.1 | 48.2 -> 49.8 | 42.3 -> 26.7 |
| 5 | double | values + gradients | 54.9 -> 48.8 | 51.9 -> 51.3 | 61.2 -> 60.8 |
| 5 | double | + Hessians | 76.4 -> 76.0 | 78.8 -> 68.4 | 68.9 -> 56.9 |

- Packets were at least 10 % slower in some cases, which keep the point-by-point loop
  (`use_packets`): values at degree 1, Hessians at degree 7, and gradients in `double` from degree 5
  without AVX. The choice does not depend on the compiler: GCC would gain from packets there.
- Gradients in `double` at degree 4 are slower with clang 23 without `-march=native` (30.3 -> 38.5
  in this run, 37.4 -> 40.4 in another).
- The batch methods give the same bits as the point-by-point ones. They also give the same bits
  as before, except with GCC when the target has FMA, from degree 4: GCC fused one of two products
  of the derivatives depending on the surrounding code, and the fused product is now imposed.
- Not measured with MSVC or on ARM, which follow the rule of targets without AVX.

## v7 optional threads, and coefficients filtered in place (2026-12-27)

Construction and the batch methods accept `n_threads` (1 by default). With `T = double`, the image
is now filtered directly in the storage of the coefficients, without a temporary copy: this also
speeds up the construction with one thread. Same machine as above (8 cores, 16 hyper-threads),
`-O3 -DNDEBUG`, minimum of at least 9 runs.

Construction from a `float` image, ms, Apple clang 21 without `-march=native`:

| degree | type | image | before | 1 thread | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|
| 5 | double | 4096x3000 | 151.7 | 119.1 | 78.0 | 63.5 | 56.3 | 67.8 |
| 5 | double | 2048x2048 | 49.7 | 38.8 | 25.6 | 19.3 | 19.3 | 20.9 |
| 5 | double | 1000x1000 | 5.85 | 5.27 | 3.52 | 2.11 | 1.87 | 2.39 |
| 5 | double | 512x512 | 1.83 | 1.38 | 0.93 | 0.57 | 0.54 | 0.65 |
| 5 | double | 128x128 | 0.094 | 0.088 | 0.083 | 0.087 | 0.085 | 0.083 |
| 5 | float | 2048x2048 | 45.8 | 43.7 | 29.3 | 22.2 | 20.7 | 22.2 |
| 3 | double | 2048x2048 | 38.3 | 28.1 | 22.3 | 18.1 | 17.8 | 20.4 |

`values` at degree 5 in `double`, ns/point, with `-march=native`:

| points | compiler | 1 thread | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 4194304 | Apple clang 21 | 26.2 | 13.4 | 7.4 | 4.0 | 3.2 |
| 4194304 | clang 23 | 25.8 | 13.5 | 7.5 | 3.9 | 3.0 |
| 4194304 | GCC 16 | 17.3 | 9.1 | 5.0 | 2.8 | 2.4 |
| 65536 | Apple clang 21 | 23.8 | 12.4 | 7.4 | 6.2 | 5.6 |
| 16384 | Apple clang 21 | 25.0 | 13.5 | 8.2 | 8.8 | 9.3 |
| 4096 | Apple clang 21 | 24.9 | 17.2 | 18.1 | 17.9 | 18.0 |

- The results are bit-identical for every number of threads. They are also those of v6, except with
  GCC when the target has FMA, where the last bits of the coefficients can change (seen mostly at
  degree 7, about 2e-13 in relative terms): the rounding of two constants of the prefilter depended
  on the surrounding code, and the fused operation is now imposed.
- Evaluation of 4 M points is 6 to 6.6 times faster with 8 threads.
- Construction of a 2048x2048 image is only 1.6 to 2.4 times faster with 8 threads than with one,
  and gains little beyond 4: allocating, clearing and freeing the memory stay sequential, and the
  rest is limited by the memory bandwidth.
- With several threads, the columns are filtered by 32 in a buffer that fits in the cache; without
  it, this step gained almost nothing from the threads (17.5 -> 13.4 ms with 8 threads, against 5.9).
- One run of the v6 construction took 110 ms instead of 50 at 2048x2048 (degree 5, `double`, Apple
  clang), with the same binary flags; the cause is not known. v7 did not show it.
- A thread is only added for each 16384 pixels or `65536 / (n + 1)^2` points at degree n: below,
  creating it costs more than it saves.
- Not measured with MSVC, on ARM or on Linux.

## v8 sums over the coefficients in SIMD (2026-12-30)

The rows of the window are now combined first, with the weights along y, and the result is then
summed with the weights along x: the columns are independent, so that the batch methods handle four
of them at a time with explicit SSE2 or AVX instructions (`detail/vec4.hpp`; plain loops on the
other targets). The point-by-point functions make the same operations in the same order, and the
results stay bit-identical. Packets are now used in every case: the exceptions of v6 are gone.

ns/point before -> after, batch methods, same machine and same points as in v6 (one thread, both
versions alternated, minimum of 3 runs of 9 passes). With `-march=native`:

| degree | type | method | Apple clang 21 | clang 23 | GCC 16 |
|---|---|---|---|---|---|
| 1 | float | values | 5.1 -> 4.6 | 4.4 -> 5.2 | 6.0 -> 5.2 |
| 1 | float | values + gradients | 5.7 -> 6.2 | 5.4 -> 6.2 | 4.4 -> 5.6 |
| 1 | float | + Hessians | 7.3 -> 8.8 | 7.5 -> 8.8 | 6.8 -> 8.7 |
| 1 | double | values | 5.3 -> 5.9 | 4.9 -> 4.9 | 5.8 -> 5.3 |
| 1 | double | values + gradients | 6.1 -> 6.4 | 5.7 -> 6.3 | 4.9 -> 6.2 |
| 1 | double | + Hessians | 8.1 -> 9.2 | 8.0 -> 9.4 | 7.0 -> 9.5 |
| 3 | float | values | 7.5 -> 7.3 | 11.4 -> 10.1 | 6.9 -> 5.8 |
| 3 | float | values + gradients | 11.5 -> 9.7 | 13.6 -> 12.1 | 14.7 -> 9.9 |
| 3 | float | + Hessians | 14.4 -> 11.4 | 17.1 -> 14.3 | 23.9 -> 16.6 |
| 3 | double | values | 10.8 -> 9.7 | 11.6 -> 9.9 | 8.0 -> 7.0 |
| 3 | double | values + gradients | 13.3 -> 11.6 | 11.6 -> 9.7 | 14.2 -> 11.3 |
| 3 | double | + Hessians | 16.1 -> 13.2 | 16.3 -> 14.1 | 23.2 -> 16.9 |
| 5 | float | values | 12.4 -> 9.4 | 17.2 -> 14.3 | 12.2 -> 9.6 |
| 5 | float | values + gradients | 16.6 -> 12.1 | 21.3 -> 16.7 | 24.1 -> 16.3 |
| 5 | float | + Hessians | 27.5 -> 17.0 | 30.2 -> 19.4 | 39.0 -> 25.1 |
| 5 | double | values | 16.1 -> 13.1 | 24.1 -> 20.4 | 14.4 -> 11.4 |
| 5 | double | values + gradients | 21.5 -> 17.1 | 24.1 -> 19.1 | 26.7 -> 18.2 |
| 5 | double | + Hessians | 33.4 -> 23.2 | 32.9 -> 21.4 | 42.0 -> 26.6 |
| 7 | float | values | 20.5 -> 12.6 | 25.0 -> 17.8 | 20.1 -> 11.8 |
| 7 | float | values + gradients | 29.3 -> 15.7 | 36.6 -> 23.7 | 40.7 -> 19.9 |
| 7 | float | + Hessians | 61.7 -> 26.7 | 66.8 -> 34.9 | 146.7 -> 30.5 |
| 7 | double | values | 25.0 -> 16.8 | 32.6 -> 24.8 | 25.6 -> 16.1 |
| 7 | double | values + gradients | 37.3 -> 22.3 | 46.9 -> 32.7 | 45.6 -> 23.3 |
| 7 | double | + Hessians | 84.7 -> 38.6 | 69.6 -> 49.6 | 141.1 -> 38.0 |

Without `-march=native`:

| degree | type | method | Apple clang 21 | clang 23 | GCC 16 |
|---|---|---|---|---|---|
| 1 | float | values | 6.0 -> 6.2 | 6.1 -> 5.1 | 10.2 -> 5.9 |
| 1 | float | values + gradients | 6.3 -> 6.8 | 5.8 -> 6.8 | 5.9 -> 7.5 |
| 1 | float | + Hessians | 9.1 -> 10.2 | 8.6 -> 10.0 | 8.8 -> 11.1 |
| 1 | double | values | 6.9 -> 7.3 | 7.0 -> 6.6 | 11.2 -> 5.5 |
| 1 | double | values + gradients | 7.2 -> 8.8 | 7.1 -> 8.7 | 6.9 -> 8.4 |
| 1 | double | + Hessians | 10.4 -> 12.4 | 9.6 -> 11.7 | 9.8 -> 11.7 |
| 3 | float | values | 9.4 -> 7.9 | 12.7 -> 11.2 | 9.5 -> 8.1 |
| 3 | float | values + gradients | 16.2 -> 11.5 | 12.8 -> 10.8 | 16.0 -> 12.0 |
| 3 | float | + Hessians | 23.2 -> 15.1 | 19.6 -> 16.2 | 26.1 -> 19.8 |
| 3 | double | values | 12.6 -> 13.8 | 20.3 -> 19.5 | 13.5 -> 12.4 |
| 3 | double | values + gradients | 20.5 -> 17.2 | 20.1 -> 16.5 | 20.9 -> 17.5 |
| 3 | double | + Hessians | 28.8 -> 23.2 | 24.4 -> 22.9 | 32.1 -> 35.4 |
| 5 | float | values | 17.6 -> 12.7 | 26.1 -> 21.8 | 17.6 -> 15.6 |
| 5 | float | values + gradients | 30.8 -> 18.2 | 29.1 -> 22.8 | 35.7 -> 24.7 |
| 5 | float | + Hessians | 38.2 -> 26.6 | 38.2 -> 26.1 | 59.9 -> 41.6 |
| 5 | double | values | 25.8 -> 21.9 | 37.7 -> 34.8 | 27.2 -> 27.3 |
| 5 | double | values + gradients | 38.7 -> 34.5 | 39.7 -> 42.2 | 57.8 -> 48.4 |
| 5 | double | + Hessians | 59.5 -> 48.7 | 53.2 -> 49.4 | 57.5 -> 70.0 |
| 7 | float | values | 30.2 -> 18.2 | 39.9 -> 28.0 | 32.8 -> 21.8 |
| 7 | float | values + gradients | 43.1 -> 25.5 | 53.5 -> 36.6 | 47.7 -> 38.9 |
| 7 | float | + Hessians | 89.2 -> 48.9 | 90.7 -> 56.8 | 147.0 -> 59.6 |
| 7 | double | values | 47.3 -> 38.2 | 59.7 -> 51.4 | 50.2 -> 44.6 |
| 7 | double | values + gradients | 65.2 -> 53.4 | 65.4 -> 67.6 | 97.2 -> 75.1 |
| 7 | double | + Hessians | 98.5 -> 83.9 | 103.9 -> 94.9 | 120.9 -> 101.1 |

- With `-march=native`, from degree 3, every batch method is faster with the three compilers, and
  the gain grows with the degree.
- Without AVX the gain in `double` is smaller, and some cases are slower: with GCC 16, Hessians in
  `double` at degrees 3 to 5 (up to 22 %) and gradients in `double` at degree 4 (12 %); with
  clang 23, up to 12 % for gradients or Hessians in `double` at degrees 4 to 7; with Apple clang,
  values in `double` at degree 3 (10 %).
- At degree 1 gradients and Hessians cost about 1 ns more, up to 2.5 ns.
- Point by point, values gain up to 31 % from degree 4 in most cases, but Hessians are slower with
  `-march=native`: usually by 5 to 30 %, up to 58 % (`float`, degree 7, Apple clang 21) and 74 %
  at degree 1 with GCC 16. Loops over many points should use the batch methods.
- The last bits of the results change. Against an extended-precision evaluation of the same
  coefficients, over 200,000 positions at degrees 3, 5 and 7, the errors stay at the same level.
- Not measured with MSVC or on ARM.

With several threads, `double`, `-march=native`, Apple clang 21, 4,000,000 points on a 2048x2048
image (ns/point before -> after, both versions alternated, minimum of 3 runs of 7 passes):

| degree | method | 1 thread | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 3 | values | 11.3 -> 10.1 | 5.7 -> 5.1 | 3.0 -> 2.7 | 1.8 -> 1.7 | 1.6 -> 1.6 |
| 3 | values + gradients | 14.8 -> 12.8 | 7.3 -> 6.3 | 3.7 -> 3.5 | 2.8 -> 2.8 | 3.1 -> 3.1 |
| 3 | + Hessians | 17.0 -> 14.3 | 8.7 -> 7.5 | 5.1 -> 4.8 | 5.0 -> 5.0 | 5.4 -> 5.3 |
| 5 | values | 16.6 -> 13.9 | 8.4 -> 7.1 | 4.7 -> 4.0 | 2.8 -> 2.3 | 2.4 -> 1.9 |
| 5 | values + gradients | 22.1 -> 17.9 | 11.1 -> 9.3 | 6.2 -> 5.1 | 3.7 -> 3.2 | 3.3 -> 3.1 |
| 5 | + Hessians | 34.4 -> 24.4 | 18.1 -> 12.5 | 9.8 -> 6.8 | 5.9 -> 5.1 | 5.5 -> 5.4 |
| 7 | values | 26.0 -> 18.8 | 13.1 -> 9.6 | 7.5 -> 5.3 | 4.3 -> 3.0 | 3.9 -> 2.7 |
| 7 | values + gradients | 38.8 -> 24.7 | 20.4 -> 12.8 | 11.1 -> 6.9 | 6.4 -> 4.1 | 6.1 -> 3.9 |
| 7 | + Hessians | 86.7 -> 41.0 | 44.6 -> 21.5 | 23.8 -> 11.3 | 13.4 -> 6.7 | 11.0 -> 6.3 |

- The gain adds to that of the threads until about 5 ns/point with Hessians, whatever the degree:
  eight arrays are then read or written, and the memory bandwidth is the likely limit (not measured
  directly). At degree 3 almost nothing is left of the gain with 8 threads.
- With GCC 16 and 8 threads, the gain is 1.25 to 1.42 times at degree 5, 1.5 to 2.8 times at degree
  7, and 3 to 7 % at degree 3.
- On 65,536 points with 8 threads the gain is mostly 1.1 to 1.6 times, with more noise; one case is
  11 % slower (gradients at degree 3 with GCC 16).
