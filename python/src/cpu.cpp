// SPDX-License-Identifier: BSD-3-Clause
// `_cpu`: compares the CPU with the one `_core` was built for, before `_core` is loaded. Never
// compiled with -march=native, so that it runs on any CPU.
#include <nanobind/nanobind.h>

namespace nb = nanobind;

extern const char* const bsi_build_features[];

namespace {

nb::list build_features() {
    nb::list names;
    for (const char* const* name = bsi_build_features; *name != nullptr; ++name) {
        names.append(*name);
    }
    return names;
}

/// Same names as `bsi_build_features`; always empty with MSVC, which ignores BSI_NATIVE.
nb::list cpu_features() {
    nb::list names;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx")) names.append("AVX");
    if (__builtin_cpu_supports("avx2")) names.append("AVX2");
    if (__builtin_cpu_supports("fma")) names.append("FMA");
    if (__builtin_cpu_supports("avx512f")) names.append("AVX512F");
    if (__builtin_cpu_supports("avx512bw")) names.append("AVX512BW");
    if (__builtin_cpu_supports("avx512cd")) names.append("AVX512CD");
    if (__builtin_cpu_supports("avx512dq")) names.append("AVX512DQ");
    if (__builtin_cpu_supports("avx512vl")) names.append("AVX512VL");
#endif
    return names;
}

}  // namespace

NB_MODULE(_cpu, m) {
    m.def("build_features", &build_features);
    m.def("cpu_features", &cpu_features);
}
