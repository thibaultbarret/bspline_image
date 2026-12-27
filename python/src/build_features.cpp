// SPDX-License-Identifier: BSD-3-Clause
// Compiled with the same options as `_core`, unlike the rest of `_cpu`. It must hold only data:
// code compiled here might not run on the CPU that `_cpu` has to check.

extern const char* const bsi_build_features[];

/// Instruction sets that the compiler could use in `_core`, null-terminated.
const char* const bsi_build_features[] = {
#ifdef __AVX__
    "AVX",
#endif
#ifdef __AVX2__
    "AVX2",
#endif
#ifdef __FMA__
    "FMA",
#endif
#ifdef __AVX512F__
    "AVX512F",
#endif
#ifdef __AVX512BW__
    "AVX512BW",
#endif
#ifdef __AVX512CD__
    "AVX512CD",
#endif
#ifdef __AVX512DQ__
    "AVX512DQ",
#endif
#ifdef __AVX512VL__
    "AVX512VL",
#endif
    nullptr};
