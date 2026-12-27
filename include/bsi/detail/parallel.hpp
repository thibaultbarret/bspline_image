// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Sharing of independent work between threads (host only).
///
/// `std::min` and `std::max` are in parentheses because `<windows.h>` defines macros of that name.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

namespace bsi::detail {

/// Slices start at multiples of this value, so that packets of rows or points are the same
/// whatever the number of threads.
inline constexpr std::ptrdiff_t slice_alignment = 8;

/// Fewest pixels worth a thread, in each step of the construction.
inline constexpr std::ptrdiff_t min_pixels_per_thread = 16384;

/// Fewest points worth a thread, whose creation takes as long as evaluating many points. The time
/// per point roughly follows the number of coefficients read.
template <int Degree>
inline constexpr std::ptrdiff_t min_points_per_thread = 65536 / ((Degree + 1) * (Degree + 1));

/// @brief Reject a number of threads below 1.
/// @throws std::invalid_argument If `n_threads < 1`.
inline void require_thread_count(int n_threads) {
    if (n_threads < 1) throw std::invalid_argument("n_threads must be at least 1");
}

/// @brief Call `work(begin, end)` on contiguous slices that cover [0, `count`), one per thread.
///
/// The calling thread takes the first slice, and those of the threads that could not be created.
/// Returns once all the slices are done; if some of them threw, one of the exceptions is then
/// rethrown.
/// @param count Number of items.
/// @param min_slice Fewest items worth a thread: fewer threads are used for a small `count`.
/// @param n_threads Largest number of threads, the calling one included; at least 1.
/// @param work Callable, called from several threads at once.
template <class Work>
void parallel_slices(std::ptrdiff_t count, std::ptrdiff_t min_slice, int n_threads,
                     const Work& work) {
    const std::ptrdiff_t slices =
        (std::min<std::ptrdiff_t>)(n_threads,
                                   count / (std::max<std::ptrdiff_t>)(min_slice, slice_alignment));
    if (slices <= 1) {
        work(std::ptrdiff_t{0}, count);
        return;
    }

    const std::ptrdiff_t blocks = count / slice_alignment;
    const auto slice_begin = [=](std::ptrdiff_t s) {
        if (s == slices) return count;
        return slice_alignment * (blocks / slices * s + (std::min)(s, blocks % slices));
    };
    std::atomic_flag failed;
    std::exception_ptr error;
    const auto run = [&](std::ptrdiff_t s) noexcept {
        try {
            work(slice_begin(s), slice_begin(s + 1));
        } catch (...) {
            if (!failed.test_and_set()) error = std::current_exception();
        }
    };

    std::vector<std::thread> threads;
    std::ptrdiff_t next = 1;
    try {
        threads.reserve(static_cast<std::size_t>(slices - 1));
        for (; next < slices; ++next) threads.emplace_back(run, next);
    } catch (...) {
        // No more threads (or memory) available: the slices from `next` on are done below.
    }
    run(0);
    for (; next < slices; ++next) run(next);
    for (std::thread& thread : threads) thread.join();
    if (error) std::rethrow_exception(error);
}

}  // namespace bsi::detail
