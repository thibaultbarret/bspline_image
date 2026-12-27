// SPDX-License-Identifier: BSD-3-Clause
// `n_threads` must change neither the results, bit for bit, nor the errors.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "bsi/bsi.hpp"
#include "bsi/detail/parallel.hpp"
#include "support/degrees.hpp"
#include "support/test_images.hpp"

namespace {

constexpr int kMaxThreads = 8;
constexpr int kThreadCounts[] = {2, 3, kMaxThreads};

template <class T>
bool same_bits(std::span<const T> a, std::span<const T> b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
}

std::vector<double> make_pixels(std::ptrdiff_t width, std::ptrdiff_t height) {
    std::vector<double> pixels;
    pixels.reserve(static_cast<std::size_t>(width * height));
    for (std::ptrdiff_t j = 0; j < height; ++j) {
        for (std::ptrdiff_t i = 0; i < width; ++i) pixels.push_back(smooth_pixel(i, j));
    }
    return pixels;
}

template <class T, int Degree>
std::vector<T> coefficients(const bsi::BSplineImage<T, Degree>& s) {
    const auto view = s.coefficients();
    std::vector<T> all;
    for (std::ptrdiff_t j = -view.pad; j < view.height + view.pad; ++j) {
        for (std::ptrdiff_t i = -view.pad; i < view.width + view.pad; ++i) {
            all.push_back(view.at(i, j));
        }
    }
    return all;
}

template <class T, int Degree>
void expect_same_construction(std::ptrdiff_t width, std::ptrdiff_t height) {
    const auto pixels = make_pixels(width, height);
    const bsi::ImageView<const double> image{pixels.data(), width, height, width};
    const auto expected = coefficients(bsi::BSplineImage<T, Degree>(image));
    for (const int n_threads : kThreadCounts) {
        EXPECT_TRUE(
            same_bits<T>(coefficients(bsi::BSplineImage<T, Degree>(image, n_threads)), expected))
            << width << "x" << height << ", " << n_threads << " threads";
    }
}

template <class T>
using Outputs = std::vector<std::vector<T>>;

/// Call the five batch methods; the 15 outputs come one after the other.
template <class T, class Spline>
Outputs<T> evaluate_all(const Spline& s, std::span<const T> xs, std::span<const T> ys,
                        int n_threads) {
    Outputs<T> o(15, std::vector<T>(xs.size()));
    s.values(xs, ys, o[0], n_threads);
    s.gradients(xs, ys, o[1], o[2], n_threads);
    s.values_and_gradients(xs, ys, o[3], o[4], o[5], n_threads);
    s.hessians(xs, ys, o[6], o[7], o[8], n_threads);
    s.values_gradients_hessians(xs, ys, o[9], o[10], o[11], o[12], o[13], o[14], n_threads);
    return o;
}

template <class T, int Degree>
void expect_same_evaluation() {
    constexpr std::ptrdiff_t side = 40;
    const auto pixels = make_pixels(side, side);
    const bsi::ImageView<const double> image{pixels.data(), side, side, side};
    const bsi::BSplineImage<T, Degree> spline(image);
    const bsi::AnyBSplineImage<T> any(image, Degree, kMaxThreads);

    // Enough points for kMaxThreads threads, plus an incomplete packet; some are outside.
    const auto n =
        static_cast<std::size_t>(kMaxThreads * bsi::detail::min_points_per_thread<Degree> + 5);
    std::vector<T> xs(n);
    std::vector<T> ys(n);
    for (std::size_t k = 0; k < n; ++k) {
        const double t = static_cast<double>(k);
        xs[k] = static_cast<T>(20.0 + 21.0 * std::sin(0.37 * t));
        ys[k] = static_cast<T>(20.0 + 21.0 * std::cos(0.23 * t));
    }
    xs[n / 2] = std::numeric_limits<T>::quiet_NaN();

    const std::span<const T> x(xs);
    const std::span<const T> y(ys);
    for (const std::size_t count : {n, std::size_t{5}, std::size_t{0}}) {
        const auto expected = evaluate_all<T>(spline, x.first(count), y.first(count), 1);
        for (const int n_threads : kThreadCounts) {
            const auto got = evaluate_all<T>(spline, x.first(count), y.first(count), n_threads);
            for (std::size_t o = 0; o < expected.size(); ++o) {
                EXPECT_TRUE(same_bits<T>(got[o], expected[o]))
                    << count << " points, " << n_threads << " threads, output " << o;
            }
        }
        const auto got = evaluate_all<T>(any, x.first(count), y.first(count), kMaxThreads);
        for (std::size_t o = 0; o < expected.size(); ++o) {
            EXPECT_TRUE(same_bits<T>(got[o], expected[o]))
                << "AnyBSplineImage, " << count << " points, output " << o;
        }
    }

    std::vector<T> expected(n);
    spline.values(x, y, expected);
    spline.values(x, y, xs, kMaxThreads);
    EXPECT_TRUE(same_bits<T>(xs, expected)) << "output written over xs";
}

template <class D>
class Threads : public ::testing::Test {};
TYPED_TEST_SUITE(Threads, AllDegrees);

TYPED_TEST(Threads, ConstructionDoesNotDependOnTheirNumber) {
    constexpr int D = TypeParam::value;
    // The first image is large enough for kMaxThreads threads; the others are thin or small.
    const std::pair<std::ptrdiff_t, std::ptrdiff_t> sizes[] = {{333, 421}, {1, 140000}, {140000, 1},
                                                               {3, 47000}, {47000, 3},  {2, 70000},
                                                               {70000, 2}, {5, 4}};
    static_assert(333 * 421 >= kMaxThreads * bsi::detail::min_pixels_per_thread);
    for (const auto& [width, height] : sizes) {
        expect_same_construction<double, D>(width, height);
        expect_same_construction<float, D>(width, height);
    }
}

TYPED_TEST(Threads, EvaluationDoesNotDependOnTheirNumber) {
    constexpr int D = TypeParam::value;
    expect_same_evaluation<double, D>();
    expect_same_evaluation<float, D>();
}

template <class Spline>
void expect_bad_count_rejected(const Spline& s, int n_threads) {
    const std::vector<double> coords(3, 1.5);
    Outputs<double> o(6, std::vector<double>(3, -7.0));
    const auto untouched = o;
    EXPECT_THROW(s.values(coords, coords, o[0], n_threads), std::invalid_argument);
    EXPECT_THROW(s.gradients(coords, coords, o[0], o[1], n_threads), std::invalid_argument);
    EXPECT_THROW(s.values_and_gradients(coords, coords, o[0], o[1], o[2], n_threads),
                 std::invalid_argument);
    EXPECT_THROW(s.hessians(coords, coords, o[0], o[1], o[2], n_threads), std::invalid_argument);
    EXPECT_THROW(
        s.values_gradients_hessians(coords, coords, o[0], o[1], o[2], o[3], o[4], o[5], n_threads),
        std::invalid_argument);
    EXPECT_EQ(o, untouched);
}

TEST(ThreadCount, BelowOneIsRejected) {
    const auto pixels = make_pixels(6, 5);
    const bsi::ImageView<const double> image{pixels.data(), 6, 5, 6};
    for (const int n_threads : {0, -1, std::numeric_limits<int>::min()}) {
        EXPECT_THROW((bsi::BSplineImage<double, 3>(image, n_threads)), std::invalid_argument);
        EXPECT_THROW(bsi::AnyBSplineImage<double>(image, 3, n_threads), std::invalid_argument);
        expect_bad_count_rejected(bsi::BSplineImage<double, 3>(image), n_threads);
        expect_bad_count_rejected(bsi::AnyBSplineImage<double>(image, 3), n_threads);
    }
}

TEST(ParallelSlices, CoverTheItemsOnceWithAlignedSlices) {
    constexpr std::ptrdiff_t min_slice = 16;
    for (const std::ptrdiff_t count : {0, 1, 31, 32, 33, 100, 127, 128, 1000}) {
        for (const int n_threads : {1, 2, 3, 7, 8, 1000}) {
            std::mutex mutex;
            std::vector<std::pair<std::ptrdiff_t, std::ptrdiff_t>> slices;
            bsi::detail::parallel_slices(count, min_slice, n_threads,
                                         [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
                                             const std::lock_guard lock(mutex);
                                             slices.emplace_back(begin, end);
                                         });
            std::sort(slices.begin(), slices.end());
            const auto expected =
                std::max<std::ptrdiff_t>(1, std::min<std::ptrdiff_t>(n_threads, count / min_slice));
            ASSERT_EQ(std::ssize(slices), expected) << count << " items, " << n_threads;
            std::ptrdiff_t next = 0;
            for (const auto& [begin, end] : slices) {
                EXPECT_EQ(begin, next);
                EXPECT_EQ(begin % bsi::detail::slice_alignment, 0);
                next = end;
            }
            EXPECT_EQ(next, count);
        }
    }
}

TEST(ParallelSlices, OneThreadIsTheCallingThread) {
    std::thread::id id;
    bsi::detail::parallel_slices(
        1000, 8, 1, [&](std::ptrdiff_t, std::ptrdiff_t) { id = std::this_thread::get_id(); });
    EXPECT_EQ(id, std::this_thread::get_id());
}

TEST(ParallelSlices, SeveralThreadsAreUsed) {
    std::atomic<int> elsewhere{0};
    const auto caller = std::this_thread::get_id();
    bsi::detail::parallel_slices(32, 8, 4, [&](std::ptrdiff_t, std::ptrdiff_t) {
        if (std::this_thread::get_id() != caller) ++elsewhere;
    });
    EXPECT_EQ(elsewhere, 3);
}

TEST(ParallelSlices, ExceptionIsRethrownOnceAllSlicesAreDone) {
    constexpr int n_threads = 4;
    for (std::ptrdiff_t failing = 0; failing < n_threads; ++failing) {
        std::atomic<int> done{0};
        EXPECT_THROW(bsi::detail::parallel_slices(32, 8, n_threads,
                                                  [&](std::ptrdiff_t begin, std::ptrdiff_t) {
                                                      ++done;
                                                      if (begin == 8 * failing) {
                                                          throw std::runtime_error("slice");
                                                      }
                                                  }),
                     std::runtime_error);
        EXPECT_EQ(done, n_threads);
    }
}

}  // namespace
