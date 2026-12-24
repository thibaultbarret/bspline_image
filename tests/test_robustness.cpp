// SPDX-License-Identifier: BSD-3-Clause
// Misuse of the host API must be reported, in Release builds too, never write out of bounds.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bsi/bsi.hpp"
#include "support/degrees.hpp"
#include "support/test_images.hpp"

namespace {

constexpr std::ptrdiff_t kWidth = 12;
constexpr std::ptrdiff_t kHeight = 9;
constexpr std::size_t kPoints = 5;
constexpr std::size_t kCapacity = kPoints + 2;  // room for the "too long" case
constexpr double kUntouched = -7.0;

using Span = std::span<double>;
using ConstSpan = std::span<const double>;

std::vector<double> make_pixels() {
    std::vector<double> pixels;
    for (std::ptrdiff_t j = 0; j < kHeight; ++j) {
        for (std::ptrdiff_t i = 0; i < kWidth; ++i) pixels.push_back(smooth_pixel(i, j));
    }
    return pixels;
}

template <class Spline>
void call_batch(const Spline& s, ConstSpan xs, ConstSpan ys, const std::vector<Span>& out,
                int method) {
    switch (method) {
        case 0:
            s.values(xs, ys, out[0]);
            break;
        case 1:
            s.gradients(xs, ys, out[0], out[1]);
            break;
        case 2:
            s.values_and_gradients(xs, ys, out[0], out[1], out[2]);
            break;
        case 3:
            s.hessians(xs, ys, out[0], out[1], out[2]);
            break;
        default:
            s.values_gradients_hessians(xs, ys, out[0], out[1], out[2], out[3], out[4], out[5]);
    }
}

constexpr std::array<std::size_t, 5> kOutputCounts{1, 2, 3, 3, 6};

/// Every argument in turn gets a wrong size (too short, too long, empty).
template <class Spline>
void expect_mismatches_rejected(const Spline& s) {
    const std::vector<double> coords(kCapacity, 2.5);
    for (int method = 0; method < static_cast<int>(kOutputCounts.size()); ++method) {
        const std::size_t outputs = kOutputCounts[static_cast<std::size_t>(method)];
        for (const std::size_t wrong : {kPoints - 1, kPoints + 1, std::size_t{0}}) {
            // Argument 0 is xs, 1 is ys, then the outputs.
            for (std::size_t bad = 0; bad < outputs + 2; ++bad) {
                const auto size_of = [&](std::size_t arg) { return arg == bad ? wrong : kPoints; };
                std::vector<std::vector<double>> storage(
                    outputs, std::vector<double>(kCapacity, kUntouched));
                std::vector<Span> out;
                for (std::size_t k = 0; k < outputs; ++k) {
                    out.push_back(Span(storage[k]).first(size_of(k + 2)));
                }
                const ConstSpan all(coords);
                EXPECT_THROW(
                    call_batch(s, all.first(size_of(0)), all.first(size_of(1)), out, method),
                    std::invalid_argument)
                    << "method " << method << " argument " << bad << " size " << wrong;
                for (const auto& buffer : storage) {
                    EXPECT_TRUE(std::all_of(buffer.begin(), buffer.end(),
                                            [](double v) { return v == kUntouched; }));
                }
            }
        }
    }
}

template <class Spline>
void expect_empty_batches_accepted(const Spline& s) {
    for (int method = 0; method < static_cast<int>(kOutputCounts.size()); ++method) {
        const std::vector<Span> out(kOutputCounts[static_cast<std::size_t>(method)]);
        EXPECT_NO_THROW(call_batch(s, ConstSpan{}, ConstSpan{}, out, method));
    }
}

template <class D>
class Robustness : public ::testing::Test {
protected:
    static constexpr int degree = D::value;
    std::vector<double> pixels = make_pixels();
    bsi::ImageView<const double> view{pixels.data(), kWidth, kHeight, kWidth};
};
TYPED_TEST_SUITE(Robustness, AllDegrees);

TYPED_TEST(Robustness, BatchSizeMismatchThrowsAndWritesNothing) {
    constexpr int D = TestFixture::degree;
    expect_mismatches_rejected(bsi::BSplineImage<double, D>(this->view));
    expect_mismatches_rejected(bsi::AnyBSplineImage<double>(this->view, D));
}

TYPED_TEST(Robustness, EmptyBatchesAreAccepted) {
    constexpr int D = TestFixture::degree;
    expect_empty_batches_accepted(bsi::BSplineImage<double, D>(this->view));
    expect_empty_batches_accepted(bsi::AnyBSplineImage<double>(this->view, D));
}

TYPED_TEST(Robustness, OverflowingDimensionsAreRejectedBeforeReadingPixels) {
    constexpr int D = TestFixture::degree;
    using Image = bsi::BSplineImage<double, D>;
    constexpr std::ptrdiff_t max = std::numeric_limits<std::ptrdiff_t>::max();
    constexpr std::ptrdiff_t half = std::ptrdiff_t{1} << 32;
    const std::uint8_t pixel = 0;  // the views below lie about their size: nothing may be read
    for (const auto& [w, h] : {std::pair{max, std::ptrdiff_t{1}}, std::pair{std::ptrdiff_t{1}, max},
                               std::pair{half, half}, std::pair{max / 8, std::ptrdiff_t{2}}}) {
        const bsi::ImageView<const std::uint8_t> huge{&pixel, w, h, w};
        EXPECT_THROW(Image{huge}, std::invalid_argument) << w << " x " << h;
        EXPECT_THROW(bsi::AnyBSplineImage<double>(huge, D), std::invalid_argument);
    }
}

// Point evaluation has no size to check and stays noexcept.
using Cubic = bsi::BSplineImage<double, 3>;
using Any = bsi::AnyBSplineImage<double>;
static_assert(noexcept(std::declval<const Cubic&>().value_gradient_hessian(0.0, 0.0)));
static_assert(noexcept(std::declval<const Any&>().value_gradient_hessian(0.0, 0.0)));

}  // namespace
