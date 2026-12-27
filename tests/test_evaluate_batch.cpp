// SPDX-License-Identifier: BSD-3-Clause
// The batch methods must give the same bits as the point-by-point ones, whatever the batch size
// and wherever the points are.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#include "bsi/bsi.hpp"
#include "support/degrees.hpp"
#include "support/test_images.hpp"

namespace {

constexpr std::ptrdiff_t kWidth = 40;
constexpr std::ptrdiff_t kHeight = 33;

template <class T>
struct Points {
    std::vector<T> xs, ys;
};

template <class T, int Degree>
bsi::BSplineImage<T, Degree> make_spline() {
    std::vector<double> img(static_cast<std::size_t>(kWidth * kHeight));
    for (std::ptrdiff_t j = 0; j < kHeight; ++j) {
        for (std::ptrdiff_t i = 0; i < kWidth; ++i) {
            img[static_cast<std::size_t>(j * kWidth + i)] = smooth_pixel(i, j);
        }
    }
    return bsi::BSplineImage<T, Degree>(
        bsi::ImageView<const double>{img.data(), kWidth, kHeight, kWidth});
}

/// Points inside the image, each with its own sub-pixel position.
template <class T>
Points<T> inside_points(std::size_t n) {
    Points<T> p;
    for (std::size_t k = 0; k < n; ++k) {
        const double t = static_cast<double>(k);
        p.xs.push_back(static_cast<T>(19.5 + 19.0 * std::sin(1.7 * t)));
        p.ys.push_back(static_cast<T>(16.0 + 15.5 * std::cos(2.3 * t)));
    }
    return p;
}

template <class T>
bool same(T a, T b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0 || (std::isnan(a) && std::isnan(b));
}

/// Compare the five batch methods with the point-by-point ones.
template <class Spline, class T>
void expect_batch_equals_pointwise(const Spline& s, const Points<T>& p) {
    const std::size_t n = p.xs.size();
    std::vector<T> values(n);
    std::array<std::vector<T>, 2> g;
    std::array<std::vector<T>, 3> vg, h;
    std::array<std::vector<T>, 6> vgh;
    for (auto& a : g) a.resize(n);
    for (auto& a : vg) a.resize(n);
    for (auto& a : h) a.resize(n);
    for (auto& a : vgh) a.resize(n);
    s.values(p.xs, p.ys, values);
    s.gradients(p.xs, p.ys, g[0], g[1]);
    s.values_and_gradients(p.xs, p.ys, vg[0], vg[1], vg[2]);
    s.hessians(p.xs, p.ys, h[0], h[1], h[2]);
    s.values_gradients_hessians(p.xs, p.ys, vgh[0], vgh[1], vgh[2], vgh[3], vgh[4], vgh[5]);
    for (std::size_t k = 0; k < n; ++k) {
        const T value = s.value(p.xs[k], p.ys[k]);
        const auto e1 = s.value_and_gradient(p.xs[k], p.ys[k]);
        const auto e2 = s.value_gradient_hessian(p.xs[k], p.ys[k]);
        const bool equal =
            same(values[k], value) && same(g[0][k], e1.dx) && same(g[1][k], e1.dy) &&
            same(vg[0][k], e1.value) && same(vg[1][k], e1.dx) && same(vg[2][k], e1.dy) &&
            same(h[0][k], e2.dxx) && same(h[1][k], e2.dxy) && same(h[2][k], e2.dyy) &&
            same(vgh[0][k], e2.value) && same(vgh[1][k], e2.dx) && same(vgh[2][k], e2.dy) &&
            same(vgh[3][k], e2.dxx) && same(vgh[4][k], e2.dxy) && same(vgh[5][k], e2.dyy);
        ASSERT_TRUE(equal) << "n=" << n << " k=" << k << " x=" << p.xs[k] << " y=" << p.ys[k];
    }
}

/// Run `check` for `float` and `double`.
template <class Check>
void for_both_types(const Check& check) {
    check(float{});
    check(double{});
}

template <class D>
class EvaluateBatch : public ::testing::Test {
public:
    static constexpr int degree = D::value;
};
TYPED_TEST_SUITE(EvaluateBatch, AllDegrees);

}  // namespace

TYPED_TEST(EvaluateBatch, EverySizeMatchesPointwise) {
    for_both_types([](auto tag) {
        using T = decltype(tag);
        const auto s = make_spline<T, TestFixture::degree>();
        for (std::size_t n = 0; n <= 17; ++n) {
            expect_batch_equals_pointwise(s, inside_points<T>(n));
        }
        expect_batch_equals_pointwise(s, inside_points<T>(2000));
    });
}

TYPED_TEST(EvaluateBatch, EdgesAndSpecialValuesMatchPointwise) {
    for_both_types([](auto tag) {
        using T = decltype(tag);
        const auto s = make_spline<T, TestFixture::degree>();
        const T inf = std::numeric_limits<T>::infinity();
        const T nan = std::numeric_limits<T>::quiet_NaN();
        const T x_max = static_cast<T>(kWidth - 1);
        const T y_max = static_cast<T>(kHeight - 1);
        const std::vector<T> special{T(0),    -T(0),  T(0.5), T(1),     std::nextafter(T(1), T(0)),
                                     T(7),    x_max,  y_max,  T(-0.25), std::nextafter(x_max, T(0)),
                                     T(1000), inf,    -inf,   nan,      std::nextafter(y_max, T(0)),
                                     T(-50),  T(12.5)};
        // A whole packet of each pair, then each pair in every position among ordinary points.
        Points<T> packets;
        for (const T x : special) {
            for (const T y : special) {
                packets.xs.insert(packets.xs.end(), 8, x);
                packets.ys.insert(packets.ys.end(), 8, y);
            }
        }
        expect_batch_equals_pointwise(s, packets);
        for (std::size_t position = 0; position < 8; ++position) {
            Points<T> mixed = inside_points<T>(8 * special.size());
            for (std::size_t k = 0; k < special.size(); ++k) {
                mixed.xs[8 * k + position] = special[k];
            }
            expect_batch_equals_pointwise(s, mixed);
        }
    });
}

TYPED_TEST(EvaluateBatch, OutputMayReplaceTheCoordinates) {
    for_both_types([](auto tag) {
        using T = decltype(tag);
        const auto s = make_spline<T, TestFixture::degree>();
        Points<T> p = inside_points<T>(43);
        p.xs[20] = T(-3);  // one packet goes point by point
        const std::size_t n = p.xs.size();
        std::vector<T> v(n), dx(n), dy(n);
        s.values_and_gradients(p.xs, p.ys, v, dx, dy);

        Points<T> in_place = p;
        s.values(in_place.xs, in_place.ys, in_place.xs);
        EXPECT_EQ(in_place.xs, v);

        in_place = p;
        s.gradients(in_place.xs, in_place.ys, in_place.xs, in_place.ys);
        EXPECT_EQ(in_place.xs, dx);
        EXPECT_EQ(in_place.ys, dy);
    });
}
