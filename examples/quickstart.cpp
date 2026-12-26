// SPDX-License-Identifier: BSD-3-Clause
// Shortest use of each layer. The marked blocks are included in the API reference (@snippet), so
// what the documentation shows is compiled and checked.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

#include "bsi/bsi.hpp"

namespace {

constexpr double kTolerance = 1e-9;

bool close(double a, double b) { return std::abs(a - b) < kTolerance; }

/// Plane 2x + 3y: interpolated exactly away from the borders.
std::vector<double> make_plane(std::ptrdiff_t width, std::ptrdiff_t height) {
    std::vector<double> pixels;
    for (std::ptrdiff_t y = 0; y < height; ++y) {
        for (std::ptrdiff_t x = 0; x < width; ++x) {
            pixels.push_back(2.0 * static_cast<double>(x) + 3.0 * static_cast<double>(y));
        }
    }
    return pixels;
}

bool fixed_degree(const std::vector<double>& pixels, std::ptrdiff_t width, std::ptrdiff_t height) {
    //! [fixed degree]
    // Row-major pixels: data, width, height, stride (elements between two rows).
    const bsi::ImageView<const double> view{pixels.data(), width, height, width};
    const bsi::BSplineImage<double, 5> spline(view);  // prefiltered once, pixels are copied

    const double x = 40.25;  // column
    const double y = 30.75;  // row
    const auto [value, dx, dy] = spline.value_and_gradient(x, y);
    //! [fixed degree]
    return close(value, 2.0 * x + 3.0 * y) && close(dx, 2.0) && close(dy, 3.0);
}

bool batch(const bsi::BSplineImage<double, 5>& spline) {
    //! [batch]
    const std::vector<double> xs{40.25, 41.5, 42.75};
    const std::vector<double> ys{30.75, 30.5, 30.25};
    std::vector<double> values(xs.size());
    std::vector<double> dx(xs.size());
    std::vector<double> dy(xs.size());
    spline.values_and_gradients(xs, ys, values, dx, dy);
    //! [batch]
    return close(values[1], 2.0 * xs[1] + 3.0 * ys[1]) && close(dx[1], 2.0) && close(dy[1], 3.0);
}

bool runtime_degree(bsi::ImageView<const double> view, int degree) {
    //! [runtime degree]
    const bsi::AnyBSplineImage<double> image(view, degree);  // e.g. read from a file

    // One call: simplest, the degree is dispatched each time.
    const double single = image.value(40.25, 30.75);

    // Many calls: dispatch once, then work on the concrete BSplineImage type.
    const double sum = image.visit([](const auto& spline) {
        double total = 0.0;
        for (int k = 0; k < 10; ++k) total += spline.value(40.25 + k, 30.75);
        return total;
    });
    //! [runtime degree]
    return close(single, 172.75) && close(sum, 1817.5);
}

bool kernel(const bsi::BSplineImage<double, 5>& spline) {
    //! [kernel]
    // Layer 0 works on a plain view: the same call compiles in a CUDA or HIP kernel.
    const bsi::CoeffView<const double> coefficients = spline.coefficients();
    const double value = bsi::evaluate<double, 5>(coefficients, 40.25, 30.75);
    //! [kernel]
    return value == spline.value(40.25, 30.75);
}

}  // namespace

int main() {
    try {
        constexpr std::ptrdiff_t width = 96;
        constexpr std::ptrdiff_t height = 64;
        const std::vector<double> pixels = make_plane(width, height);
        const bsi::ImageView<const double> view{pixels.data(), width, height, width};
        const bsi::BSplineImage<double, 5> spline(view);

        const bool ok = fixed_degree(pixels, width, height) && batch(spline) &&
                        runtime_degree(view, 3) && kernel(spline);
        std::puts(ok ? "quickstart: ok" : "quickstart: unexpected result");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
