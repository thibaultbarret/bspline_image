// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Prefilter of the rows and columns of an image in packets (host only).

#include <algorithm>
#include <cstddef>
#include <vector>

#include "bsi/kernel/poles.hpp"
#include "bsi/kernel/prefilter.hpp"

namespace bsi::detail {

/// Number of rows filtered together by `prefilter_rows`.
inline constexpr std::ptrdiff_t row_packet = 8;

/// Number of columns filtered together by `prefilter_column_packets`.
inline constexpr std::ptrdiff_t column_packet = 32;

/// @brief In-place prefilter of every row of a row-major image.
///
/// A recursion along a single row cannot be vectorised, since each sample depends on the previous
/// one. Packets of `row_packet` rows are therefore transposed into a buffer, where the rows are
/// independent columns for `prefilter_columns`, then transposed back. The remaining rows are
/// filtered one by one.
/// @tparam Degree Spline degree in [0, 7].
/// @param data First sample; valid for `height` rows of `width` elements.
/// @param width Number of samples per row.
/// @param height Number of rows.
/// @param stride Distance between consecutive rows, in elements; at least `width`.
template <int Degree>
void prefilter_rows(double* data, std::ptrdiff_t width, std::ptrdiff_t height,
                    std::ptrdiff_t stride) {
    if constexpr (pole_count<Degree> > 0) {
        std::ptrdiff_t j = 0;
        if (height >= row_packet) {
            std::vector<double> packet(static_cast<std::size_t>(width * row_packet));
            double* const p = packet.data();
            for (; j + row_packet <= height; j += row_packet) {
                double* const rows = data + j * stride;
                for (std::ptrdiff_t i = 0; i < width; ++i) {
                    for (std::ptrdiff_t r = 0; r < row_packet; ++r) {
                        p[i * row_packet + r] = rows[r * stride + i];
                    }
                }
                prefilter_columns<Degree>(p, row_packet, width, row_packet);
                for (std::ptrdiff_t i = 0; i < width; ++i) {
                    for (std::ptrdiff_t r = 0; r < row_packet; ++r) {
                        rows[r * stride + i] = p[i * row_packet + r];
                    }
                }
            }
        }
        for (; j < height; ++j) prefilter_line<Degree>(data + j * stride, width, 1);
    } else {
        (void)data;
        (void)width;
        (void)height;
        (void)stride;
    }
}

/// @brief Same result as `prefilter_columns`, for several threads working on different columns.
///
/// `prefilter_columns` reads the whole block once per recursion. On a large image, threads that do
/// so wait for the memory. Here `column_packet` columns at a time are copied to a buffer that fits
/// in the cache, filtered there and copied back.
/// @tparam Degree Spline degree in [0, 7].
/// @param data First sample of the first column.
/// @param width Number of columns.
/// @param height Number of samples per column.
/// @param stride Distance between consecutive rows, in elements; at least `width`.
template <int Degree>
void prefilter_column_packets(double* data, std::ptrdiff_t width, std::ptrdiff_t height,
                              std::ptrdiff_t stride) {
    const std::ptrdiff_t side = (std::min)(column_packet, width);
    std::vector<double> packet(static_cast<std::size_t>(side * height));
    double* const p = packet.data();
    for (std::ptrdiff_t first = 0; first < width; first += side) {
        const std::ptrdiff_t n = (std::min)(side, width - first);
        double* const columns = data + first;
        for (std::ptrdiff_t j = 0; j < height; ++j) {
            std::copy_n(columns + j * stride, n, p + j * side);
        }
        prefilter_columns<Degree>(p, n, height, side);
        for (std::ptrdiff_t j = 0; j < height; ++j) {
            std::copy_n(p + j * side, n, columns + j * stride);
        }
    }
}

}  // namespace bsi::detail
