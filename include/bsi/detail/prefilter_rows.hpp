// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Prefilter of the rows of an image, several rows at a time (host only).

#include <cstddef>
#include <vector>

#include "bsi/kernel/poles.hpp"
#include "bsi/kernel/prefilter.hpp"

namespace bsi::detail {

/// Number of rows filtered together by `prefilter_rows`.
inline constexpr std::ptrdiff_t row_packet = 8;

/// @brief In-place prefilter of every row of a contiguous row-major image.
///
/// A recursion along a single row cannot be vectorised, since each sample depends on the previous
/// one. Packets of `row_packet` rows are therefore transposed into a buffer, where the rows are
/// independent columns for `prefilter_columns`, then transposed back. The remaining rows are
/// filtered one by one.
/// @tparam Degree Spline degree in [0, 7].
/// @param data First sample; valid for `width * height` elements.
/// @param width Number of samples per row.
/// @param height Number of rows.
template <int Degree>
void prefilter_rows(double* data, std::ptrdiff_t width, std::ptrdiff_t height) {
    if constexpr (pole_count<Degree> > 0) {
        std::ptrdiff_t j = 0;
        if (height >= row_packet) {
            std::vector<double> packet(static_cast<std::size_t>(width * row_packet));
            double* const p = packet.data();
            for (; j + row_packet <= height; j += row_packet) {
                double* const rows = data + j * width;
                for (std::ptrdiff_t i = 0; i < width; ++i) {
                    for (std::ptrdiff_t r = 0; r < row_packet; ++r) {
                        p[i * row_packet + r] = rows[r * width + i];
                    }
                }
                prefilter_columns<Degree>(p, row_packet, width, row_packet);
                for (std::ptrdiff_t i = 0; i < width; ++i) {
                    for (std::ptrdiff_t r = 0; r < row_packet; ++r) {
                        rows[r * width + i] = p[i * row_packet + r];
                    }
                }
            }
        }
        for (; j < height; ++j) prefilter_line<Degree>(data + j * width, width, 1);
    } else {
        (void)data;
        (void)width;
        (void)height;
    }
}

}  // namespace bsi::detail
