// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Owning B-spline image interpolator with compile-time degree (layer 1, host only).

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "bsi/config.hpp"
#include "bsi/detail/evaluate_batch.hpp"
#include "bsi/detail/prefilter_rows.hpp"
#include "bsi/kernel/evaluate.hpp"
#include "bsi/kernel/mirror.hpp"
#include "bsi/kernel/prefilter.hpp"
#include "bsi/types.hpp"

namespace bsi {

/// @addtogroup images
/// @{

/// @brief Pixel types accepted as input images.
template <class P>
concept Pixel = std::same_as<P, std::uint8_t> || std::same_as<P, std::uint16_t> ||
                std::same_as<P, float> || std::same_as<P, double>;

/// @brief B-spline interpolated image of fixed degree.
///
/// Owns the prefiltered coefficients, stored as `T` with a mirror border, and evaluates the
/// interpolated value, gradient and %Hessian at arbitrary real coordinates. Pixel (i, j) sits at
/// coordinate (x = i, y = j); coordinates outside the image are folded by mirror symmetry.
///
/// @snippet quickstart.cpp fixed degree
///
/// **Cost.** Construction filters the whole image once and needs a temporary `double` copy of it.
/// The object then holds one `T` per pixel, plus the border. An evaluation reads
/// \f$(n+1)^2\f$ coefficients, with \f$n\f$ the degree.
///
/// **Threads.** All evaluation methods are `const` and share no hidden state: several threads may
/// use the same object without a lock, as long as none assigns to it.
///
/// **Copy and move.** A copy duplicates the coefficients. After being moved from, an object may
/// only be destroyed or assigned to.
/// @tparam T Floating-point type of the stored coefficients and of evaluation results.
/// @tparam Degree Spline degree, in [0, `max_degree`].
template <std::floating_point T, int Degree>
    requires(Degree >= 0 && Degree <= max_degree)
class BSplineImage {
public:
    /// @brief Scalar type of coefficients and results.
    using value_type = T;
    /// @brief Spline degree.
    static constexpr int degree = Degree;

    /// @name Construction
    /// @{

    /// @brief Build the interpolator from an image.
    ///
    /// Prefiltering is always carried out in `double`, whatever `T` is.
    /// @tparam P Pixel type (`uint8_t`, `uint16_t`, `float` or `double`).
    /// @param pixels Input image; it is copied, so it need not outlive the object.
    /// @throws std::invalid_argument If `data` is null, `width < 1`, `height < 1`,
    ///         `stride < width`, or the dimensions are too large to be addressed.
    /// @throws std::bad_alloc If the memory cannot be allocated.
    template <Pixel P>
    explicit BSplineImage(ImageView<const P> pixels)
        : width_(pixels.width), height_(pixels.height) {
        if (pixels.data == nullptr) {
            throw std::invalid_argument("BSplineImage: image data pointer is null");
        }
        if (pixels.width < 1 || pixels.height < 1) {
            throw std::invalid_argument("BSplineImage: width and height must be at least 1");
        }
        if (pixels.stride < pixels.width) {
            throw std::invalid_argument("BSplineImage: stride must be at least width");
        }
        if (!storage_size_fits(pixels.width, pixels.height)) {
            throw std::invalid_argument("BSplineImage: image dimensions are too large");
        }
        build(pixels);
    }

    /// @brief Build the interpolator from a mutable image view.
    ///
    /// Same as the read-only overload; template deduction cannot apply the implicit
    /// `ImageView<P>` to `ImageView<const P>` conversion, hence this forwarding overload.
    /// @tparam P Pixel type (`uint8_t`, `uint16_t`, `float` or `double`).
    /// @param pixels Input image; it is copied.
    /// @throws std::invalid_argument As for the read-only overload.
    template <Pixel P>
    explicit BSplineImage(ImageView<P> pixels) : BSplineImage(ImageView<const P>(pixels)) {}

    /// @}
    /// @name Properties
    /// @{

    /// @brief Image width in pixels.
    /// @return Number of columns.
    std::ptrdiff_t width() const noexcept { return width_; }

    /// @brief Image height in pixels.
    /// @return Number of rows.
    std::ptrdiff_t height() const noexcept { return height_; }

    /// @}
    /// @name Evaluation at one point
    /// @{

    /// @brief Interpolated value at (x, y).
    /// @param x Column coordinate (any finite value; mirrored outside the image).
    /// @param y Row coordinate.
    /// @return The interpolated value, or NaN if a coordinate is not finite.
    T value(T x, T y) const noexcept { return evaluate<T, Degree>(coefficients(), x, y); }

    /// @brief Interpolated gradient at (x, y).
    /// @param x Column coordinate (any finite value; mirrored outside the image).
    /// @param y Row coordinate.
    /// @return Partial derivatives (dx, dy); NaN if a coordinate is not finite.
    Gradient<T> gradient(T x, T y) const noexcept {
        const auto vg = evaluate_with_gradient<T, Degree>(coefficients(), x, y);
        return Gradient<T>{vg.dx, vg.dy};
    }

    /// @brief Interpolated value and gradient at (x, y).
    /// @param x Column coordinate (any finite value; mirrored outside the image).
    /// @param y Row coordinate.
    /// @return Value and partial derivatives; NaN if a coordinate is not finite.
    ValueAndGradient<T> value_and_gradient(T x, T y) const noexcept {
        return evaluate_with_gradient<T, Degree>(coefficients(), x, y);
    }

    /// @brief Interpolated second derivatives at (x, y).
    ///
    /// Degrees 0 to 2 give exact values for the piecewise representation (degree 0: zero;
    /// degree 1: dxx = dyy = 0 with a piecewise constant dxy; degree 2: piecewise constant) but
    /// are of limited use; degree 3 or more is recommended, and 5 for a full Newton iteration.
    /// @param x Column coordinate (any finite value; mirrored outside the image).
    /// @param y Row coordinate.
    /// @return Second derivatives (dxx, dxy, dyy); NaN if a coordinate is not finite.
    Hessian<T> hessian(T x, T y) const noexcept {
        const auto r = evaluate_with_hessian<T, Degree>(coefficients(), x, y);
        return Hessian<T>{r.dxx, r.dxy, r.dyy};
    }

    /// @brief Interpolated value, gradient and %Hessian at (x, y).
    ///
    /// Value and gradient are identical to those of `value_and_gradient`. See `hessian` for
    /// the recommended degree.
    /// @param x Column coordinate (any finite value; mirrored outside the image).
    /// @param y Row coordinate.
    /// @return Value, first and second derivatives; NaN if a coordinate is not finite.
    ValueGradientHessian<T> value_gradient_hessian(T x, T y) const noexcept {
        return evaluate_with_hessian<T, Degree>(coefficients(), x, y);
    }

    /// @}
    /// @name Evaluation at many points
    ///
    /// Same results, bit for bit, as the corresponding method called on each point, but usually
    /// faster: the points are processed several at a time. The last bits may differ if the code is
    /// compiled with `-ffast-math`, or by clang with `-ffp-contract=fast`. An output may be the
    /// same span as `xs` or `ys`; any other overlap between spans gives unspecified results.
    /// @snippet quickstart.cpp batch
    /// @{

    /// @brief Evaluate the value at many points.
    /// @param xs Column coordinates.
    /// @param ys Row coordinates, same size as `xs`.
    /// @param out Output values, same size as `xs`.
    /// @throws std::invalid_argument If the spans do not all have the same size; nothing is
    ///         written in that case.
    void values(std::span<const T> xs, std::span<const T> ys, std::span<T> out) const {
        require_same_size(xs.size(), ys, out);
        detail::evaluate_batch<T, Degree, 0>(coefficients(), xs.data(), ys.data(), xs.size(),
                                             [&](std::size_t k, const T& r) { out[k] = r; });
    }

    /// @brief Evaluate the gradient at many points.
    /// @param xs Column coordinates.
    /// @param ys Row coordinates, same size as `xs`.
    /// @param dx Output x derivatives, same size as `xs`.
    /// @param dy Output y derivatives, same size as `xs`.
    /// @throws std::invalid_argument If the spans do not all have the same size; nothing is
    ///         written in that case.
    void gradients(std::span<const T> xs, std::span<const T> ys, std::span<T> dx,
                   std::span<T> dy) const {
        require_same_size(xs.size(), ys, dx, dy);
        detail::evaluate_batch<T, Degree, 1>(coefficients(), xs.data(), ys.data(), xs.size(),
                                             [&](std::size_t k, const ValueAndGradient<T>& r) {
                                                 dx[k] = r.dx;
                                                 dy[k] = r.dy;
                                             });
    }

    /// @brief Evaluate value and gradient at many points.
    /// @param xs Column coordinates.
    /// @param ys Row coordinates, same size as `xs`.
    /// @param v Output values, same size as `xs`.
    /// @param dx Output x derivatives, same size as `xs`.
    /// @param dy Output y derivatives, same size as `xs`.
    /// @throws std::invalid_argument If the spans do not all have the same size; nothing is
    ///         written in that case.
    void values_and_gradients(std::span<const T> xs, std::span<const T> ys, std::span<T> v,
                              std::span<T> dx, std::span<T> dy) const {
        require_same_size(xs.size(), ys, v, dx, dy);
        detail::evaluate_batch<T, Degree, 1>(coefficients(), xs.data(), ys.data(), xs.size(),
                                             [&](std::size_t k, const ValueAndGradient<T>& r) {
                                                 v[k] = r.value;
                                                 dx[k] = r.dx;
                                                 dy[k] = r.dy;
                                             });
    }

    /// @brief Evaluate the second derivatives at many points.
    /// @param xs Column coordinates.
    /// @param ys Row coordinates, same size as `xs`.
    /// @param dxx Output second derivatives along x, same size as `xs`.
    /// @param dxy Output mixed second derivatives, same size as `xs`.
    /// @param dyy Output second derivatives along y, same size as `xs`.
    /// @throws std::invalid_argument If the spans do not all have the same size; nothing is
    ///         written in that case.
    void hessians(std::span<const T> xs, std::span<const T> ys, std::span<T> dxx, std::span<T> dxy,
                  std::span<T> dyy) const {
        require_same_size(xs.size(), ys, dxx, dxy, dyy);
        detail::evaluate_batch<T, Degree, 2>(coefficients(), xs.data(), ys.data(), xs.size(),
                                             [&](std::size_t k, const ValueGradientHessian<T>& r) {
                                                 dxx[k] = r.dxx;
                                                 dxy[k] = r.dxy;
                                                 dyy[k] = r.dyy;
                                             });
    }

    /// @brief Evaluate value, gradient and %Hessian at many points.
    /// @param xs Column coordinates.
    /// @param ys Row coordinates, same size as `xs`.
    /// @param v Output values, same size as `xs`.
    /// @param dx Output x derivatives, same size as `xs`.
    /// @param dy Output y derivatives, same size as `xs`.
    /// @param dxx Output second derivatives along x, same size as `xs`.
    /// @param dxy Output mixed second derivatives, same size as `xs`.
    /// @param dyy Output second derivatives along y, same size as `xs`.
    /// @throws std::invalid_argument If the spans do not all have the same size; nothing is
    ///         written in that case.
    void values_gradients_hessians(std::span<const T> xs, std::span<const T> ys, std::span<T> v,
                                   std::span<T> dx, std::span<T> dy, std::span<T> dxx,
                                   std::span<T> dxy, std::span<T> dyy) const {
        require_same_size(xs.size(), ys, v, dx, dy, dxx, dxy, dyy);
        detail::evaluate_batch<T, Degree, 2>(coefficients(), xs.data(), ys.data(), xs.size(),
                                             [&](std::size_t k, const ValueGradientHessian<T>& r) {
                                                 v[k] = r.value;
                                                 dx[k] = r.dx;
                                                 dy[k] = r.dy;
                                                 dxx[k] = r.dxx;
                                                 dxy[k] = r.dxy;
                                                 dyy[k] = r.dyy;
                                             });
    }

    /// @}
    /// @name Access to the coefficients
    /// @{

    /// @brief Read-only view of the padded coefficient array.
    ///
    /// Rebuilt from the owned storage on each call, so it is valid after copy or move of
    /// the object; the view is invalidated when the object is destroyed or reassigned.
    /// @return View with `pad == required_pad<Degree>`.
    CoeffView<const T> coefficients() const noexcept {
        constexpr std::ptrdiff_t pad = required_pad<Degree>;
        const std::ptrdiff_t stride = width_ + 2 * pad;
        return CoeffView<const T>{storage_.data() + pad * stride + pad, width_, height_, stride,
                                  pad};
    }

    /// @}

private:
    /// Whether the padded storage, in bytes of `double`, is representable by `std::ptrdiff_t`.
    static constexpr bool storage_size_fits(std::ptrdiff_t width, std::ptrdiff_t height) noexcept {
        constexpr std::ptrdiff_t border = 2 * required_pad<Degree>;
        constexpr std::ptrdiff_t max_count =
            PTRDIFF_MAX / static_cast<std::ptrdiff_t>(sizeof(double));
        return width <= max_count - border && height <= max_count - border &&
               width + border <= max_count / (height + border);
    }

    template <class... Spans>
    static void require_same_size(std::size_t n, const Spans&... spans) {
        if (((spans.size() != n) || ...)) {
            throw std::invalid_argument("BSplineImage: all spans must have the same size");
        }
    }

    template <class P>
    void build(ImageView<const P> pixels) {
        constexpr std::ptrdiff_t pad = required_pad<Degree>;
        const std::ptrdiff_t stride = width_ + 2 * pad;

        std::vector<double> work(static_cast<std::size_t>(width_ * height_));
        for (std::ptrdiff_t j = 0; j < height_; ++j) {
            for (std::ptrdiff_t i = 0; i < width_; ++i) {
                work[static_cast<std::size_t>(j * width_ + i)] =
                    static_cast<double>(pixels.at(i, j));
            }
        }
        detail::prefilter_rows<Degree>(work.data(), width_, height_);
        prefilter_columns<Degree>(work.data(), width_, height_, width_);

        storage_.assign(static_cast<std::size_t>(stride * (height_ + 2 * pad)), T(0));
        const CoeffView<T> view{storage_.data() + pad * stride + pad, width_, height_, stride, pad};
        for (std::ptrdiff_t j = 0; j < height_; ++j) {
            for (std::ptrdiff_t i = 0; i < width_; ++i) {
                view.at(i, j) = static_cast<T>(work[static_cast<std::size_t>(j * width_ + i)]);
            }
        }
        fill_mirror_padding(view);
    }

    std::vector<T> storage_;
    std::ptrdiff_t width_;
    std::ptrdiff_t height_;
};

/// @}

}  // namespace bsi
