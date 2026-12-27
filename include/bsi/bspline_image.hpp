// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// @file
/// @brief Owning B-spline image interpolator with compile-time degree (layer 1, host only).

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "bsi/config.hpp"
#include "bsi/detail/evaluate_batch.hpp"
#include "bsi/detail/parallel.hpp"
#include "bsi/detail/prefilter_packets.hpp"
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
/// **Cost.** Construction filters the whole image once and, unless `T` is `double`, needs a
/// temporary `double` copy of it.
/// The object then holds one `T` per pixel, plus the border. An evaluation reads
/// \f$(n+1)^2\f$ coefficients, with \f$n\f$ the degree.
///
/// **Threads.** All evaluation methods are `const` and share no hidden state: several threads may
/// use the same object without a lock, as long as none assigns to it. Construction and the batch
/// methods run in the calling thread, unless their last parameter `n_threads` is greater than 1.
/// They then share the work between at most `n_threads` threads, the calling one included, created
/// for the call; a small task uses fewer. The results are the same, bit for bit, whatever
/// `n_threads`. Leave it at 1 if the caller already runs one thread per core.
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
    /// @param n_threads Largest number of threads used, at least 1.
    /// @throws std::invalid_argument If `data` is null, `width < 1`, `height < 1`,
    ///         `stride < width`, the dimensions are too large to be addressed, or `n_threads < 1`.
    /// @throws std::bad_alloc If the memory cannot be allocated.
    template <Pixel P>
    explicit BSplineImage(ImageView<const P> pixels, int n_threads = 1)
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
        detail::require_thread_count(n_threads);
        build(pixels, n_threads);
    }

    /// @brief Build the interpolator from a mutable image view.
    ///
    /// Same as the read-only overload; template deduction cannot apply the implicit
    /// `ImageView<P>` to `ImageView<const P>` conversion, hence this forwarding overload.
    /// @tparam P Pixel type (`uint8_t`, `uint16_t`, `float` or `double`).
    /// @param pixels Input image; it is copied.
    /// @param n_threads Largest number of threads used, at least 1.
    /// @throws std::invalid_argument As for the read-only overload.
    template <Pixel P>
    explicit BSplineImage(ImageView<P> pixels, int n_threads = 1)
        : BSplineImage(ImageView<const P>(pixels), n_threads) {}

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
    /// @param n_threads Largest number of threads used, at least 1.
    /// @throws std::invalid_argument If the spans do not all have the same size, or if
    ///         `n_threads < 1`; nothing is written in that case.
    void values(std::span<const T> xs, std::span<const T> ys, std::span<T> out,
                int n_threads = 1) const {
        require_same_size(xs.size(), ys, out);
        evaluate_all<0>(xs, ys, n_threads, [&](std::size_t k, const T& r) { out[k] = r; });
    }

    /// @brief Evaluate the gradient at many points.
    /// @param xs Column coordinates.
    /// @param ys Row coordinates, same size as `xs`.
    /// @param dx Output x derivatives, same size as `xs`.
    /// @param dy Output y derivatives, same size as `xs`.
    /// @param n_threads Largest number of threads used, at least 1.
    /// @throws std::invalid_argument If the spans do not all have the same size, or if
    ///         `n_threads < 1`; nothing is written in that case.
    void gradients(std::span<const T> xs, std::span<const T> ys, std::span<T> dx, std::span<T> dy,
                   int n_threads = 1) const {
        require_same_size(xs.size(), ys, dx, dy);
        evaluate_all<1>(xs, ys, n_threads, [&](std::size_t k, const ValueAndGradient<T>& r) {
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
    /// @param n_threads Largest number of threads used, at least 1.
    /// @throws std::invalid_argument If the spans do not all have the same size, or if
    ///         `n_threads < 1`; nothing is written in that case.
    void values_and_gradients(std::span<const T> xs, std::span<const T> ys, std::span<T> v,
                              std::span<T> dx, std::span<T> dy, int n_threads = 1) const {
        require_same_size(xs.size(), ys, v, dx, dy);
        evaluate_all<1>(xs, ys, n_threads, [&](std::size_t k, const ValueAndGradient<T>& r) {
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
    /// @param n_threads Largest number of threads used, at least 1.
    /// @throws std::invalid_argument If the spans do not all have the same size, or if
    ///         `n_threads < 1`; nothing is written in that case.
    void hessians(std::span<const T> xs, std::span<const T> ys, std::span<T> dxx, std::span<T> dxy,
                  std::span<T> dyy, int n_threads = 1) const {
        require_same_size(xs.size(), ys, dxx, dxy, dyy);
        evaluate_all<2>(xs, ys, n_threads, [&](std::size_t k, const ValueGradientHessian<T>& r) {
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
    /// @param n_threads Largest number of threads used, at least 1.
    /// @throws std::invalid_argument If the spans do not all have the same size, or if
    ///         `n_threads < 1`; nothing is written in that case.
    void values_gradients_hessians(std::span<const T> xs, std::span<const T> ys, std::span<T> v,
                                   std::span<T> dx, std::span<T> dy, std::span<T> dxx,
                                   std::span<T> dxy, std::span<T> dyy, int n_threads = 1) const {
        require_same_size(xs.size(), ys, v, dx, dy, dxx, dxy, dyy);
        evaluate_all<2>(xs, ys, n_threads, [&](std::size_t k, const ValueGradientHessian<T>& r) {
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

    /// Evaluate all the points and pass each result to `store(k, result)`.
    template <int Order, class Store>
    void evaluate_all(std::span<const T> xs, std::span<const T> ys, int n_threads,
                      const Store& store) const {
        detail::require_thread_count(n_threads);
        detail::parallel_slices(static_cast<std::ptrdiff_t>(xs.size()),
                                detail::min_points_per_thread<Degree>, n_threads,
                                [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
                                    const auto first = static_cast<std::size_t>(begin);
                                    detail::evaluate_batch<T, Degree, Order>(
                                        coefficients(), xs.data() + begin, ys.data() + begin,
                                        static_cast<std::size_t>(end - begin),
                                        [&](std::size_t k, const auto& r) { store(first + k, r); });
                                });
    }

    template <class P>
    void build(ImageView<const P> pixels, int n_threads) {
        constexpr std::ptrdiff_t pad = required_pad<Degree>;
        const std::ptrdiff_t stride = width_ + 2 * pad;
        storage_.assign(static_cast<std::size_t>(stride * (height_ + 2 * pad)), T(0));
        const CoeffView<T> view{storage_.data() + pad * stride + pad, width_, height_, stride, pad};

        if constexpr (std::same_as<T, double>) {
            filter(pixels, view.origin, stride, n_threads);
        } else {
            const auto buffer = std::make_unique_for_overwrite<double[]>(
                static_cast<std::size_t>(width_ * height_));
            const double* const work = buffer.get();
            filter(pixels, buffer.get(), width_, n_threads);
            detail::parallel_slices(height_, detail::min_pixels_per_thread / width_, n_threads,
                                    [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
                                        for (std::ptrdiff_t j = begin; j < end; ++j) {
                                            for (std::ptrdiff_t i = 0; i < width_; ++i) {
                                                view.at(i, j) =
                                                    static_cast<T>(work[j * width_ + i]);
                                            }
                                        }
                                    });
        }
        fill_mirror_padding(view);
    }

    /// Write the coefficients of `pixels` to `out`, whose rows are `stride` elements apart.
    template <class P>
    void filter(ImageView<const P> pixels, double* out, std::ptrdiff_t stride,
                int n_threads) const {
        detail::parallel_slices(
            height_, detail::min_pixels_per_thread / width_, n_threads,
            [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
                for (std::ptrdiff_t j = begin; j < end; ++j) {
                    for (std::ptrdiff_t i = 0; i < width_; ++i) {
                        out[j * stride + i] = static_cast<double>(pixels.at(i, j));
                    }
                }
                detail::prefilter_rows<Degree>(out + begin * stride, width_, end - begin, stride);
            });
        if constexpr (pole_count<Degree> > 0) {
            detail::parallel_slices(
                width_, detail::min_pixels_per_thread / height_, n_threads,
                [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
                    if (end - begin == width_) {  // a single thread gains nothing from packets
                        prefilter_columns<Degree>(out, width_, height_, stride);
                    } else {
                        detail::prefilter_column_packets<Degree>(out + begin, end - begin, height_,
                                                                 stride);
                    }
                });
        }
    }

    std::vector<T> storage_;
    std::ptrdiff_t width_;
    std::ptrdiff_t height_;
};

/// @}

}  // namespace bsi
