// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include <ddc/ddc.hpp>
#include <ddc/kernels/fft.hpp>

#include "concepts.hpp"

namespace sil::basis_function {

// Mean of a mode over a unit interval centred at the sample point.
KOKKOS_FUNCTION inline double fourier_cell_mean(double angle)
{
    double const x = .5 * angle;
    return x == 0. ? 1. : Kokkos::sin(x) / x;
}

template <class Grid>
struct FourierGrid : ddc::PeriodicSampling<ddc::Fourier<typename Grid::continuous_dimension_type>>
{
};

/** One component of a periodic differential form on a uniform grid.
 * \important This operator and documentation is fully AI-generated.
 * Each direction is either sampled at vertices or integrated along
 * positively oriented edges starting at those vertices. A face has two
 * integrated directions. The endpoint of a period is never duplicated.
 * Coefficients use the full complex spectrum of a real field, with phase
 * measured from the first mesh point.
 */
template <class... Grid>
struct FourierBasis
{
    static constexpr int dimension = sizeof...(Grid);
    using Mesh = ddc::DiscreteDomain<Grid...>;
    using Spectrum = ddc::DiscreteDomain<FourierGrid<Grid>...>;
    using Mode = ddc::DiscreteElement<FourierGrid<Grid>...>;
    using Point = ddc::Coordinate<typename Grid::continuous_dimension_type...>;
    using Vector = std::array<double, dimension>;
    using Complex = Kokkos::complex<double>;

    Mesh mesh;
    Spectrum spectrum;
    std::array<bool, dimension> integrated;
    Vector origin, spacing;
    std::array<int, dimension> size;

    explicit FourierBasis(Mesh const& domain, std::array<bool, dimension> axes = {})
        : FourierBasis(
                  domain,
                  axes,
                  {double(ddc::coordinate(ddc::DiscreteElement<Grid>(domain.front())))...},
                  {ddc::step<Grid>()...})
    {
    }
    // Auxiliary logical meshes need no process-wide DDC coordinate registration.
    FourierBasis(
            Mesh const& domain,
            std::array<bool, dimension> axes,
            Vector const& start,
            Vector const& step)
        : mesh(domain)
        , spectrum(ddc::fourier_mesh<FourierGrid<Grid>...>(domain, true))
        , integrated(axes)
        , origin(start)
        , spacing(step)
        , size {int(domain.template extent<Grid>())...}
    {
        static_assert(dimension > 0 && dimension <= 3);
        for (int d = 0; d < dimension; ++d)
            if (size[d] < 2 || !(spacing[d] > 0.))
                throw std::invalid_argument(
                        "Fourier reconstruction requires at least two uniformly spaced points per "
                        "axis");
    }

    KOKKOS_FUNCTION double angle(Mode const& k, int d) const
    {
        int const i = ddc::detail::array(k)[d];
        return 2. * std::numbers::pi * (i > size[d] / 2 ? i - size[d] : i) / size[d];
    }

    KOKKOS_FUNCTION bool nyquist(Mode const& k, int d) const
    {
        return 2 * ddc::detail::array(k)[d] == size[d];
    }

    // Inverse of the edge integral h exp(i theta/2) sinc(theta/2).
    // Multiplication by the incidence symbol exp(i theta)-1 gives i k.
    KOKKOS_FUNCTION Complex edge_factor(Mode const& k, int d) const
    {
        double const x = .5 * angle(k, d);
        if (x == 0.)
            return {1. / spacing[d], 0.};
        return {nyquist(k, d) ? 0. : x / (spacing[d] * Kokkos::tan(x)), -x / spacing[d]};
    }

    KOKKOS_FUNCTION Complex correction(Mode const& k) const
    {
        Complex value(1., 0.);
        for (int d = 0; d < dimension; ++d)
            if (integrated[d])
                value *= edge_factor(k, d);
        return value;
    }

    // A real Nyquist coefficient represents a cosine at vertices. Its
    // derivative is a sine, including when several axes are at Nyquist.
    KOKKOS_FUNCTION Complex phase(Mode const& k, Vector const& offset) const
    {
        Complex value(1., 0.);
        for (int d = 0; d < dimension; ++d) {
            double const t = angle(k, d) * offset[d];
            if (nyquist(k, d))
                value *= integrated[d] ? Complex(0., Kokkos::sin(t)) : Complex(Kokkos::cos(t), 0.);
            else
                value *= Complex(Kokkos::cos(t), Kokkos::sin(t));
        }
        return value;
    }

    KOKKOS_FUNCTION Vector offset(Point const& point) const
    {
        Vector x {ddc::get<typename Grid::continuous_dimension_type>(point)...};
        for (int d = 0; d < dimension; ++d)
            x[d] = (x[d] - origin[d]) / spacing[d];
        return x;
    }
};

namespace detail {
// DDC uses mutable FFT input spans. Keep both work arrays separate from
// caller storage, including in the adjoint, and reuse them between calls.
template <class Exec, class... Grid>
class FourierTransform
{
    using Basis = FourierBasis<Grid...>;
    using Complex = typename Basis::Complex;
    using Space = typename Exec::memory_space;
    using Allocator = ddc::KokkosAllocator<Complex, Space>;
    using Node = ddc::DiscreteElement<Grid...>;
    using Mode = typename Basis::Mode;
    Exec m_exec;
    Basis m_basis;
    mutable ddc::Chunk<Complex, typename Basis::Mesh, Allocator> m_physical;
    mutable ddc::Chunk<Complex, typename Basis::Spectrum, Allocator> m_spectral;

public:
    FourierTransform(Exec const& exec, Basis const& basis)
        : m_exec(exec)
        , m_basis(basis)
        , m_physical(basis.mesh, Allocator())
        , m_spectral(basis.spectrum, Allocator())
    {
    }

    template <bool Build, class Coefficients, class Samples>
    void forward(
            Coefficients const& coefficients,
            Samples const& samples,
            typename Basis::Vector const& shift = {}) const
    {
        Basis const basis = m_basis;
        if (samples.domain() != basis.mesh || coefficients.domain() != basis.spectrum)
            throw std::invalid_argument("Fourier transform domain mismatch");
        auto const physical = m_physical.span_view();
        auto const spectral = m_spectral.span_view();
        ddc::parallel_for_each(
                m_exec,
                basis.mesh,
                KOKKOS_LAMBDA(Node i) { physical(i) = Complex(samples(i), 0.); });
        ddc::
                fft(m_exec,
                    spectral,
                    physical,
                    {Build ? ddc::FFT_Normalization::FORWARD : ddc::FFT_Normalization::OFF});
        ddc::parallel_for_each(
                m_exec,
                basis.spectrum,
                KOKKOS_LAMBDA(Mode k) {
                    if (Build)
                        coefficients(k) = basis.correction(k) * spectral(k);
                    else
                        coefficients(k) += Kokkos::conj(basis.phase(k, shift)) * spectral(k);
                });
    }

    template <bool Build, class Samples, class Coefficients>
    void backward(
            Samples const& samples,
            Coefficients const& coefficients,
            typename Basis::Vector const& shift = {}) const
    {
        Basis const basis = m_basis;
        if (samples.domain() != basis.mesh || coefficients.domain() != basis.spectrum)
            throw std::invalid_argument("Fourier transform domain mismatch");
        auto const physical = m_physical.span_view();
        auto const spectral = m_spectral.span_view();
        ddc::parallel_for_each(
                m_exec,
                basis.spectrum,
                KOKKOS_LAMBDA(Mode k) {
                    if (Build)
                        spectral(k) = Kokkos::conj(basis.correction(k)) * coefficients(k);
                    else
                        spectral(k) = basis.phase(k, shift) * coefficients(k);
                });
        ddc::
                ifft(m_exec,
                     physical,
                     spectral,
                     {Build ? ddc::FFT_Normalization::BACKWARD : ddc::FFT_Normalization::OFF});
        ddc::parallel_for_each(
                m_exec,
                basis.mesh,
                KOKKOS_LAMBDA(Node i) { samples(i) = physical(i).real(); });
    }
};
} // namespace detail

template <class Exec, class... Grid>
class FourierBuilderND
{
    detail::FourierTransform<Exec, Grid...> m_transform;

public:
    static constexpr int dimension = sizeof...(Grid);
    FourierBuilderND(Exec const& exec, FourierBasis<Grid...> const& basis)
        : m_transform(exec, basis)
    {
    }
    template <class Coefficients, class Samples>
    void operator()(Coefficients const& coefficients, Samples const& samples) const
    {
        m_transform.template forward<true>(coefficients, samples);
    }
    template <class Samples, class Coefficients>
    void adjoint(Samples const& samples, Coefficients const& coefficients) const
    {
        m_transform.template backward<true>(samples, coefficients);
    }
};

template <class Exec, class Grid>
using FourierBuilder = FourierBuilderND<Exec, Grid>;

template <class... Grid>
class FourierEvaluatorND
{
    using Basis = FourierBasis<Grid...>;
    Basis m_basis;

public:
    static constexpr int dimension = sizeof...(Grid);
    explicit FourierEvaluatorND(Basis const& basis) : m_basis(basis) {}
    template <class Coefficients>
    KOKKOS_FUNCTION double operator()(
            typename Basis::Point const& point,
            Coefficients const& coefficients) const
    {
        KOKKOS_ASSERT(coefficients.domain() == m_basis.spectrum);
        auto const offset = m_basis.offset(point);
        double value = 0.;
        ddc::device_for_each(m_basis.spectrum, [&](typename Basis::Mode k) {
            value += (coefficients(k) * m_basis.phase(k, offset)).real();
        });
        return value;
    }
    template <class Coefficients>
    KOKKOS_FUNCTION void adjoint(
            Coefficients const& coefficients,
            typename Basis::Point const& point,
            double value) const
    {
        KOKKOS_ASSERT(coefficients.domain() == m_basis.spectrum);
        auto const offset = m_basis.offset(point);
        ddc::device_for_each(m_basis.spectrum, [&](typename Basis::Mode k) {
            auto const weight = m_basis.phase(k, offset);
            Kokkos::atomic_add(&coefficients(k).real(), value * weight.real());
            Kokkos::atomic_add(&coefficients(k).imag(), -value * weight.imag());
        });
    }
};

template <class Grid>
using FourierEvaluator = FourierEvaluatorND<Grid>;

// Bulk evaluation on the original grid translated by a fraction of a
// mesh step per axis. The adjoint adds to the full complex coefficient
// dual using the real part of the Hermitian inner product.
template <class Exec, class... Grid>
class FourierGridEvaluator
{
    detail::FourierTransform<Exec, Grid...> m_transform;
    typename FourierBasis<Grid...>::Vector m_shift;

public:
    FourierGridEvaluator(
            Exec const& exec,
            FourierBasis<Grid...> const& basis,
            typename FourierBasis<Grid...>::Vector const& shift = {})
        : m_transform(exec, basis)
        , m_shift(shift)
    {
    }
    template <class Samples, class Coefficients>
    void operator()(Samples const& samples, Coefficients const& coefficients) const
    {
        m_transform.template backward<false>(samples, coefficients, m_shift);
    }
    template <class Coefficients, class Samples>
    void adjoint(Coefficients const& coefficients, Samples const& samples) const
    {
        m_transform.template forward<false>(coefficients, samples, m_shift);
    }
};
} // namespace sil::basis_function
