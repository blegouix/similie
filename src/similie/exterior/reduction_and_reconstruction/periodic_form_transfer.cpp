// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <numbers>

#include <similie/basis_function/fourier.hpp>

#include "periodic_form_transfer.hpp"

namespace sil::exterior {
namespace {
template <int D>
struct Axis
{
};
template <int D>
struct Grid : ddc::UniformPointSampling<Axis<D>>
{
};
using Mesh = ddc::DiscreteDomain<Grid<0>, Grid<1>, Grid<2>>;
using Spectrum = ddc::DiscreteDomain<
        basis_function::FourierGrid<Grid<0>>,
        basis_function::FourierGrid<Grid<1>>,
        basis_function::FourierGrid<Grid<2>>>;
using Complex = Kokkos::complex<double>;
} // namespace

// Periodic interpolation and integration are circulant. For samples at
// edge centres, integrate the interpolant over [-1/2,1/2]. For vertex
// input integrate over [0,1]. VertexFormProjection and its transpose
// already supply the half-step shift and cos(angle/2), factored out here.
PeriodicFormSymbol PeriodicFormSymbol::evaluate(basis_function::Reconstruction basis, double angle)
{
    using Method = basis_function::Reconstruction;
    double const c = std::cos(angle);
    switch (basis) {
    case Method::Constant:
        return {1., 1., 1.};
    case Method::Lagrange1:
    case Method::Spline1:
        return {(3. + c) / 4., 1., 1.};
    case Method::Lagrange2:
        // Centred quadratic mean [1,22,1]/24. Average the two possible
        // quadratic traces at a half step to preserve reflection symmetry.
        return {(11. + c) / 12., (7. - c) / 6., (5. - c) / 4.};
    case Method::Spline3: {
        // Divide by the periodic cubic collocation symbol [1,4,1]/6.
        // Integrating a cardinal cubic over one centred cell gives the
        // quartic weights [1,76,230,76,1]/384.
        double const collocation = (2. + c) / 3.;
        return {(230. + 152. * c + 2. * std::cos(2. * angle)) / (384. * collocation),
                (5. + c) / (6. * collocation),
                (11. + c) / (12. * collocation)};
    }
    case Method::Fourier: {
        double const x = .5 * angle;
        double const mean = x == 0. ? 1. : std::sin(x) / x;
        // The real Nyquist mode vanishes after the half-cell shift.
        double const shift = std::abs(angle) >= std::numbers::pi ? 0. : 1. / std::cos(x);
        return {mean, shift * mean, shift};
    }
    }
    throw std::invalid_argument("Unknown periodic basis");
}

struct PeriodicFormTransfer::Workspace
{
    int n;
    Mesh mesh;
    Spectrum spectrum;
    ddc::Chunk<double, Mesh, ddc::DeviceAllocator<double>> samples;
    ddc::Chunk<Complex, Spectrum, ddc::DeviceAllocator<Complex>> modes;
    Kokkos::View<PeriodicFormSymbol*> weights;

    Workspace(int size, basis_function::Reconstruction basis)
        : n(size)
        , mesh(Mesh::discrete_element_type(0, 0, 0), Mesh::discrete_vector_type(n, n, n))
        , spectrum(
                  ddc::fourier_mesh<
                          basis_function::FourierGrid<Grid<0>>,
                          basis_function::FourierGrid<Grid<1>>,
                          basis_function::FourierGrid<Grid<2>>>(mesh, false))
        , samples(mesh, ddc::DeviceAllocator<double>())
        , modes(spectrum, ddc::DeviceAllocator<Complex>())
        , weights("periodic form symbols", n)
    {
        auto host = Kokkos::create_mirror_view(weights);
        for (int i = 0; i < n; ++i)
            host(i) = PeriodicFormSymbol::
                    evaluate(basis, std::numbers::pi * (2 * std::min(i, n - i) / double(n)));
        Kokkos::deep_copy(weights, host);
    }
};
PeriodicFormTransfer::PeriodicFormTransfer(int n, basis_function::Reconstruction basis)
{
    if (n < 2)
        throw std::invalid_argument("Invalid periodic line size");
    if (basis != basis_function::Reconstruction::Constant)
        m_workspace = std::make_shared<Workspace>(n, basis);
}

void PeriodicFormTransfer::apply(
        double* data,
        std::size_t size,
        int components,
        int component,
        std::array<bool, 3> const& axes,
        bool reduce,
        bool vertices) const
{
    Workspace& w = *m_workspace;
    int const cells = w.mesh.size();
    if (size % (components * cells))
        throw std::invalid_argument("Periodic form extent mismatch");
    auto const samples = w.samples.span_view();
    auto const modes = w.modes.span_view();
    auto const weights = w.weights;
    auto const integrated = axes;
    Kokkos::DefaultExecutionSpace const exec;
    for (std::size_t start = 0; start < size; start += components * cells) {
        double* const field = data + start + component;
        double* const buffer = samples.data_handle();
        Kokkos::parallel_for(
                "gather form component",
                cells,
                KOKKOS_LAMBDA(int i) { buffer[i] = field[components * i]; });
        ddc::fft(exec, modes, samples, {ddc::FFT_Normalization::FORWARD});
        ddc::parallel_for_each(
                "periodic form transfer",
                exec,
                w.spectrum,
                KOKKOS_LAMBDA(Spectrum::discrete_element_type k) {
                    double factor = 1.;
                    for (int d = 0; d < 3; ++d)
                        if (integrated[d]) {
                            auto const s = weights(ddc::detail::array(k)[d]);
                            if (vertices)
                                factor *= reduce ? s.vertex_projection
                                                 : s.vertex_observation / s.mean;
                            else
                                factor *= reduce ? s.mean : 1. / s.mean;
                        }
                    modes(k) *= factor;
                });
        ddc::ifft(exec, samples, modes, {ddc::FFT_Normalization::OFF});
        Kokkos::parallel_for(
                "scatter form component",
                cells,
                KOKKOS_LAMBDA(int i) { field[components * i] = buffer[i]; });
    }
}
} // namespace sil::exterior
