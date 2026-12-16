// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <numbers>

#include <similie/basis_function/periodic_filter.hpp>

#include "periodic_form_transfer.hpp"

namespace sil::exterior {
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

struct PeriodicFormTransfer::Workspace : basis_function::detail::PeriodicFilter
{
    Kokkos::View<PeriodicFormSymbol*> weights;

    Workspace(int size, basis_function::Reconstruction basis)
        : PeriodicFilter(size)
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
    auto const weights = w.weights;
    auto const integrated = axes;
    for (std::size_t start = 0; start < size; start += components * cells) {
        double* const field = data + start + component;
        w.apply(
                field,
                field,
                components,
                KOKKOS_LAMBDA(std::array<int, 3> const& k) {
                    double factor = 1.;
                    for (int d = 0; d < 3; ++d)
                        if (integrated[d]) {
                            auto const s = weights(k[d]);
                            if (vertices)
                                factor *= reduce ? s.vertex_projection
                                                 : s.vertex_observation / s.mean;
                            else
                                factor *= reduce ? s.mean : 1. / s.mean;
                        }
                    return factor;
                });
    }
}
} // namespace sil::exterior
