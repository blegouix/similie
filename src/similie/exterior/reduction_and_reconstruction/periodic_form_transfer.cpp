// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <numbers>

#include <similie/basis_function/periodic_filter.hpp>
#include <similie/basis_function/periodic_stencil.hpp>

#include "periodic_form_transfer.hpp"

namespace sil::exterior {
// Periodic interpolation and integration are circulant. For samples at
// edge centres, integrate the interpolant over [-1/2,1/2]. For vertex
// input integrate over [0,1]. VertexFormProjection and its transpose
// already supply the half-step shift and cos(angle/2), factored out here.
namespace {
struct TransferRows
{
    std::vector<double> mean, collocation, projection, observation;
};

TransferRows transfer_rows(basis_function::Reconstruction basis)
{
    using Method = basis_function::Reconstruction;
    switch (basis) {
    case Method::Constant:
        return {{1.}, {1.}, {1.}, {1.}};
    case Method::Lagrange1:
    case Method::Spline1:
        return {{.75, .25}, {1.}, {1.}, {1.}};
    case Method::Lagrange2:
        // Average the two quadratic half-step traces for reflection symmetry.
        return {{11. / 12., 1. / 12.}, {1.}, {7. / 6., -1. / 6.}, {1.25, -.25}};
    case Method::Spline3:
        // The cubic collocation row is [1,4,1]/6. Integrating a cardinal
        // cubic over a centred cell gives [1,76,230,76,1]/384.
        return {{230. / 384., 152. / 384., 2. / 384.},
                {2. / 3., 1. / 3.},
                {5. / 6., 1. / 6.},
                {11. / 12., 1. / 12.}};
    default:
        throw std::invalid_argument("Unknown periodic polynomial basis");
    }
}
} // namespace

PeriodicFormSymbol PeriodicFormSymbol::evaluate(basis_function::Reconstruction basis, double angle)
{
    if (basis == basis_function::Reconstruction::Fourier) {
        double const x = .5 * angle;
        double const mean = x == 0. ? 1. : std::sin(x) / x;
        // The real Nyquist mode vanishes after the half-cell shift.
        double const shift = std::abs(angle) >= std::numbers::pi ? 0. : 1. / std::cos(x);
        return {mean, shift * mean, shift};
    }
    TransferRows const rows = transfer_rows(basis);
    auto evaluate = [angle](std::vector<double> const& row) {
        double value = 0.;
        for (std::size_t j = 0; j < row.size(); ++j)
            value += row[j] * std::cos(j * angle);
        return value;
    };
    double const scale = evaluate(rows.collocation);
    return {evaluate(rows.mean) / scale,
            evaluate(rows.projection) / scale,
            evaluate(rows.observation) / scale};
}

struct PeriodicFormTransfer::Workspace
{
    int n;
    std::unique_ptr<basis_function::detail::PeriodicFilter> fourier;
    Kokkos::View<PeriodicFormSymbol*> weights;
    Kokkos::View<double*> buffer;
    basis_function::detail::PeriodicStencil mean, inverse, projection, observation;
    Workspace(int size, basis_function::Reconstruction basis) : n(size)
    {
        if (basis != basis_function::Reconstruction::Fourier) {
            TransferRows const rows = transfer_rows(basis);
            buffer = Kokkos::View<double*>("form transfer workspace", n * n * n);
            mean = {n, rows.mean, rows.collocation};
            inverse = {n, rows.collocation, rows.mean};
            projection = {n, rows.projection, rows.collocation};
            observation = {n, rows.observation, rows.mean};
            return;
        }
        fourier = std::make_unique<basis_function::detail::PeriodicFilter>(n);
        weights = Kokkos::View<PeriodicFormSymbol*>("periodic form symbols", n);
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
    int const cells = w.n * w.n * w.n;
    if (size % (components * cells))
        throw std::invalid_argument("Periodic form extent mismatch");
    auto const weights = w.weights;
    auto const integrated = axes;
    for (std::size_t start = 0; start < size; start += components * cells) {
        double* const field = data + start + component;
        if (!w.fourier) {
            auto const& row = vertices ? (reduce ? w.projection : w.observation)
                                       : (reduce ? w.mean : w.inverse);
            for (int d = 0; d < 3; ++d)
                if (axes[d])
                    row.apply(field, w.buffer.data(), w.n, d, components);
            continue;
        }
        w.fourier->apply(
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
