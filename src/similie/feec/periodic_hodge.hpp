// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

#include <similie/exterior/discrete_hodge_star/periodic_hodge.hpp>
#include <similie/exterior/quadrature/periodic_trapezoid.hpp>

#include "galerkin.hpp"

namespace sil::feec {
using PeriodicHodge = exterior::PeriodicHodge;

using PeriodicMass = exterior::PeriodicHodgeSymbol;

template <class... Grid>
KOKKOS_FUNCTION double fourier_mass(
        basis_function::FourierBasis<Grid...> const& basis,
        typename basis_function::FourierBasis<Grid...>::Mode const& k)
{
    return exterior::fourier_hodge(basis, k, exterior::Formulation::FEEC);
}

// Use the same reference integration rule for a mapped Gram action
// and its translation-invariant line factors. Two samples per cell
// integrate resolved Fourier products, including the real Nyquist modes.
template <std::size_t Dimension, class Apply>
decltype(auto) with_periodic_gram_rule(basis_function::Reconstruction method, Apply const& apply)
{
    if (method == basis_function::Reconstruction::Fourier)
        return apply(exterior::PeriodicTrapezoidQuadrature<2, Dimension> {});
    switch (basis_function::degree(method)) {
    case 1:
        return apply(exterior::GaussLegendreQuadrature<Dimension, 2> {});
    case 2:
        return apply(exterior::GaussLegendreQuadrature<Dimension, 3> {});
    case 3:
        return apply(exterior::GaussLegendreQuadrature<Dimension, 4> {});
    }
    throw std::invalid_argument("Unsupported periodic polynomial degree");
}

inline exterior::PeriodicHodgeRows periodic_mass_rows(
        int cells,
        basis_function::Reconstruction method)
{
    if (cells < 2)
        throw std::invalid_argument("Invalid periodic line size");
    exterior::detail::PeriodicLine const line(method, cells);
    auto const volume = with_periodic_gram_rule<1>(method, [&](auto const& rule) {
        return line.volume(rule);
    });
    // Change both arguments from controls to cochains. Sampling the
    // nodal basis at vertices assembles C^T C with the same test action.
    std::vector<double> collocation {1.};
    if (method != basis_function::Reconstruction::Fourier)
        collocation = line.response<
                0>(line.volume(exterior::PeriodicTrapezoidQuadrature<1> {}), TestFormReduction {});
    return {line.response<0>(volume, TestFormReduction {}),
            line.response<1>(volume, TestFormReduction {}),
            std::move(collocation)};
}

inline std::vector<PeriodicMass> periodic_mass_spectrum(
        int cells,
        basis_function::Reconstruction method)
{
    if (method == basis_function::Reconstruction::Fourier)
        return exterior::periodic_line_spectrum(cells, [](double angle, bool nyquist) {
            return PeriodicMass::fourier(angle, nyquist, exterior::Formulation::FEEC);
        });
    return periodic_mass_rows(cells, method).spectrum(cells);
}

inline PeriodicHodge periodic_feec_hodge(double h, int cells, basis_function::Reconstruction method)
{
    if (method == basis_function::Reconstruction::Constant)
        return {};
    if (method == basis_function::Reconstruction::Fourier)
        return PeriodicHodge(h, periodic_mass_spectrum(cells, method));
    return PeriodicHodge(h, cells, periodic_mass_rows(cells, method));
}

/** Upper bound for the squared exterior derivative norm on a periodic cube.
 * In mass-normalized coordinates each mode acts by exterior multiplication.
 * Its squared norm is bounded by the sum of the three directional maxima.
 * \important This operator and documentation is fully AI-generated.
 */
inline double periodic_derivative_norm_squared_bound(
        PeriodicHodge const& hodge,
        double h,
        int cells)
{
    if (!(h > 0.) || cells < 2)
        throw std::invalid_argument("Invalid periodic mesh");
    if (!hodge)
        return 12. / (h * h);
    double bound = 0.;
    for (int j = 1; j <= cells / 2; ++j) {
        exterior::PeriodicHodgeSymbol const factors = hodge.symbol(j);
        double const angle = 2. * std::numbers::pi * j / cells;
        bound = std::max(bound, 3. * factors.laplacian(angle, h));
    }
    return bound;
}
} // namespace sil::feec
