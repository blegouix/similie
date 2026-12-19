// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

#include <similie/exterior/discrete_hodge_star/periodic_hodge.hpp>

#include "periodic_mass.hpp"

namespace sil::feec {
using PeriodicHodge = exterior::PeriodicHodge;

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
        double const s = std::sin(std::numbers::pi * j / cells);
        bound = std::max(bound, 12. * s * s * factors.edge / (h * h * factors.nodal));
    }
    return bound;
}
} // namespace sil::feec
