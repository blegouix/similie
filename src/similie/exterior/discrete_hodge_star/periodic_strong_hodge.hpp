// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <cmath>
#include <numbers>
#include <vector>

#include <similie/basis_function/periodic_form_basis.hpp>
#include <similie/exterior/reduction_and_reconstruction/periodic_form_transfer.hpp>

#include "periodic_hodge.hpp"

namespace sil::exterior {

// R_dual star I_primal on a unit periodic line. Vertices map to centred
// dual intervals and primal intervals map to their midpoints.
inline PeriodicHodgeRows periodic_strong_rows(basis_function::Reconstruction method)
{
    using namespace basis_function;
    if (method == basis_function::Reconstruction::Fourier)
        throw std::invalid_argument("Fourier uses mode weights");
    if (method == basis_function::Reconstruction::Constant)
        return {{1.}, {1.}, {1.}};
    PeriodicHodgeRows rows;
    visit_periodic_polynomial_spans(method, [&](Span const& span) {
        auto add = [&](std::vector<double>& row, double x, bool edge, double weight) {
            FormBasisLine const line = FormBasisLine::evaluate(span, 0, 1., x);
            for (int i = 0; i < line.count(edge); ++i) {
                std::size_t const j = std::abs(line.first + i);
                if (row.size() <= j)
                    row.resize(j + 1);
                row[j] += weight * line.value(i, edge);
            }
        };
        // Reflection pairs the halves of the dual cell. Accumulate both
        // signs of each displacement in the same entry of the row.
        add(rows.collocation, 0., false, 1.);
        GaussLegendreQuadrature<1, 2> const rule;
        for (std::size_t q = 0; q < rule.size; ++q)
            add(rows.nodal, .5 * rule.point(q)[0], false, rule.weight(q));
        add(rows.edge, .5, true, 1.);
    });
    return rows;
}

inline std::vector<PeriodicHodgeSymbol> periodic_strong_spectrum(
        int cells,
        basis_function::Reconstruction method)
{
    if (cells < 2)
        throw std::invalid_argument("Invalid periodic line size");
    if (method != basis_function::Reconstruction::Fourier)
        return periodic_strong_rows(method).spectrum(cells);
    std::vector<PeriodicHodgeSymbol> spectrum(cells);
    for (int k = 0; k <= cells / 2; ++k) {
        double const angle = std::numbers::pi * (2. * k / cells);
        double const mean = PeriodicFormSymbol::evaluate(method, angle).mean;
        spectrum[k] = {mean, 1. / mean};
        if (k)
            spectrum[cells - k] = spectrum[k];
    }
    return spectrum;
}

inline PeriodicHodge periodic_strong_hodge(
        double h,
        int cells,
        basis_function::Reconstruction method)
{
    if (method == basis_function::Reconstruction::Constant)
        return {};
    if (method == basis_function::Reconstruction::Fourier)
        return PeriodicHodge(h, periodic_strong_spectrum(cells, method));
    return PeriodicHodge(h, cells, periodic_strong_rows(method));
}
} // namespace sil::exterior
