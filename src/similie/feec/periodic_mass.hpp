// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <cmath>
#include <numbers>
#include <vector>

#include <similie/basis_function/periodic_form_basis.hpp>
#include <similie/exterior/discrete_hodge_star/periodic_hodge_symbol.hpp>

#include "galerkin.hpp"

namespace sil::feec {

using PeriodicMass = exterior::PeriodicHodgeSymbol;

// A translated test/trial pair contributes to the same diagonal of
// the global Gram matrix. Assemble one row by relative displacement.
template <exterior::QuadratureConcept Rule, class Lines>
std::vector<double> periodic_gram_row(Rule const& rule, Lines const& lines, bool edge)
{
    int const count = lines.front().count(edge);
    std::vector<double> row(count);
    assemble_bilinear_form(
            rule,
            count,
            count,
            [](auto const&, std::size_t) { return 1.; },
            [&](std::size_t trial, auto const&, std::size_t q) {
                return lines[q].value(trial, edge);
            },
            [&](std::size_t test, double trial, auto const&, std::size_t q) {
                return lines[q].value(test, edge) * trial;
            },
            [&](std::size_t test, std::size_t trial, double entry) {
                row[test > trial ? test - trial : trial - test] += entry;
            });
    return row;
}

inline exterior::PeriodicHodgeRows periodic_mass_rows(
        int cells,
        basis_function::Reconstruction method)
{
    if (cells < 2)
        throw std::invalid_argument("Invalid periodic line size");
    exterior::PeriodicHodgeRows rows;
    basis_function::visit_periodic_form_basis(
            cells,
            method,
            [&](auto const& rule, auto const& trace, auto const& lines) {
                std::vector<double> const nodal = periodic_gram_row(rule, lines, false);
                std::vector<double> const edge = periodic_gram_row(rule, lines, true);
                // Both degrees use the same change of coordinates: integrating
                // E_i over a cell gives the nodal collocation weights, by the
                // commuting derivative relation. Divide by C* C to pull the
                // control Gram back to vertex values and unit edge integrals.
                std::vector<double> collocation(trace.count(false));
                for (int i = 0; i < trace.count(false); ++i)
                    for (int j = 0; j < trace.count(false); ++j)
                        collocation[std::abs(i - j)]
                                += trace.value(i, false) * trace.value(j, false);
                // Sum equally weighted patches in both numerator and denominator.
                auto add = [](std::vector<double>& target, std::vector<double> const& row) {
                    target.resize(row.size());
                    for (std::size_t i = 0; i < row.size(); ++i)
                        target[i] += row[i];
                };
                add(rows.nodal, nodal);
                add(rows.edge, edge);
                add(rows.collocation, collocation);
            });
    return rows;
}

inline std::vector<PeriodicMass> periodic_mass_spectrum(
        int cells,
        basis_function::Reconstruction method)
{
    return periodic_mass_rows(cells, method).spectrum(cells);
}
} // namespace sil::feec
