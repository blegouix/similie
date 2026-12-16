// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <cmath>
#include <numbers>
#include <vector>

#include <similie/basis_function/periodic_form_basis.hpp>

#include "galerkin.hpp"

namespace sil::feec {

struct PeriodicMass
{
    double nodal, edge;
};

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

// Pair opposite diagonals in the cosine transform of a symmetric row.
inline double periodic_symbol(std::vector<double> const& row, double angle)
{
    double result = 0.;
    for (std::size_t i = 0; i < row.size(); ++i)
        result += row[i] * std::cos(angle * i);
    return result;
}

inline std::vector<PeriodicMass> periodic_mass_spectrum(
        int cells,
        basis_function::Reconstruction method)
{
    if (cells < 2)
        throw std::invalid_argument("Invalid periodic line size");
    std::vector<PeriodicMass> mass(cells);
    int patches = 0;
    basis_function::visit_periodic_form_basis(
            cells,
            method,
            [&](auto const& rule, auto const& trace, auto const& lines) {
                ++patches;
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
                for (int k = 0; k <= cells / 2; ++k) {
                    double const angle = std::numbers::pi * (2. * k / cells);
                    double const scale = periodic_symbol(collocation, angle);
                    if (!(scale > 0.))
                        throw std::invalid_argument("Singular periodic collocation");
                    mass[k].nodal += periodic_symbol(nodal, angle) / scale;
                    mass[k].edge += periodic_symbol(edge, angle) / scale;
                }
            });
    for (int k = 0; k <= cells / 2; ++k) {
        mass[k].nodal /= patches;
        mass[k].edge /= patches;
        if (!(mass[k].nodal > 0. && mass[k].edge > 0.))
            throw std::invalid_argument("Invalid periodic mass");
    }
    for (int k = cells / 2 + 1; k < cells; ++k)
        mass[k] = mass[cells - k];
    return mass;
}
} // namespace sil::feec
