// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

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
} // namespace sil::feec
