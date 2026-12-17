// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace sil::exterior {
struct PeriodicHodgeSymbol
{
    double nodal, edge;
};

// Each row groups opposite offsets. Both degrees use the same change
// of coordinates from controls to cochains, by the commuting derivative.
struct PeriodicHodgeRows
{
    std::vector<double> nodal, edge, collocation;

    PeriodicHodgeSymbol symbol(double angle) const
    {
        auto evaluate = [angle](std::vector<double> const& row) {
            double result = 0.;
            for (std::size_t j = 0; j < row.size(); ++j)
                result += row[j] * std::cos(j * angle);
            return result;
        };
        double const scale = evaluate(collocation);
        PeriodicHodgeSymbol const result {evaluate(nodal) / scale, evaluate(edge) / scale};
        if (!(scale > 0. && result.nodal > 0. && result.edge > 0.))
            throw std::invalid_argument("Invalid periodic Hodge factors");
        return result;
    }

    std::vector<PeriodicHodgeSymbol> spectrum(int cells) const
    {
        std::vector<PeriodicHodgeSymbol> result(cells);
        for (int k = 0; k <= cells / 2; ++k) {
            result[k] = symbol(std::numbers::pi * (2. * k / cells));
            if (k)
                result[cells - k] = result[k];
        }
        return result;
    }
};
} // namespace sil::exterior
