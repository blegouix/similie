// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <Kokkos_Core.hpp>

namespace sil::basis_function {
struct OpenBoundary
{
    KOKKOS_FUNCTION static int first(int cell, int degree)
    {
        return cell - cell % degree;
    }

    KOKKOS_FUNCTION static double weight(int i, int degree, double x)
    {
        double w = 1.;
        for (int j = 0; j <= degree; ++j)
            if (j != i)
                w *= (x - j) / (i - j);
        return w;
    }
};

} // namespace sil::basis_function
