// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include "lagrange.hpp"

namespace sil::basis_function {
struct Constant
{
    KOKKOS_FUNCTION static BasisWeights weights(int cell, double, int, bool)
    {
        return {cell, 1, {1}};
    }
};

} // namespace sil::basis_function
