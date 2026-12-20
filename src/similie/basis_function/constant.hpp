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

template <class Coefficients, class Index, class... Grid>
using ConstantEvaluator = ReferenceCellEvaluator<Constant, Coefficients, Index, Grid...>;

template <class Exec, class... Grid>
using ConstantBuilder = ReferenceCellBuilder<Exec, Grid...>;

template <class Coefficients, class Index, class... Grid>
using ConstantEvaluatorND = ReferenceCellEvaluator<Constant, Coefficients, Index, Grid...>;
template <class Exec, class... Grid>
using ConstantBuilderND = ReferenceCellBuilder<Exec, Grid...>;

} // namespace sil::basis_function
