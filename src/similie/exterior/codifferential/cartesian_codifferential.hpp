// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/cochain.hpp>
#include <similie/exterior/discrete_hodge_star/cartesian_edge_hodge.hpp>

namespace sil::exterior {

/** Apply a staged Cartesian codifferential to a reconstructed one-form.
 * \important This operator and documentation is fully AI-generated.
 * The scratch cochain carries the dual-edge averages in primal units.
 * The remaining geometry factors, dual coboundary and inverse Hodge
 * are applied together by the ordinary staged operator.
 */
template <
        class Edge,
        class Exec,
        class GridX,
        class GridY,
        class Evaluator,
        class Coefficients,
        CochainType Output,
        CochainType Scratch,
        class Codifferential>
void cartesian_codifferential(
        Exec const& exec,
        Output const& output,
        Scratch const& scratch,
        CartesianEdgeHodge<GridX, GridY, Evaluator> const& hodge,
        Coefficients const& coefficients,
        Codifferential const& staged)
{
    ddc::parallel_for_each(
            exec,
            hodge.mesh,
            KOKKOS_LAMBDA(ddc::DiscreteElement<GridX, GridY> node) {
                for (int axis = 0; axis < 2; ++axis)
                    scratch.mem(node, ddc::DiscreteElement<Edge>(axis))
                            = hodge(node, axis, coefficients);
            });
    staged(output, scratch);
}

} // namespace sil::exterior
