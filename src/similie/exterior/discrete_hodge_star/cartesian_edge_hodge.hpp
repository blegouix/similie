// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/constant.hpp>
#include <similie/exterior/cochain.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

namespace sil::exterior {

/** Basis-dependent part of the one-form Hodge star on a uniform Cartesian patch.
 * \important This operator and documentation is fully AI-generated.
 * Integrate the normal component over both halves of a dual edge. Return its
 * mean times the primal edge length. The existing diagonal Hodge then supplies
 * orientation and the dual/primal length ratio, including clipped boundary
 * edges. This factorization keeps the nonlocal solve outside the cached stencil.
 */
template <class GridX, class GridY, class Evaluator>
struct CartesianEdgeHodge
{
    using Node = ddc::DiscreteElement<GridX, GridY>;
    using Point = basis_function::ReferenceCellPoint<GridX, GridY>;
    ddc::DiscreteDomain<GridX, GridY> mesh;
    Evaluator evaluate;

    template <class Edge, class Exec, CochainType Output, class Coefficients>
    void apply(Exec const& exec, Output const& output, Coefficients const& coefficients) const
    {
        CartesianEdgeHodge const hodge = *this;
        ddc::parallel_for_each(
                exec,
                hodge.mesh,
                KOKKOS_LAMBDA(Node node) {
                    for (int axis = 0; axis < 2; ++axis)
                        output.mem(node, ddc::DiscreteElement<Edge>(axis))
                                = hodge(node, axis, coefficients);
                });
    }

    template <class Coefficients>
    KOKKOS_FUNCTION double operator()(Node node, int axis, Coefficients const& coefficients) const
    {
        if (ddc::detail::array(node)[axis] == ddc::detail::array(mesh.back())[axis])
            return 0.;
        int const transverse = 1 - axis;
        double integral = 0.;
        int halves = 0;
        for (int side = 0; side < 2; ++side) {
            Node cell = node;
            if (side == 0) {
                if (ddc::detail::array(node)[transverse]
                    == ddc::detail::array(mesh.front())[transverse])
                    continue;
                --ddc::detail::array(cell)[transverse];
            } else if (
                    ddc::detail::array(node)[transverse]
                    == ddc::detail::array(mesh.back())[transverse])
                continue;
            ++halves;
            using Rule = GaussLegendreQuadrature<1, 2>;
            for (std::size_t q = 0; q < Rule::size; ++q) {
                Point point {cell, {.5, .5}};
                point.coordinates[transverse] = .5 * (1 - side + Rule::point(q)[0]);
                integral += Rule::weight(q) * evaluate(point, coefficients)[axis];
            }
        }
        return integral / halves;
    }
};

} // namespace sil::exterior
