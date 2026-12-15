// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <ddc/ddc.hpp>

#include <similie/basis_function/lagrange.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

namespace sil::feec {

// Nodal quadrature for the diagonal scalar mass in reference coordinates.
// A quadratic macro-element spans two cells. An unpaired last cell is linear.
KOKKOS_FUNCTION inline double nodal_weight(int i, int last, bool quadratic)
{
    if (!quadratic)
        return i == 0 || i == last ? .5 : 1.;
    int const end = last - last % 2;
    double const linear = last != end && i >= end ? .5 : 0.;
    if (i > end || end == 0)
        return linear;
    // Each quadratic element is two cells wide. Interior vertices are shared.
    int const elements = i % 2 || i == 0 || i == end ? 1 : 2;
    return linear + 2. * elements * exterior::SimpsonQuadrature<1>::weight(i % 2);
}

// Apply the Gram operator of the reconstructed gradient, R^T W R.
// The common physical cell area cancels against the scalar mass.
template <
        exterior::QuadratureConcept Rule,
        class Exec,
        class X,
        class Y,
        class Evaluator,
        class Input,
        class Output>
void gradient_gram(
        Exec const& exec,
        ddc::DiscreteDomain<X, Y> const& mesh,
        std::array<double, 2> const& spacing,
        Evaluator const& evaluator,
        Input const& input,
        Output const& output,
        Rule const& rule = {})
{
    using Node = ddc::DiscreteElement<X, Y>;
    ddc::parallel_for_each(
            exec,
            mesh.remove_last(ddc::DiscreteVector<X, Y>(1, 1)),
            KOKKOS_LAMBDA(Node cell) {
                for (std::size_t q = 0; q < Rule::size; ++q) {
                    basis_function::ReferenceCellPoint<X, Y> const point {cell, rule.point(q)};
                    auto value = evaluator(point, input);
                    for (int d = 0; d < 2; ++d)
                        value[d] *= rule.weight(q) / (spacing[d] * spacing[d]);
                    evaluator.adjoint(output, point, value);
                }
            });
}

// For edge coefficients the transpose of the gradient is the transposed
// incidence matrix. Constant edge forms have diagonal, clipped dual volumes.
template <class Edge, class Scalar, bool Local, class Exec, class X, class Y, class Fields>
void transpose_incidence(
        Exec const& exec,
        ddc::DiscreteDomain<X, Y> const& mesh,
        std::array<double, 2> const& spacing,
        Fields const& fields,
        bool quadratic,
        bool consistent)
{
    using Node = ddc::DiscreteElement<X, Y>;
    ddc::parallel_for_each(
            exec,
            mesh,
            KOKKOS_LAMBDA(Node node) {
                double result = 0., mass = 1.;
                for (int d = 0; d < 2; ++d) {
                    int const i = ddc::detail::array(node)[d] - ddc::detail::array(mesh.front())[d];
                    int const last = ddc::detail::array(mesh.extents())[d] - 1;
                    double const weight = consistent ? 1. : nodal_weight(i, last, quadratic);
                    auto const& dual = Local ? fields.edges : fields.weighted_edges;
                    ddc::DiscreteElement<Edge> const e(d);
                    double diff = i == last ? 0. : -dual.mem(node, e);
                    if (i > 0) {
                        Node previous = node;
                        --ddc::detail::array(previous)[d];
                        diff += dual.mem(previous, e);
                    }
                    if (Local)
                        result += diff / (spacing[d] * spacing[d] * weight);
                    else {
                        result += diff;
                        mass *= weight;
                    }
                }
                fields.output.mem(node, ddc::DiscreteElement<Scalar>(0)) = result / mass;
            });
}
} // namespace sil::feec
