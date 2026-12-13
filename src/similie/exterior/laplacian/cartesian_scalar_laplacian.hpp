// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <functional>

#include <similie/basis_function/splines.hpp>
#include <similie/exterior/codifferential/cartesian_codifferential.hpp>
#include <similie/exterior/codifferential/codifferential.hpp>
#include <similie/tensor/scalar_extrapolation_rules.hpp>

namespace sil::exterior {

// The derivative of the interpolating spline reconstructs the exact cochain
// d_h phi. Its integral on every primal edge is the endpoint difference.
template <class GridX, class GridY, class Evaluator, int Degree>
struct SplineReferenceGradient
{
    Evaluator evaluator;
    std::array<double, 2> spacing;

    template <class Coefficients>
    KOKKOS_FUNCTION std::array<double, 2> operator()(
            basis_function::ReferenceCellPoint<GridX, GridY> const& point,
            Coefficients const& coefficients) const
    {
        using X = typename GridX::continuous_dimension_type;
        using Y = typename GridY::continuous_dimension_type;
        ddc::Coordinate<X, Y> coord = ddc::coordinate(point.cell);
        ddc::get<X>(coord) += point.coordinates[0] * spacing[0];
        ddc::get<Y>(coord) += point.coordinates[1] * spacing[1];
        // A linear spline has two derivative traces at a knot. Its
        // longitudinal derivative is constant inside the requested cell.
        auto x_trace = coord;
        auto y_trace = coord;
        if constexpr (Degree == 1) {
            ddc::get<X>(x_trace) = ddc::get<X>(ddc::coordinate(point.cell)) + .5 * spacing[0];
            ddc::get<Y>(y_trace) = ddc::get<Y>(ddc::coordinate(point.cell)) + .5 * spacing[1];
        }
        return {spacing[0]
                        * evaluator
                                  .deriv(ddc::DiscreteElement<ddc::Deriv<X>>(1),
                                         x_trace,
                                         coefficients),
                spacing[1]
                        * evaluator
                                  .deriv(ddc::DiscreteElement<ddc::Deriv<Y>>(1),
                                         y_trace,
                                         coefficients)};
    }
};

template <class Field, class Vector>
struct CartesianScalarFields
{
    Field potential;
    Field output;
    Vector edges;
    Vector weighted_edges;
    Vector gradient;
};

/** Bind a scalar Laplacian to a uniform Cartesian patch with zero exterior flux.
 * \important This operator and documentation is fully AI-generated.
 * The input and output views are reused across applications. The forward
 * Hodge integrates reconstructed gradients. The inverse top-form Hodge
 * retains the usual dual-volume normalization. Export uses the same solve.
 */
template <
        class Edge,
        class Scalar,
        bool Local,
        class Exec,
        class GridX,
        class GridY,
        class Builder,
        class Evaluator,
        class Allocation,
        class Coefficients,
        class EvaluationCoefficients,
        class Input,
        class Field,
        class Vector,
        class Codifferential>
std::move_only_function<void(bool)> make_cartesian_scalar_laplacian(
        Exec const& exec,
        ddc::DiscreteDomain<GridX, GridY> const& mesh,
        std::array<double, 2> const& spacing,
        Builder builder,
        Evaluator evaluator,
        Allocation allocation,
        Coefficients const& coefficients,
        EvaluationCoefficients const& evaluation_coefficients,
        Input const& samples,
        CartesianScalarFields<Field, Vector> const& fields,
        Codifferential const& codifferential)
{
    using Node = ddc::DiscreteElement<GridX, GridY>;
    using Point = basis_function::ReferenceCellPoint<GridX, GridY>;
    static_assert(basis_function::BasisFunctionBuilderConcept<Builder, Coefficients, Input>);
    static_assert(basis_function::BasisFunctionEvaluatorConcept<
                  Evaluator,
                  Point,
                  EvaluationCoefficients,
                  std::array<double, 2>>);
    CartesianEdgeHodge<GridX, GridY, Evaluator> const hodge {mesh, evaluator};
    return [=, builder = std::move(builder), storage = std::move(allocation)](
                   bool export_gradient) {
        static_cast<void>(storage);
        deriv<Edge, Scalar>(
                exec,
                Cochain(fields.edges),
                Cochain(fields.potential),
                tensor::ClampExtrapolationRule {});
        if (!Local || export_gradient)
            builder(coefficients, samples);
        if constexpr (Local)
            codifferential(Cochain(fields.output), Cochain(fields.edges));
        else
            cartesian_codifferential<Edge>(
                    exec,
                    Cochain(fields.output),
                    Cochain(fields.weighted_edges),
                    hodge,
                    evaluation_coefficients,
                    codifferential);
        if (export_gradient) {
            ddc::parallel_for_each(
                    exec,
                    mesh,
                    KOKKOS_LAMBDA(Node node) {
                        Point point {node, {}};
                        if (!Local) {
                            for (int axis = 0; axis < 2; ++axis)
                                if (ddc::detail::array(node)[axis]
                                    == ddc::detail::array(mesh.back())[axis]) {
                                    --ddc::detail::array(point.cell)[axis];
                                    point.coordinates[axis] = 1.;
                                }
                        }
                        std::array<double, 2> const reference
                                = evaluator(point, evaluation_coefficients);
                        for (int axis = 0; axis < 2; ++axis)
                            fields.gradient.mem(node, ddc::DiscreteElement<Edge>(axis))
                                    = reference[axis] / spacing[axis];
                    });
        }
    };
}

} // namespace sil::exterior
