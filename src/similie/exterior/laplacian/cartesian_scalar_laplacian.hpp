// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <functional>

#include <similie/basis_function/splines.hpp>
#include <similie/exterior/codifferential/cartesian_codifferential.hpp>
#include <similie/exterior/codifferential/codifferential.hpp>
#include <similie/exterior/formulation.hpp>
#include <similie/feec/cartesian_scalar.hpp>
#include <similie/feec/quadratic_mass.hpp>
#include <similie/tensor/scalar_extrapolation_rules.hpp>

namespace sil::exterior {

// The derivative of the interpolating spline reconstructs the exact cochain
// d_h phi. Its integral on every primal edge is the endpoint difference.
template <class GridX, class GridY, class Evaluator, int Degree>
struct SplineReferenceGradient
{
    Evaluator evaluator;
    ddc::DiscreteElement<GridX, GridY> origin;

    static constexpr std::size_t dimension = 2;

private:
    using X = typename GridX::continuous_dimension_type;
    using Y = typename GridY::continuous_dimension_type;
    KOKKOS_FUNCTION std::array<ddc::Coordinate<X, Y>, 2> traces(
            basis_function::ReferenceCellPoint<GridX, GridY> const& point) const
    {
        double const x = point.cell.template uid<GridX>() - origin.template uid<GridX>();
        double const y = point.cell.template uid<GridY>() - origin.template uid<GridY>();
        ddc::Coordinate<X, Y> const coord(x + point.coordinates[0], y + point.coordinates[1]);
        // A linear spline has two derivative traces at a knot. Its
        // longitudinal derivative is constant inside the requested cell.
        auto x_trace = coord;
        auto y_trace = coord;
        if constexpr (Degree == 1) {
            ddc::get<X>(x_trace) = x + .5;
            ddc::get<Y>(y_trace) = y + .5;
        }
        return {x_trace, y_trace};
    }

public:
    template <class Coefficients>
    KOKKOS_FUNCTION std::array<double, 2> operator()(
            basis_function::ReferenceCellPoint<GridX, GridY> const& point,
            Coefficients const& coefficients) const
    {
        auto const [x_trace, y_trace] = traces(point);
        return {evaluator.deriv(ddc::DiscreteElement<ddc::Deriv<X>>(1), x_trace, coefficients),
                evaluator.deriv(ddc::DiscreteElement<ddc::Deriv<Y>>(1), y_trace, coefficients)};
    }
    template <class Output>
    KOKKOS_FUNCTION void adjoint(
            Output const& output,
            basis_function::ReferenceCellPoint<GridX, GridY> const& point,
            std::array<double, 2> const& values) const
    {
        auto const [x_trace, y_trace] = traces(point);
        evaluator.template deriv_adjoint<X>(output, x_trace, values[0]);
        evaluator.template deriv_adjoint<Y>(output, y_trace, values[1]);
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
        Codifferential const& codifferential,
        Formulation formulation = Formulation::StrongFormulation,
        bool quadratic = false,
        feec::MassQuadrature mass = feec::MassQuadrature::GaussLegendre)
{
    using Node = ddc::DiscreteElement<GridX, GridY>;
    using Point = basis_function::ReferenceCellPoint<GridX, GridY>;
    static_assert(basis_function::BasisFunctionBuilderNDConcept<Builder, Coefficients, Input>);
    static_assert(basis_function::BasisFunctionEvaluatorNDConcept<
                  Evaluator,
                  Point,
                  EvaluationCoefficients,
                  std::array<double, 2>>);
    CartesianEdgeHodge<GridX, GridY, Evaluator> const hodge {mesh, evaluator};
    bool const consistent = formulation == Formulation::FEEC && quadratic
                            && mass == feec::MassQuadrature::GaussLegendre;
    feec::QuadraticMassInverse<GridX, typename Exec::memory_space> inverse_x;
    feec::QuadraticMassInverse<GridY, typename Exec::memory_space> inverse_y;
    feec::SplineGradientGram<typename Exec::memory_space> spline_gram;
    if constexpr (!std::is_same_v<Allocation, std::nullptr_t>) {
        if (formulation == Formulation::FEEC)
            spline_gram = feec::SplineGradientGram<
                    typename Exec::memory_space>(coefficients.domain(), spacing);
    }
    if (consistent) {
        inverse_x = feec::QuadraticMassInverse<GridX, typename Exec::memory_space>(
                ddc::DiscreteDomain<GridX>(mesh));
        inverse_y = feec::QuadraticMassInverse<GridY, typename Exec::memory_space>(
                ddc::DiscreteDomain<GridY>(mesh));
    }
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
        if (formulation == Formulation::FEEC) {
            if constexpr (std::is_same_v<Allocation, std::nullptr_t>) {
                if constexpr (!Local) {
                    ddc::parallel_fill(exec, fields.weighted_edges, 0.);
                    feec::gradient_gram<GaussLegendreQuadrature<2, 3>>(
                            exec,
                            mesh,
                            spacing,
                            evaluator,
                            evaluation_coefficients,
                            fields.weighted_edges);
                }
                feec::transpose_incidence<
                        Edge,
                        Scalar,
                        Local>(exec, mesh, spacing, fields, quadratic, consistent);
                if (consistent) {
                    ddc::ChunkSpan<
                            double,
                            ddc::DiscreteDomain<GridX, GridY>,
                            Kokkos::layout_right,
                            typename Exec::memory_space> const
                            output(fields.output.data_handle(), mesh);
                    inverse_x(exec, output);
                    inverse_y(exec, output);
                }
            } else {
                // SplineReferenceGradient already differentiates scalar coefficients.
                // Pull the weak residual back through the interpolation solve.
                ddc::Chunk
                        dual(coefficients.domain(),
                             ddc::KokkosAllocator<double, typename Exec::memory_space>());
                spline_gram(exec, evaluation_coefficients, dual.span_view());
                ddc::ChunkSpan<
                        double,
                        typename Input::discrete_domain_type,
                        Kokkos::layout_right,
                        typename Exec::memory_space> const
                        output(fields.output.data_handle(), samples.domain());
                builder.adjoint(output, dual.span_cview());
                ddc::parallel_for_each(
                        exec,
                        mesh,
                        KOKKOS_LAMBDA(Node node) {
                            double mass = 1.;
                            for (int d = 0; d < 2; ++d)
                                mass *= feec::nodal_weight(
                                        ddc::detail::array(node)[d]
                                                - ddc::detail::array(mesh.front())[d],
                                        ddc::detail::array(mesh.extents())[d] - 1,
                                        false);
                            fields.output.mem(node, ddc::DiscreteElement<Scalar>(0)) /= mass;
                        });
            }
        } else if constexpr (Local)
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
