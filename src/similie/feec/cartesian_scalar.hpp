// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <stdexcept>

#include <ddc/ddc.hpp>

#include <similie/basis_function/constant.hpp>
#include <similie/basis_function/form_basis.hpp>
#include <similie/basis_function/greville.hpp>
#include <similie/basis_function/lagrange.hpp>
#include <similie/exterior/laplacian/cartesian_scalar_laplacian.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

#include "banded_mass.hpp"

namespace sil::feec {

enum class MassQuadrature { Simpson, GaussLegendre };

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

inline Kokkos::View<double*, Kokkos::HostSpace> lumped_mass(int cells, bool quadratic)
{
    if (cells < 1)
        throw std::invalid_argument("A lumped mass requires at least one cell");
    Kokkos::View<double*, Kokkos::HostSpace> weights("nodal weights", cells + 1);
    for (int i = 0; i <= cells; ++i)
        weights(i) = nodal_weight(i, cells, quadratic);
    return weights;
}

// The nodal derivative is the oriented difference of consecutive edge
// functions. This also covers a linear final element on an odd grid.
template <class Space, int Degree, class Boundary>
auto reference_gram(
        basis_function::Lagrange<Degree, Boundary>,
        int cells,
        double spacing,
        MassQuadrature mass)
{
    Kokkos::View<double*, Kokkos::HostSpace> diagonal;
    if (Degree == 1 || mass == MassQuadrature::Simpson)
        diagonal = lumped_mass(cells, Degree == 2);
    return BandedGram<Space, Degree>(
            cells + 1,
            cells,
            spacing,
            exterior::GaussLegendreQuadrature<1, 3> {},
            [cells](int cell, double t) {
                using Basis = basis_function::Lagrange<Degree, Boundary>;
                auto const nodes = Basis::weights(cell, t, cells, false);
                auto const edges = Basis::weights(cell, t, cells, true);
                basis_function::FormBasisLine line {};
                line.first = nodes.first;
                line.degree = nodes.count - 1;
                line.width = 1.;
                line.nodal = nodes.weights;
                line.edge = edges.weights;
                for (int i = 0; i < edges.count; ++i) {
                    line.derivative[i] -= line.edge[i];
                    line.derivative[i + 1] += line.edge[i];
                }
                return line;
            },
            {},
            diagonal);
}

template <class Space, class Basis>
auto spline_gram(ddc::DiscreteDomain<Basis> const& domain, double spacing)
{
    constexpr int p = Basis::degree();
    static_assert(p == 1 || p == 3);
    auto const& basis = ddc::discrete_space<Basis>();
    if (domain != basis.full_domain() || basis.rmin() != 0.
        || basis.rmax() != double(basis.ncells()))
        throw std::invalid_argument(
                "Expected the full spline domain with unit knots starting at zero");
    typename BandedMassInverse<Space>::Matrix columns;
    if constexpr (p == 3) {
        columns = decltype(columns)("Greville boundary constraints", domain.size(), 2);
        basis_function::greville_constraints(domain, columns);
    }
    return BandedGram<Space, p, p - 1>(
            domain.size(),
            basis.ncells(),
            spacing,
            exterior::GaussLegendreQuadrature<1, 4> {},
            [&](int cell, double t) {
                std::array<double, 2 * (p + 1)> values;
                Kokkos::mdspan<double, Kokkos::dextents<std::size_t, 2>> const
                        table(values.data(), p + 1, 2);
                ddc::Coordinate<typename Basis::continuous_dimension_type> const point(cell + t);
                basis_function::FormBasisLine line {};
                line.first = basis.eval_basis_and_n_derivs(table, point, 1).uid();
                line.degree = p;
                line.width = 1.;
                for (int i = 0; i <= p; ++i) {
                    line.nodal[i] = values[2 * i];
                    line.derivative[i] = values[2 * i + 1];
                }
                return line;
            },
            columns);
}

template <class Space, class X, class Y>
auto spline_gradient_gram(
        ddc::DiscreteDomain<X, Y> const& domain,
        std::array<double, 2> const& spacing)
{
    return TensorProductGradientGram {
            spline_gram<Space>(ddc::DiscreteDomain<X>(domain), spacing[0]),
            spline_gram<Space>(ddc::DiscreteDomain<Y>(domain), spacing[1])};
}

// The cell-local nodal mass is diagonal on clipped dual intervals.
// For this discontinuous basis the gradient is reconstructed from the
// coboundary on the primal edge, not differentiated inside a dual cell.
template <class Space>
auto reference_gram(basis_function::Constant, int cells, double spacing, MassQuadrature)
{
    return BandedGram<Space, 1>(
            cells + 1,
            cells,
            spacing,
            exterior::GaussLegendreQuadrature<1, 2> {},
            [](int cell, double t) {
                auto line = basis_function::FormBasisLine::constant(cell, 1., t > .5);
                line.derivative = {-1., 1.};
                return line;
            },
            {},
            lumped_mass(cells, false));
}

template <
        class Scalar,
        class Edge,
        class Exec,
        class X,
        class Y,
        class Basis,
        class Coefficients,
        class Fields>
auto make_weak_scalar_action(
        Exec const& exec,
        ddc::DiscreteDomain<X, Y> const& mesh,
        std::array<double, 2> const& spacing,
        basis_function::ReferenceCellEvaluator<Basis, Coefficients, Edge, X, Y> const&,
        Coefficients const&,
        Fields const& fields,
        MassQuadrature mass)
{
    using Space = typename Exec::memory_space;
    using Mesh = ddc::DiscreteDomain<X, Y>;
    TensorProductGradientGram const gram {
            reference_gram<
                    Space>(Basis {}, ddc::DiscreteDomain<X>(mesh).size() - 1, spacing[0], mass),
            reference_gram<
                    Space>(Basis {}, ddc::DiscreteDomain<Y>(mesh).size() - 1, spacing[1], mass)};
    ddc::ChunkSpan<double const, Mesh, Kokkos::layout_right, Space> const
            input(fields.potential.data_handle(), mesh);
    ddc::ChunkSpan<double, Mesh, Kokkos::layout_right, Space> const
            output(fields.output.data_handle(), mesh);
    return [=] {
        gram(exec, input, output);
        gram.solve_mass(exec, output);
    };
}

template <
        class Scalar,
        class Exec,
        class GridX,
        class GridY,
        class Evaluator,
        class Coefficients,
        class Output>
void sample_scalar(
        Exec const& exec,
        ddc::DiscreteDomain<GridX, GridY> const& mesh,
        Evaluator const& evaluator,
        Coefficients const& solution,
        Output const& output)
{
    using Node = ddc::DiscreteElement<GridX, GridY>;
    ddc::parallel_for_each(
            exec,
            mesh,
            KOKKOS_LAMBDA(Node node) {
                ddc::Coordinate<
                        typename GridX::continuous_dimension_type,
                        typename GridY::continuous_dimension_type> const
                        point(node.template uid<GridX>() - mesh.front().template uid<GridX>(),
                              node.template uid<GridY>() - mesh.front().template uid<GridY>());
                output.mem(node, ddc::DiscreteElement<Scalar>(0)) = evaluator(point, solution);
            });
}

// A spline gradient lives in control coordinates. Keep the dual workspace
// across applications and sample only after solving the constrained mass.
template <
        class Scalar,
        class Exec,
        class GridX,
        class GridY,
        class Evaluator,
        class Coefficients,
        class Fields,
        int Degree>
auto make_weak_scalar_action(
        Exec const& exec,
        ddc::DiscreteDomain<GridX, GridY> const& mesh,
        std::array<double, 2> const& spacing,
        exterior::SplineReferenceGradient<GridX, GridY, Evaluator, Degree> const& evaluator,
        Coefficients const& evaluation_coefficients,
        Fields const& fields,
        MassQuadrature)
{
    auto const gram = spline_gradient_gram<
            typename Exec::memory_space>(evaluation_coefficients.domain(), spacing);
    ddc::Chunk
            dual(evaluation_coefficients.domain(),
                 ddc::KokkosAllocator<double, typename Exec::memory_space>());
    return [=, dual = std::move(dual)]() mutable {
        gram(exec, evaluation_coefficients, dual.span_view());
        gram.solve_mass(exec, dual.span_view());
        sample_scalar<Scalar>(exec, mesh, evaluator.evaluator, dual.span_cview(), fields.output);
    };
}
} // namespace sil::feec
