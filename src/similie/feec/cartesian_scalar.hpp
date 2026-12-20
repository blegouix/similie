// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <stdexcept>

#include <ddc/ddc.hpp>

#include <similie/basis_function/lagrange.hpp>
#include <similie/exterior/laplacian/cartesian_scalar_laplacian.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

#include "banded_mass.hpp"

namespace sil::feec {

enum class MassQuadrature { Simpson, GaussLegendre };

// The cell width cancels with the volume factor in the gradient Gram matrix.
template <class Space, class Axis>
BandedMassInverse<Space> quadratic_mass_inverse(ddc::DiscreteDomain<Axis> const& domain)
{
    int const n = domain.size();
    if (n < 2)
        throw std::invalid_argument("A scalar mass matrix requires at least one cell");
    typename BandedMassInverse<Space>::Matrix factor("quadratic mass", n, 3);
    for (int first = 0; first < n - 1; first += 2) {
        // Match the linear last element when the cell count is odd.
        int const p = std::min(2, n - 1 - first);
        for (int i = 0; i <= p; ++i)
            for (int j = 0; j <= i; ++j)
                factor(first + i, i - j) += exterior::quadrature(
                        exterior::GaussLegendreQuadrature<1, 3>(),
                        [&](std::array<double, 1> const& point, std::size_t) {
                            return basis_function::OpenBoundary::weight(i, p, p * point[0])
                                   * basis_function::OpenBoundary::weight(j, p, p * point[0]);
                        },
                        [&](auto const&, std::size_t) { return double(p); });
    }
    return BandedMassInverse<Space>(factor);
}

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

// On a Cartesian patch the spline gradient pairing separates as
// Kx tensor My + Mx tensor Ky. Integrate the one-dimensional bands once,
// including the boundary rows, instead of scattering every quadrature
// sample to overlapping coefficients at every time step.
template <class Space>
class SplineGradientGram
{
    using Bands = Kokkos::View<double** [2], Space>;
    Bands m_x, m_y;
    BandedMassInverse<Space> m_inverse_x, m_inverse_y;

    template <class Basis>
    static BandedMassInverse<Space> mass_inverse(
            ddc::DiscreteDomain<Basis> const& domain,
            Bands const& bands)
    {
        constexpr int p = Basis::degree();
        static_assert(p == 1 || p == 3);
        int const n = domain.size();
        if (n != bands.extent_int(0) || domain.front().uid() != 0)
            throw std::invalid_argument("Expected the full spline coefficient domain");
        typename BandedMassInverse<Space>::Matrix lower("spline mass", n, p + 1), columns;
        auto const mass = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bands);
        for (int i = 0; i < n; ++i)
            for (int d = 0; d <= p && d <= i; ++d)
                lower(i, d) = mass(i, p - d, 0);
        if constexpr (p == 3) {
            if (n < 6)
                throw std::invalid_argument("Cubic Greville closure needs four samples");
            columns = decltype(columns)("Greville boundary constraints", n, 2);
            auto const& basis = ddc::discrete_space<Basis>();
            for (int side = 0; side < 2; ++side) {
                // The two extra Greville values must match the one-sided
                // interpolants of the first and last four physical samples.
                auto add = [&](double t, double weight) {
                    std::array<double, 4> values;
                    int const first
                            = basis.eval_basis(
                                           Kokkos::mdspan<double, Kokkos::extents<std::size_t, 4>>(
                                                   values.data()),
                                           ddc::Coordinate<
                                                   typename Basis::continuous_dimension_type>(
                                                   side ? n - 3 - t : t))
                                      .uid();
                    for (int j = 0; j < 4; ++j)
                        columns(first + j, side) += weight * values[j];
                };
                add(1. / 3., 1.);
                for (int j = 0; j < 4; ++j)
                    add(j, -basis_function::OpenBoundary::weight(j, 3, 1. / 3.));
            }
        }
        return BandedMassInverse<Space>(lower, columns);
    }

    template <class Basis>
    static Bands assemble(double spacing)
    {
        constexpr int p = Basis::degree();
        using Rule = exterior::GaussLegendreQuadrature<1, 4>;
        static_assert(p >= 1 && p <= 3);
        auto const& basis = ddc::discrete_space<Basis>();
        // SplineReferenceGradient uses cell indices as knot coordinates.
        if (basis.rmin() != 0. || basis.rmax() != double(basis.ncells()))
            throw std::invalid_argument("Expected unit spline knots starting at zero");
        Bands bands("spline mass and stiffness", basis.full_domain().size(), 2 * p + 1);
        auto host = Kokkos::create_mirror_view(bands);
        for (std::size_t cell = 0; cell < basis.ncells(); ++cell) {
            for (std::size_t q = 0; q < Rule::size; ++q) {
                std::array<double, 2 * (p + 1)> values;
                Kokkos::mdspan<double, Kokkos::dextents<std::size_t, 2>> const
                        table(values.data(), p + 1, 2);
                ddc::Coordinate<typename Basis::continuous_dimension_type> const point(
                        cell + Rule::point(q)[0]);
                int const first = basis.eval_basis_and_n_derivs(table, point, 1).uid();
                for (int i = 0; i <= p; ++i)
                    for (int j = 0; j <= p; ++j) {
                        host(first + i, p + j - i, 0)
                                += Rule::weight(q) * values[2 * i] * values[2 * j];
                        host(first + i, p + j - i, 1) += Rule::weight(q) * values[2 * i + 1]
                                                         * values[2 * j + 1] / (spacing * spacing);
                    }
            }
        }
        Kokkos::deep_copy(bands, host);
        return bands;
    }

public:
    SplineGradientGram() = default;

    template <class BX, class BY>
    SplineGradientGram(
            ddc::DiscreteDomain<BX, BY> const& domain,
            std::array<double, 2> const& spacing)
        : m_x(assemble<BX>(spacing[0]))
        , m_y(assemble<BY>(spacing[1]))
        , m_inverse_x(mass_inverse(ddc::DiscreteDomain<BX>(domain), m_x))
        , m_inverse_y(mass_inverse(ddc::DiscreteDomain<BY>(domain), m_y))
    {
    }

    template <class Exec, class BX, class BY, class Layout>
    void solve_mass(
            Exec const& exec,
            ddc::ChunkSpan<double, ddc::DiscreteDomain<BX, BY>, Layout, Space> const& field) const
    {
        m_inverse_x.template solve<BX, BX::degree(), BX::degree() - 1>(exec, field);
        m_inverse_y.template solve<BY, BY::degree(), BY::degree() - 1>(exec, field);
    }

    template <class Exec, class BX, class BY, class Layout, class Output>
    void operator()(
            Exec const& exec,
            ddc::ChunkSpan<double const, ddc::DiscreteDomain<BX, BY>, Layout, Space> input,
            Output const& output) const
    {
        Bands const x = m_x, y = m_y;
        constexpr int px = BX::degree(), py = BY::degree();
        if (input.domain() != output.domain()
            || input.domain().template extent<BX>() != x.extent_int(0)
            || input.domain().template extent<BY>() != y.extent_int(0)
            || x.extent_int(1) != 2 * px + 1 || y.extent_int(1) != 2 * py + 1
            || input.domain().front() != ddc::DiscreteElement<BX, BY>(0, 0))
            throw std::invalid_argument("Incompatible spline gradient coefficient domain");
        ddc::parallel_for_each(
                exec,
                input.domain(),
                KOKKOS_LAMBDA(ddc::DiscreteElement<BX, BY> node) {
                    int const i = node.template uid<BX>(), j = node.template uid<BY>();
                    double sum = 0.;
                    for (int a = -px; a <= px; ++a) {
                        if (i + a < 0 || i + a >= x.extent_int(0))
                            continue;
                        for (int b = -py; b <= py; ++b) {
                            if (j + b < 0 || j + b >= y.extent_int(0))
                                continue;
                            double const entry = x(i, px + a, 1) * y(j, py + b, 0)
                                                 + x(i, px + a, 0) * y(j, py + b, 1);
                            sum += entry * input(node + ddc::DiscreteVector<BX, BY>(a, b));
                        }
                    }
                    output(node) = sum;
                });
    }
};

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

template <
        class Edge,
        class Scalar,
        bool Local,
        class Exec,
        class GridX,
        class GridY,
        class Evaluator,
        class Coefficients,
        class Fields>
auto make_weak_scalar_action(
        Exec const& exec,
        ddc::DiscreteDomain<GridX, GridY> const& mesh,
        std::array<double, 2> const& spacing,
        Evaluator const& evaluator,
        Coefficients const& evaluation_coefficients,
        Fields const& fields,
        bool quadratic,
        MassQuadrature mass)
{
    bool const consistent = quadratic && mass == MassQuadrature::GaussLegendre;
    BandedMassInverse<typename Exec::memory_space> inverse_x, inverse_y;
    if (consistent) {
        inverse_x = quadratic_mass_inverse<typename Exec::memory_space>(
                ddc::DiscreteDomain<GridX>(mesh));
        inverse_y = quadratic_mass_inverse<typename Exec::memory_space>(
                ddc::DiscreteDomain<GridY>(mesh));
    }
    return [=] {
        if constexpr (!Local) {
            ddc::parallel_fill(exec, fields.weighted_edges, 0.);
            gradient_gram<exterior::GaussLegendreQuadrature<2, 3>>(
                    exec,
                    mesh,
                    spacing,
                    evaluator,
                    evaluation_coefficients,
                    fields.weighted_edges);
        }
        transpose_incidence<
                Edge,
                Scalar,
                Local>(exec, mesh, spacing, fields, quadratic, consistent);
        if (consistent) {
            ddc::ChunkSpan<
                    double,
                    ddc::DiscreteDomain<GridX, GridY>,
                    Kokkos::layout_right,
                    typename Exec::memory_space> const output(fields.output.data_handle(), mesh);
            inverse_x.template solve<GridX, 2>(exec, output);
            inverse_y.template solve<GridY, 2>(exec, output);
        }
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
        class Edge,
        class Scalar,
        bool Local,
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
        bool,
        MassQuadrature)
{
    SplineGradientGram<typename Exec::memory_space> const
            spline_gram(evaluation_coefficients.domain(), spacing);
    ddc::Chunk
            dual(evaluation_coefficients.domain(),
                 ddc::KokkosAllocator<double, typename Exec::memory_space>());
    return [=, dual = std::move(dual)]() mutable {
        spline_gram(exec, evaluation_coefficients, dual.span_view());
        spline_gram.solve_mass(exec, dual.span_view());
        sample_scalar<Scalar>(exec, mesh, evaluator.evaluator, dual.span_cview(), fields.output);
    };
}
} // namespace sil::feec
