// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <ddc/ddc.hpp>

#include "patch.hpp"
#include "spline_line.hpp"
#include "splines.hpp"

namespace sil::basis_function {
namespace {
struct Logical
{
};
template <int Axis>
struct Basis : ddc::UniformBSplines<Logical, 3, false>
{
};
constexpr auto closure = ddc::SplineBuilderClosure::GREVILLE;
template <int Axis>
using Points = ddc::GrevilleInterpolationPoints<Basis<Axis>, closure, closure>;
template <int Axis>
struct Grid : Points<Axis>::interpolation_discrete_dimension_type
{
};
using Exec = Kokkos::DefaultHostExecutionSpace;
using Rule = ddc::NullExtrapolationRule;
template <int Axis>
using Evaluator
        = splines::SplineEvaluator<Exec, Kokkos::HostSpace, Basis<Axis>, Grid<Axis>, Rule, Rule>;

template <int Axis>
void initialize(int intervals)
{
    if (!ddc::is_discrete_space_initialized<Basis<Axis>>()) {
        ddc::init_discrete_space<Basis<Axis>>(
                ddc::Coordinate<Logical>(0.),
                ddc::Coordinate<Logical>(intervals),
                intervals);
        ddc::init_discrete_space<Grid<Axis>>(Points<Axis>::template get_sampling<Grid<Axis>>());
    }
}

template <int Axis>
LineBuilder make_line(int cells)
{
    initialize<Axis>(cells - 2);
    auto const domain = Points<Axis>::template get_domain<Grid<Axis>>();
    if (domain.size() != cells + 1)
        return {};
    using Builder = splines::SplineBuilder<
            Exec,
            Kokkos::HostSpace,
            Basis<Axis>,
            Grid<Axis>,
            closure,
            closure,
            ddc::SplineSolver::LAPACK>;
    auto builder = std::make_shared<Builder>(domain);
    return [domain, builder, cells](std::span<double> line) {
        if (line.size() != domain.size())
            throw std::invalid_argument("Wrong Greville sample count");
        ddc::ChunkSpan<
                double const,
                ddc::DiscreteDomain<Grid<Axis>>,
                Kokkos::layout_right,
                Kokkos::HostSpace>
                samples(line.data(), domain);
        ddc::Chunk coefficients(
                ddc::discrete_space<Basis<Axis>>().full_domain(),
                ddc::HostAllocator<double>());
        static_assert(BasisFunctionBuilderConcept<
                      Builder,
                      decltype(coefficients.span_view()),
                      decltype(samples)>);
        (*builder)(coefficients.span_view(), samples);
        Evaluator<Axis> const evaluate(Rule {}, Rule {});
        auto const c = coefficients.span_cview();
        static_assert(BasisFunctionEvaluatorConcept<
                      Evaluator<Axis>,
                      ddc::Coordinate<Logical>,
                      decltype(c),
                      double>);
        for (int i = 2; i < cells - 1; ++i)
            line[i] = c(ddc::DiscreteElement<Basis<Axis>>(i));
        for (int side : {0, 1}) {
            int const i = side * cells;
            int const sign = 1 - 2 * side;
            ddc::Coordinate<Logical> const x(side * (cells - 2));
            line[i] = evaluate(x, c);
            line[i + sign]
                    = line[i]
                      + sign * evaluate.deriv(ddc::DiscreteElement<ddc::Deriv<Logical>>(1), x, c)
                                / 3.;
        }
    };
}
} // namespace

SplineWeights cardinal_weights(double t)
{
    // Translation invariance lets all mesh sizes use the same reference
    // interval. Evaluate the four unit control vectors once per sample.
    initialize<0>(1);
    auto const& basis = ddc::discrete_space<Basis<0>>();
    SplineWeights result;
    using View = Kokkos::mdspan<double, Kokkos::dextents<std::size_t, 1>>;
    basis.eval_basis(View(result.value.data(), 4), ddc::Coordinate<Logical>(t));
    basis.eval_deriv(View(result.derivative.data(), 4), ddc::Coordinate<Logical>(t));
    return result;
}

LineBuilder greville_line_builder(int cells)
{
    if (cells < 3)
        return [](std::span<double>) {};
    // DDC stores its discrete spaces by type for the lifetime of the
    // scope guard. Reuse an initialized axis of matching extent.
    if (auto build = make_line<1>(cells))
        return build;
    if (auto build = make_line<2>(cells))
        return build;
    if (auto build = make_line<3>(cells))
        return build;
    // A mapped mesh can have arbitrarily many different segment lengths.
    // Once the typed DDC axes are occupied, factor the same Greville
    // collocation matrix directly in the open basis with DDC's band solver.
    std::shared_ptr<ddc::detail::SplinesLinearProblem<Exec>> matrix
            = ddc::detail::SplinesLinearProblemMaker::make_new_band<Exec>(cells + 1, 3, 3, false);
    for (int i = 0; i <= cells; ++i) {
        int const cell = std::min(i, cells - 1);
        auto const s = Span::support(cell, cells, 3);
        auto const w = s.weights(s.parameter(cell, i - cell));
        for (int k = 0; k < 4; ++k)
            matrix->set_element(i, s.first + k, w.value[k]);
    }
    matrix->setup_solver();
    return [matrix, cells](std::span<double> line) {
        if (line.size() != cells + 1)
            throw std::invalid_argument("Wrong Greville sample count");
        Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>
                rhs("greville", cells + 1, 1);
        std::copy(line.begin(), line.end(), rhs.data());
        matrix->solve(rhs, false);
        std::copy_n(rhs.data(), cells + 1, line.begin());
    };
}
} // namespace sil::basis_function
