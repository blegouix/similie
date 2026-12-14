// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#include <ddc/kernels/splines.hpp>
#include <ddc/kernels/splines/splines_linear_problem_maker.hpp>

#include "concepts.hpp"

namespace sil::basis_function::splines {

// Keep DDC's scalar spline kernel types available through the basis module.
using ddc::ConstantExtrapolationRule;
using ddc::GrevilleInterpolationPoints;
using ddc::integrals;
using ddc::KnotsAsInterpolationPoints;
using ddc::NonUniformBSplines;
using ddc::NullExtrapolationRule;
using ddc::PeriodicExtrapolationRule;
using ddc::SplineBuilder2D;
using ddc::SplineBuilder3D;
using ddc::SplineBuilderClosure;
using ddc::SplineEvaluator2D;
using ddc::SplineEvaluator3D;
using ddc::SplineSolver;
using ddc::UniformBSplines;

/** One-dimensional DDC builder with the Euclidean transpose of interpolation.
 * \important This operator and documentation is fully AI-generated.
 * For Greville samples f, the forward solve is M c = f. The adjoint solves
 * M^T g = h, where h pairs with c and g pairs with f. Quadrature weights,
 * if needed, belong in the input to the adjoint.
 */
template <
        class Exec,
        class Space,
        class Basis,
        class Grid,
        SplineBuilderClosure Lower,
        SplineBuilderClosure Upper,
        SplineSolver Solver>
class SplineBuilder : public ddc::SplineBuilder<Exec, Space, Basis, Grid, Lower, Upper, Solver>
{
    using Base = ddc::SplineBuilder<Exec, Space, Basis, Grid, Lower, Upper, Solver>;
    // DDC keeps its forward factorization private. Cache a second band
    // factorization only when the transpose is requested.
    struct Cache
    {
        std::once_flag initialized;
        int offset = 0;
        std::unique_ptr<ddc::detail::SplinesLinearProblem<Exec>> matrix;
    };
    std::unique_ptr<Cache> m_cache = std::make_unique<Cache>();

    void initialize_adjoint() const
    {
        auto const grid = this->interpolation_domain();
        using Maker = ddc::detail::SplinesLinearProblemMaker;
        auto matrix = Basis::is_periodic()
                              ? Maker::make_new_periodic_band_matrix<
                                        Exec>(grid.size(), Basis::degree(), Basis::degree(), false)
                              : Maker::make_new_band<
                                        Exec>(grid.size(), Basis::degree(), Basis::degree(), false);
        for (std::size_t i = 0; i < grid.size(); ++i) {
            std::array<ddc::Real, Basis::degree() + 1> weights;
            auto const first = ddc::discrete_space<Basis>().eval_basis(
                    Kokkos::mdspan<ddc::Real, Kokkos::extents<std::size_t, Basis::degree() + 1>>(
                            weights.data()),
                    ddc::coordinate(grid[i]));
            // Rotate the periodic unknowns so the peak basis function
            // of the first sample lies on the diagonal of the cyclic band.
            if constexpr (Basis::is_periodic()) {
                if (i == 0)
                    m_cache->offset = (first.uid()
                                       + (std::max_element(weights.begin(), weights.end())
                                          - weights.begin()))
                                      % grid.size();
            }
            for (std::size_t j = 0; j < weights.size(); ++j)
                matrix->set_element(
                        i,
                        (first.uid() + j + grid.size() - m_cache->offset) % grid.size(),
                        weights[j]);
        }
        matrix->setup_solver();
        m_cache->matrix = std::move(matrix);
    }

public:
    using Base::Base;
    static constexpr std::size_t dimension = 1;

    // Overwrite the sample duals. Independent lines are packed as columns.
    template <class Domain, class Layout, class CoeffLayout>
    void adjoint(
            ddc::ChunkSpan<ddc::Real, Domain, Layout, Space> samples,
            ddc::ChunkSpan<
                    ddc::Real const,
                    typename Base::template batched_spline_domain_type<Domain>,
                    CoeffLayout,
                    Space> coefficients) const
        requires(
                Basis::is_periodic()
                || (Lower == SplineBuilderClosure::GREVILLE
                    && Upper == SplineBuilderClosure::GREVILLE))
    {
        if (ddc::DiscreteDomain<Grid>(samples.domain()) != this->interpolation_domain()
            || coefficients.domain() != this->batched_spline_domain(samples.domain()))
            throw std::invalid_argument("SplineBuilder::adjoint domain mismatch");
        if (samples.domain().empty())
            return;
        std::call_once(m_cache->initialized, [this] { initialize_adjoint(); });
        auto const batch = this->batch_domain(samples.domain());
        auto const grid = this->interpolation_domain();
        auto const packed_domain = []<class... Dims>(
                                           ddc::DiscreteDomain<Dims...> const& lines,
                                           ddc::DiscreteDomain<Basis> const& basis) {
            return ddc::DiscreteDomain<Basis, Dims...>(basis, lines);
        }(batch, this->spline_domain().take_first(ddc::DiscreteVector<Basis>(grid.size())));
        ddc::Chunk
                storage(packed_domain,
                        ddc::KokkosAllocator<ddc::Real, typename Exec::memory_space>());
        auto const rhs = storage.span_view();
        int const offset = m_cache->offset;
        ddc::parallel_for_each(
                Exec(),
                packed_domain,
                KOKKOS_LAMBDA(typename decltype(packed_domain)::discrete_element_type i) {
                    if (Basis::is_periodic()) {
                        // DDC duplicates the first degree coefficients at the
                        // far end. Their cotangents add before the transpose solve.
                        int const row = ddc::DiscreteElement<Basis>(i).uid();
                        int const j = (row + offset) % grid.size();
                        auto const sample = i + ddc::DiscreteVector<Basis>(j - row);
                        rhs(i) = coefficients(sample);
                        if (j < int(Basis::degree()))
                            rhs(i) += coefficients(
                                    sample + ddc::DiscreteVector<Basis>(grid.size()));
                    } else
                        rhs(i) = coefficients(i);
                });
        typename ddc::detail::SplinesLinearProblem<Exec>::MultiRHS const
                columns(rhs.data_handle(), grid.size(), batch.size());
        m_cache->matrix->solve(columns, true);
        ddc::parallel_for_each(
                Exec(),
                samples.domain(),
                KOKKOS_LAMBDA(typename Domain::discrete_element_type i) {
                    auto const line = typename Base::template batch_domain_type<
                            Domain>::discrete_element_type(i);
                    samples(i)
                            = rhs(ddc::DiscreteElement<Basis>(
                                          ddc::DiscreteElement<Grid>(i).uid() - grid.front().uid()),
                                  line);
                });
    }
};

/** Build tensor-product Greville splines one axis at a time. Other dimensions
 * are independent batches. The transpose traverses the same domains in
 * reverse, applying the one-dimensional transpose solves.
 * \important This operator and documentation is fully AI-generated.
 */
template <
        class Exec,
        class Space,
        class Bases,
        class Grids,
        SplineBuilderClosure Lower = SplineBuilderClosure::GREVILLE,
        SplineBuilderClosure Upper = SplineBuilderClosure::GREVILLE,
        SplineSolver Solver = SplineSolver::LAPACK>
class SplineBuilderND;

template <
        class Exec,
        class Space,
        class... Basis,
        class... Grid,
        SplineBuilderClosure Lower,
        SplineBuilderClosure Upper,
        SplineSolver Solver>
class SplineBuilderND<
        Exec,
        Space,
        ddc::TypeSeq<Basis...>,
        ddc::TypeSeq<Grid...>,
        Lower,
        Upper,
        Solver>
{
    static_assert(sizeof...(Basis) == sizeof...(Grid) && sizeof...(Basis) > 0);
    static_assert(
            (Lower == SplineBuilderClosure::GREVILLE && Upper == SplineBuilderClosure::GREVILLE)
            || (Lower == SplineBuilderClosure::PERIODIC && Upper == SplineBuilderClosure::PERIODIC
                && (Basis::is_periodic() && ...)));
    std::tuple<SplineBuilder<
            Exec,
            Space,
            Basis,
            Grid,
            Basis::is_periodic() ? SplineBuilderClosure::PERIODIC : Lower,
            Basis::is_periodic() ? SplineBuilderClosure::PERIODIC : Upper,
            Solver>...>
            m_lines;

    template <std::size_t I, class Domain>
    auto domain_after(Domain const& domain) const
    {
        auto const next = std::get<I>(m_lines).batched_spline_domain(domain);
        if constexpr (I + 1 == dimension)
            return next;
        else
            return domain_after<I + 1>(next);
    }

    template <std::size_t I, bool Transpose, class Coefficients, class Samples>
    void apply(Coefficients const& coefficients, Samples const& samples) const
    {
        auto const& line = std::get<I>(m_lines);
        if constexpr (I + 1 == dimension) {
            if constexpr (Transpose)
                line.adjoint(samples, coefficients);
            else
                line(coefficients, samples);
        } else {
            ddc::Chunk intermediate(
                    line.batched_spline_domain(samples.domain()),
                    ddc::KokkosAllocator<ddc::Real, Space>());
            if constexpr (Transpose) {
                apply<I + 1, true>(coefficients, intermediate.span_view());
                line.adjoint(samples, intermediate.span_cview());
            } else {
                line(intermediate.span_view(), samples);
                apply<I + 1, false>(coefficients, intermediate.span_cview());
            }
        }
    }

public:
    static constexpr std::size_t dimension = sizeof...(Basis);
    template <class Domain>
    explicit SplineBuilderND(Domain const& domain) : m_lines(ddc::DiscreteDomain<Grid>(domain)...)
    {
    }
    template <class Domain>
    auto batched_spline_domain(Domain const& domain) const
    {
        return domain_after<0>(domain);
    }
    template <class Domain>
    using batched_spline_domain_type
            = ddc::detail::convert_type_seq_to_discrete_domain_t<ddc::type_seq_replace_t<
                    ddc::to_type_seq_t<Domain>,
                    ddc::TypeSeq<Grid...>,
                    ddc::TypeSeq<Basis...>>>;

    template <class Domain>
    void operator()(
            ddc::ChunkSpan<
                    ddc::Real,
                    batched_spline_domain_type<Domain>,
                    Kokkos::layout_right,
                    Space> coefficients,
            ddc::ChunkSpan<ddc::Real const, Domain, Kokkos::layout_right, Space> samples) const
    {
        apply<0, false>(coefficients, samples);
    }
    template <class Domain, class Layout, class CoeffLayout>
    void adjoint(
            ddc::ChunkSpan<ddc::Real, Domain, Layout, Space> samples,
            ddc::ChunkSpan<ddc::Real const, batched_spline_domain_type<Domain>, CoeffLayout, Space>
                    coefficients) const
    {
        apply<0, true>(coefficients, samples);
    }
};

namespace detail {
template <class Evaluator, class Coefficients, class Values, class Points>
void scatter(Evaluator const& evaluator, Coefficients coefficients, Values values, Points points)
{
    using Exec = typename Evaluator::exec_space;
    ddc::parallel_fill(Exec(), coefficients, ddc::Real(0));
    ddc::parallel_for_each(
            Exec(),
            values.domain(),
            KOKKOS_LAMBDA(typename Values::discrete_element_type i) {
                typename Evaluator::template batch_domain_type<
                        typename Values::discrete_domain_type>::discrete_element_type const line(i);
                evaluator.adjoint(coefficients[line], points(i), values(i));
            });
}

template <class Basis>
struct ActiveBasis
{
    ddc::DiscreteElement<Basis> first;
    std::array<ddc::Real, Basis::degree() + 1> weights;

    template <class Derivative, class Point>
    KOKKOS_FUNCTION bool evaluate(Point const& point)
    {
        using Axis = typename Basis::continuous_dimension_type;
        ddc::Coordinate<Axis> x(point);
        auto const& basis = ddc::discrete_space<Basis>();
        if constexpr (std::is_void_v<Derivative>) {
            if (x < basis.rmin() || x > basis.rmax()) {
                if constexpr (Basis::is_periodic())
                    x -= Kokkos::floor((x - basis.rmin()) / basis.length()) * basis.length();
                else
                    return false;
            }
        }
        Kokkos::mdspan<ddc::Real, Kokkos::extents<std::size_t, Basis::degree() + 1>> const vals(
                weights.data());
        if constexpr (std::is_same_v<Derivative, Axis>)
            first = basis.eval_deriv(vals, x);
        else
            first = basis.eval_basis(vals, x);
        return true;
    }
};

/** DDC evaluates the expansion. Its transpose distributes a point value
 * over the same active tensor product. Point contributions add atomically,
 * whereas mesh calls clear the destination before processing the points.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Base, class Bases, class Grids, class Rules>
class EvaluationAdjoint;

template <class Base, class... Basis, class... Grid, class Rules>
class EvaluationAdjoint<Base, ddc::TypeSeq<Basis...>, ddc::TypeSeq<Grid...>, Rules> : public Base
{
    using Space = typename Base::memory_space;
    template <class B>
    static constexpr std::size_t index = ddc::type_seq_rank_v<B, ddc::TypeSeq<Basis...>>;

    // Extrapolation outside the domain must have a matching transpose.
    // Custom rules remain available to forward-only DDC calls.
    static constexpr bool supported
            = ((Basis::is_periodic()
                || (std::is_same_v<
                            ddc::type_seq_element_t<2 * index<Basis>, Rules>,
                            NullExtrapolationRule>
                    && std::is_same_v<
                            ddc::type_seq_element_t<2 * index<Basis> + 1, Rules>,
                            NullExtrapolationRule>))
               && ...);

    template <class Derivative, class Output, class Point>
    KOKKOS_FUNCTION static void add(Output const& output, Point const& point, ddc::Real value)
    {
        cexa::tuple<ActiveBasis<Basis>...> active;
        if (!(cexa::get<index<Basis>>(active).template evaluate<Derivative>(point) && ...))
            return;
        constexpr std::array<std::size_t, dimension> counts {(Basis::degree() + 1)...};
        for (std::size_t k = 0; k < ((Basis::degree() + 1) * ...); ++k) {
            std::size_t offset = k;
            std::array<std::size_t, dimension> local;
            for (std::size_t i = 0; i < dimension; ++i) {
                local[i] = offset % counts[i];
                offset /= counts[i];
            }
            ddc::DiscreteElement<Basis...> const node(
                    (cexa::get<index<Basis>>(active).first + local[index<Basis>])...);
            ddc::Real const weight
                    = (cexa::get<index<Basis>>(active).weights[local[index<Basis>]] * ...);
            Kokkos::atomic_add(&output(node), weight * value);
        }
    }
    template <class Coefficients, class Values>
    static void validate(Coefficients const& coefficients, Values const& values)
    {
        if (ddc::DiscreteDomain<Basis...>(coefficients.domain())
                    != ddc::DiscreteDomain<Basis...>(ddc::discrete_space<Basis>().full_domain()...)
            || ddc::remove_dims_of<Basis...>(coefficients.domain())
                       != ddc::remove_dims_of<Grid...>(values.domain()))
            throw std::invalid_argument("SplineEvaluator::adjoint domain mismatch");
    }

public:
    using Base::Base;
    static constexpr std::size_t dimension = sizeof...(Basis);

    template <class Layout, class... Dims>
    KOKKOS_FUNCTION void adjoint(
            ddc::ChunkSpan<ddc::Real, ddc::DiscreteDomain<Basis...>, Layout, Space> coefficients,
            ddc::Coordinate<Dims...> const& point,
            ddc::Real value) const
        requires(supported)
    {
        add<void>(coefficients, point, value);
    }

    // Transpose of a first partial derivative at an interior point.
    template <class Axis, class Layout, class... Dims>
    KOKKOS_FUNCTION void deriv_adjoint(
            ddc::ChunkSpan<ddc::Real, ddc::DiscreteDomain<Basis...>, Layout, Space> coefficients,
            ddc::Coordinate<Dims...> const& point,
            ddc::Real value) const
    {
        static_assert((std::is_same_v<Axis, typename Basis::continuous_dimension_type> || ...));
        add<Axis>(coefficients, point, value);
    }
    template <class Domain, class Layout, class ValueLayout, class CoordLayout, class... Dims>
    void adjoint(
            ddc::ChunkSpan<
                    ddc::Real,
                    typename Base::template batched_spline_domain_type<Domain>,
                    Layout,
                    Space> coefficients,
            ddc::ChunkSpan<ddc::Coordinate<Dims...> const, Domain, CoordLayout, Space> points,
            ddc::ChunkSpan<ddc::Real const, Domain, ValueLayout, Space> values) const
        requires(supported)
    {
        if (points.domain() != values.domain())
            throw std::invalid_argument("SplineEvaluator::adjoint coordinate domain mismatch");
        validate(coefficients, values);
        detail::scatter(*this, coefficients, values, points);
    }

    template <class Domain, class Layout, class ValueLayout>
    void adjoint(
            ddc::ChunkSpan<
                    ddc::Real,
                    typename Base::template batched_spline_domain_type<Domain>,
                    Layout,
                    Space> coefficients,
            ddc::ChunkSpan<ddc::Real const, Domain, ValueLayout, Space> values) const
        requires(supported)
    {
        validate(coefficients, values);
        detail::scatter(
                *this,
                coefficients,
                values,
                KOKKOS_LAMBDA(typename Domain::discrete_element_type i) {
                    return ddc::coordinate(ddc::DiscreteElement<Grid...>(i));
                });
    }
};

} // namespace detail

template <class Exec, class Space, class Basis, class Grid, class Lower, class Upper>
class SplineEvaluator
    : public detail::EvaluationAdjoint<
              ddc::SplineEvaluator<Exec, Space, Basis, Grid, Lower, Upper>,
              ddc::TypeSeq<Basis>,
              ddc::TypeSeq<Grid>,
              ddc::TypeSeq<Lower, Upper>>
{
    using Base = detail::EvaluationAdjoint<
            ddc::SplineEvaluator<Exec, Space, Basis, Grid, Lower, Upper>,
            ddc::TypeSeq<Basis>,
            ddc::TypeSeq<Grid>,
            ddc::TypeSeq<Lower, Upper>>;

public:
    using Base::Base;
};

template <class Exec, class Space, class Bases, class Grids, class Rules>
class SplineEvaluatorND
    : public detail::EvaluationAdjoint<
              ddc::SplineEvaluatorND<Exec, Space, Bases, Grids, Rules>,
              Bases,
              Grids,
              Rules>
{
    using Base = detail::EvaluationAdjoint<
            ddc::SplineEvaluatorND<Exec, Space, Bases, Grids, Rules>,
            Bases,
            Grids,
            Rules>;

public:
    using Base::Base;
};

} // namespace sil::basis_function::splines

namespace ddc {
namespace splines = sil::basis_function::splines;
}
