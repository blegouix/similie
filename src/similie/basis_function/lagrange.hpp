// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cassert>
#include <concepts>

#include <ddc/ddc.hpp>

#include "concepts.hpp"
#include "open_boundary.hpp"

namespace sil::basis_function {
// Stencil on one axis, with indices relative to the first patch vertex.
struct BasisWeights
{
    int first;
    int count;
    std::array<double, 4> weights;
};


template <class Basis>
concept ReferenceCellBasis = requires(int cell, double t, int cells, bool edge) {
    { Basis::weights(cell, t, cells, edge) } -> std::same_as<BasisWeights>;
};

template <int Degree, class Boundary = OpenBoundary>
struct Lagrange
{
    static_assert(Degree == 1 || Degree == 2);
    KOKKOS_FUNCTION static BasisWeights weights(int cell, double t, int cells, bool edge)
    {
        assert(cell < cells);
        if constexpr (Degree == 2) {
            int const start = Boundary::first(cell, Degree);
            if (start + 2 <= cells) {
                double const x = cell - start + t;
                if (edge)
                    return {start, 2, {1.5 - x, x - .5}};
                return {start, 3, {(x - 1) * (x - 2) / 2, x * (2 - x), x * (x - 1) / 2}};
            }
        }
        if (edge)
            return {cell, 1, {1}};
        return {cell, 2, {1 - t, t}};
    }
};

namespace detail {
template <class Index, class Component>
KOKKOS_FUNCTION bool spans_axis(Component component, std::size_t axis)
{
    for (std::size_t direction :
         Index::mem_id_to_canonical_natural_ids(component.template uid<Index>())) {
        if (direction == axis)
            return true;
    }
    return false;
}
} // namespace detail

template <class... Grid>
struct ReferenceCellPoint
{
    ddc::DiscreteElement<Grid...> cell;
    std::array<double, sizeof...(Grid)> coordinates;
};

// Coordinates are expressed by a containing cell and fractions of its side
// lengths. At an interface the caller selects the trace by choosing the cell.
template <ReferenceCellBasis Basis, class Coefficients, class Index, class... Grid>
class ReferenceCellEvaluator
{
    using Element = ddc::DiscreteElement<Grid...>;
    using Point = ReferenceCellPoint<Grid...>;
    using Value = std::array<double, Index::mem_size()>;
    ddc::DiscreteDomain<Grid...> m_domain;
    std::array<bool, sizeof...(Grid)> m_periodic;

    template <class Components, class Action>
    KOKKOS_FUNCTION void for_each_weight(
            Point const& point,
            Components const& components,
            Action const& action) const
    {
        ddc::device_for_each(components, [&](auto component) {
            std::size_t samples = 1;
            std::array<BasisWeights, sizeof...(Grid)> axes;
            for (std::size_t axis = 0; axis < axes.size(); ++axis) {
                bool const edge = detail::spans_axis<Index>(component, axis);
                int const base = ddc::detail::array(point.cell)[axis]
                                 - ddc::detail::array(m_domain.front())[axis];
                assert(base >= 0 && base < ddc::detail::array(m_domain.extents())[axis]);
                assert(point.coordinates[axis] >= 0 && point.coordinates[axis] <= 1);
                axes[axis] = Basis::
                        weights(base,
                                point.coordinates[axis],
                                ddc::detail::array(m_domain.extents())[axis]
                                        - (m_periodic[axis] ? 0 : 1),
                                edge);
                samples *= axes[axis].count;
            }
            for (std::size_t sample = 0; sample < samples; ++sample) {
                std::size_t remainder = sample;
                Element node = m_domain.front();
                double weight = 1;
                for (std::size_t axis = 0; axis < axes.size(); ++axis) {
                    int const i = remainder % axes[axis].count;
                    remainder /= axes[axis].count;
                    int const index = axes[axis].first + i;
                    int const extent = ddc::detail::array(m_domain.extents())[axis];
                    ddc::detail::array(node)[axis] += m_periodic[axis] ? index % extent : index;
                    weight *= axes[axis].weights[i];
                }
                action(node, component, weight);
            }
        });
    }

public:
    static constexpr std::size_t dimension = sizeof...(Grid);
    KOKKOS_FUNCTION ReferenceCellEvaluator(
            ddc::DiscreteDomain<Grid...> const& domain,
            std::array<bool, sizeof...(Grid)> periodic = {})
        : m_domain(domain)
        , m_periodic(periodic)
    {
    }

    KOKKOS_FUNCTION Value operator()(Point const& point, Coefficients const& coefficients) const
    {
        assert(m_domain == coefficients.non_indices_domain());
        Value value {};
        for_each_weight(
                point,
                coefficients.accessor().domain(),
                [&](Element node, auto component, double weight) {
                    value[component.template uid<Index>()]
                            += weight * coefficients.mem(node, component);
                });
        return value;
    }

    template <class Output>
    KOKKOS_FUNCTION void adjoint(Output const& output, Point const& point, Value const& value) const
    {
        assert(m_domain == output.non_indices_domain());
        for_each_weight(
                point,
                output.accessor().domain(),
                [&](Element node, auto component, double weight) {
                    Kokkos::atomic_add(
                            &output.mem(node, component),
                            weight * value[component.template uid<Index>()]);
                });
    }
};

template <int Degree, class Coefficients, class Index, class... Grid>
using LagrangeEvaluator = ReferenceCellEvaluator<Lagrange<Degree>, Coefficients, Index, Grid...>;

/** Copy coefficients for a basis dual to the sampling degrees of freedom.
 * Vertex values and oriented cell integrals already give the expansion coefficients.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Exec, class... Grid>
class ReferenceCellBuilder
{
    Exec m_exec;
    ddc::DiscreteDomain<Grid...> m_domain;

public:
    static constexpr std::size_t dimension = sizeof...(Grid);
    ReferenceCellBuilder(Exec const& exec, ddc::DiscreteDomain<Grid...> const& domain)
        : m_exec(exec)
        , m_domain(domain)
    {
    }

    template <class Output, class Input>
    void operator()(Output const& coefficients, Input const& samples) const
    {
        assert(coefficients.non_indices_domain() == m_domain);
        ddc::parallel_deepcopy(m_exec, coefficients, samples);
    }

    template <class Output, class Input>
    void adjoint(Output const& samples, Input const& coefficients) const
    {
        (*this)(samples, coefficients);
    }
};

template <int Degree, class Exec, class... Grid>
    requires(Degree == 1 || Degree == 2)
using LagrangeBuilder = ReferenceCellBuilder<Exec, Grid...>;

template <int Degree, class Coefficients, class Index, class... Grid>
using LagrangeEvaluatorND = ReferenceCellEvaluator<Lagrange<Degree>, Coefficients, Index, Grid...>;
template <int Degree, class Exec, class... Grid>
using LagrangeBuilderND = LagrangeBuilder<Degree, Exec, Grid...>;

} // namespace sil::basis_function
