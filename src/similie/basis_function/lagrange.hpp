// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cassert>
#include <concepts>

#include <ddc/ddc.hpp>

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

template <int Degree>
struct Lagrange
{
    static_assert(Degree == 1 || Degree == 2);
    KOKKOS_FUNCTION static BasisWeights weights(int cell, double t, int cells, bool edge)
    {
        if constexpr (Degree == 2) {
            int const start = cell - cell % 2;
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

// Coordinates are expressed by a containing cell and fractions of its side
// lengths. At an interface the caller selects the trace by choosing the cell.
template <ReferenceCellBasis Basis, class Coefficients, class Index, class... Grid>
class ReferenceCellEvaluator
{
    using Element = ddc::DiscreteElement<Grid...>;
    using Point = std::array<double, sizeof...(Grid)>;
    using Value = std::array<double, Index::mem_size()>;
    ddc::DiscreteDomain<Grid...> m_domain;

public:
    KOKKOS_FUNCTION ReferenceCellEvaluator(ddc::DiscreteDomain<Grid...> const& domain)
        : m_domain(domain)
    {
    }

    KOKKOS_FUNCTION Value
    operator()(Element const& cell, Point const& point, Coefficients const& coefficients) const
    {
        assert(m_domain == coefficients.non_indices_domain());
        Value value {};
        ddc::device_for_each(coefficients.accessor().domain(), [&](auto component) {
            std::size_t samples = 1;
            std::array<BasisWeights, sizeof...(Grid)> axes;
            for (std::size_t axis = 0; axis < axes.size(); ++axis) {
                bool const edge = detail::spans_axis<Index>(component, axis);
                int const base = ddc::detail::array(cell)[axis]
                                 - ddc::detail::array(m_domain.front())[axis];
                assert(base >= 0 && base + 1 < ddc::detail::array(m_domain.extents())[axis]);
                assert(point[axis] >= 0 && point[axis] <= 1);
                axes[axis] = Basis::
                        weights(base,
                                point[axis],
                                ddc::detail::array(m_domain.extents())[axis] - 1,
                                edge);
                samples *= axes[axis].count;
            }
            double sum = 0;
            for (std::size_t sample = 0; sample < samples; ++sample) {
                std::size_t remainder = sample;
                Element node = m_domain.front();
                double weight = 1;
                for (std::size_t axis = 0; axis < axes.size(); ++axis) {
                    int const i = remainder % axes[axis].count;
                    remainder /= axes[axis].count;
                    ddc::detail::array(node)[axis] += axes[axis].first + i;
                    weight *= axes[axis].weights[i];
                }
                sum += weight * coefficients.mem(node, component);
            }
            value[component.template uid<Index>()] = sum;
        });
        return value;
    }
};

template <int Degree, class Coefficients, class Index, class... Grid>
using LagrangeEvaluator = ReferenceCellEvaluator<Lagrange<Degree>, Coefficients, Index, Grid...>;

/** Prepare degree-one or degree-two Lagrange coefficients on a tensor-product reference grid.
 * Vertex values and oriented cell integrals are already the coefficients of
 * the dual nodal and edge bases. The builder copies them to caller-owned storage.
 * \important This operator and documentation is fully AI-generated.
 */
template <int Degree, class Exec, class... Grid>
class LagrangeBuilder
{
    static_assert(Degree == 1 || Degree == 2);
    Exec m_exec;
    ddc::DiscreteDomain<Grid...> m_domain;

public:
    LagrangeBuilder(Exec const& exec, ddc::DiscreteDomain<Grid...> const& domain)
        : m_exec(exec)
        , m_domain(domain)
    {
    }

    template <class Output, class Input>
    Output operator()(Output const& coefficients, Input const& samples) const
    {
        assert(coefficients.non_indices_domain() == m_domain);
        ddc::parallel_deepcopy(m_exec, coefficients, samples);
        return coefficients;
    }
};

} // namespace sil::basis_function
