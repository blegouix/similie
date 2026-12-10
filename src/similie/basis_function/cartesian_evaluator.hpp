// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cassert>

#include <ddc/ddc.hpp>

#include "cartesian_basis.hpp"

namespace sil::basis_function {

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
template <CartesianBasis Basis, class Coefficients, class Index, class... Grid>
class CartesianEvaluator
{
    using Element = ddc::DiscreteElement<Grid...>;
    using Point = std::array<double, sizeof...(Grid)>;
    using Value = std::array<double, Index::mem_size()>;
    ddc::DiscreteDomain<Grid...> m_domain;
    Point m_spacing;

public:
    KOKKOS_FUNCTION CartesianEvaluator(
            ddc::DiscreteDomain<Grid...> const& domain,
            Point const& spacing)
        : m_domain(domain)
        , m_spacing(spacing)
    {
        for (double h : spacing)
            assert(h > 0);
    }

    KOKKOS_FUNCTION Value
    operator()(Element const& cell, Point const& point, Coefficients const& coefficients) const
    {
        assert(m_domain == coefficients.non_indices_domain());
        Value value {};
        ddc::device_for_each(coefficients.accessor().domain(), [&](auto component) {
            double scale = 1;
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
                if (edge)
                    scale /= m_spacing[axis];
                samples *= axes[axis].count;
            }
            double sum = 0;
            for (std::size_t sample = 0; sample < samples; ++sample) {
                std::size_t remainder = sample;
                Element node = m_domain.front();
                double weight = scale;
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
using LagrangeEvaluator = CartesianEvaluator<Lagrange<Degree>, Coefficients, Index, Grid...>;

namespace splines {
template <int Degree, class Coefficients, class Index, class... Grid>
using CartesianSplineEvaluator = CartesianEvaluator<Spline<Degree>, Coefficients, Index, Grid...>;
} // namespace splines

} // namespace sil::basis_function
