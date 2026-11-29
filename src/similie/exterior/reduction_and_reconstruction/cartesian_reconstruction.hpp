// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cassert>
#include <stdexcept>

#include <similie/basis_function/cartesian_basis.hpp>
#include <similie/exterior/cochain_indices.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>
#include <similie/exterior/reduction_and_reconstruction/reduction_and_reconstruction.hpp>

namespace sil::exterior {

namespace detail {
template <class Index, class Component>
KOKKOS_FUNCTION bool spans_axis(Component component, std::size_t axis)
{
    if constexpr (Index::rank() > 0) {
        tensor::TensorAccessor<Index> const accessor;
        for (std::size_t direction :
             flat_natural_elem_ids(accessor.canonical_natural_element(component)))
            if (direction == axis)
                return true;
    }
    return false;
}
} // namespace detail

// Coordinates are expressed by a containing cell and fractions of its side
// lengths. At an interface the caller selects the trace by choosing the cell.
template <basis_function::CartesianBasis Basis, CochainType Input, class Index, class... Grid>
class CartesianReconstruction
{
    using Element = ddc::DiscreteElement<Grid...>;
    using Point = std::array<double, sizeof...(Grid)>;
    using Value = Form<std::array<double, Index::mem_size()>>;
    Input m_coefficients;
    ddc::DiscreteDomain<Grid...> m_domain;
    Point m_spacing;

public:
    KOKKOS_FUNCTION CartesianReconstruction(
            Input const& coefficients,
            ddc::DiscreteDomain<Grid...> const& domain,
            Point const& spacing)
        : m_coefficients(coefficients)
        , m_domain(domain)
        , m_spacing(spacing)
    {
        assert(domain == coefficients.non_indices_domain());
        for (double h : spacing)
            assert(h > 0);
    }

    KOKKOS_FUNCTION Value operator()(Element const& cell, Point const& point) const
    {
        Value value {};
        ddc::device_for_each(m_coefficients.accessor().domain(), [&](auto component) {
            double scale = 1;
            std::size_t samples = 1;
            std::array<basis_function::BasisWeights, sizeof...(Grid)> axes;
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
                sum += weight * m_coefficients.mem(node, component);
            }
            value[component.template uid<Index>()] = sum;
        });
        return value;
    }
};

// Constant physical form on the selected cell. Use the existing geometric
// inverse also on oblique and mapped cells.
template <
        class Indices,
        CochainType Input,
        class Position,
        CellComplex Complex = CellComplex::Primal>
class CellLocalConstantFormReconstruction
{
    using Index = reduction_index_t<Indices>;
    using Element = typename Position::non_indices_domain_t::discrete_element_type;
    Input m_cochain;
    Position m_position;

public:
    KOKKOS_FUNCTION CellLocalConstantFormReconstruction(
            Input const& cochain,
            Position const& position)
        : m_cochain(cochain)
        , m_position(position)
    {
    }

    KOKKOS_FUNCTION Form<std::array<double, Index::mem_size()>> operator()(
            Element const& cell,
            std::array<double, Position::non_indices_domain_t::rank()> const&) const
    {
        Form<std::array<double, Index::mem_size()>> result {};
        ddc::ChunkSpan<
                double,
                ddc::DiscreteDomain<Index>,
                Kokkos::layout_right,
                typename Input::memory_space>
                span(result.data(), tensor::TensorAccessor<Index>::domain());
        Reconstruction<Indices, Position, Element, Complex>::
        operator()(Form(tensor::Tensor(span)), m_cochain[cell], m_position, cell);
        return result;
    }
};
template <int Degree, class Input, class Index, class... Grid>
using LagrangeReconstruction
        = CartesianReconstruction<basis_function::Lagrange<Degree>, Input, Index, Grid...>;
template <int Degree, class Input, class Index, class... Grid>
using SplineReconstruction
        = CartesianReconstruction<basis_function::Spline<Degree>, Input, Index, Grid...>;

namespace detail {
// Integrate coefficients of a reference form on the oriented faces of a cell.
template <class Index, std::size_t Order, class Element, std::size_t Dim, class Pullback>
KOKKOS_FUNCTION auto integrate_reference_form(
        Element const& cell,
        std::array<double, Dim> const& origin,
        Pullback const& pullback)
{
    std::array<double, Index::mem_size()> result {};
    tensor::TensorAccessor<Index> const accessor;
    ddc::device_for_each(accessor.domain(), [&](auto component) {
        std::size_t const id = component.template uid<Index>();
        if constexpr (Index::rank() == 0)
            result[id] = pullback(cell, origin, component);
        else {
            GaussLegendreQuadrature<Index::rank(), Order> rule;
            auto const axes = flat_natural_elem_ids(accessor.canonical_natural_element(component));
            for (std::size_t q = 0; q < rule.size; ++q) {
                auto point = origin;
                auto const sample = rule.point(q);
                for (std::size_t i = 0; i < Index::rank(); ++i)
                    point[axes[i]] = sample[i];
                result[id] += rule.weight(q) * pullback(cell, point, component);
            }
        }
    });
    return result;
}
} // namespace detail

// Integrate a physical form on a uniform rectangular cell. Transverse
// coordinates select the face and its trace, including at patch boundaries.
template <class Index, std::size_t Order = 2, class Evaluator, class Element, std::size_t Dim>
KOKKOS_FUNCTION auto reduce_cartesian_form(
        Evaluator const& evaluate,
        Element const& cell,
        std::array<double, Dim> const& origin,
        std::array<double, Dim> const& spacing)
{
    return detail::integrate_reference_form<
            Index,
            Order>(cell, origin, [&](auto node, auto const& point, auto component) {
        double measure = 1;
        for (std::size_t axis = 0; axis < Dim; ++axis)
            if (detail::spans_axis<Index>(component, axis))
                measure *= spacing[axis];
        return measure * evaluate(node, point)[component.template uid<Index>()];
    });
}

// Integrate an evaluable physical form on a multilinearly mapped primal cell.
// The evaluator takes the cell and reference coordinates. Jacobian minors
// pull its physical coefficients back to the oriented reference face.
template <
        class Index,
        std::size_t Order = 2,
        CochainType Output,
        class Evaluator,
        class Position,
        class Element,
        std::size_t Dim>
KOKKOS_FUNCTION void reduce_form(
        Output const& output,
        Evaluator const& evaluate,
        Position const& position,
        Element const& cell,
        std::array<double, Dim> const& origin)
{
    using PositionIndex
            = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Position::indices_domain_t>>;
    static_assert(Dim == PositionIndex::size());
    tensor::TensorAccessor<Index> const accessor;
    auto const integral = detail::integrate_reference_form<
            Index,
            Order>(cell, origin, [&](auto node, auto const& point, auto component) {
        auto const physical = evaluate(node, point);
        if constexpr (Index::rank() == 0)
            return physical[0];
        else {
            constexpr std::size_t k = Index::rank();
            auto const axes
                    = detail::flat_natural_elem_ids(accessor.canonical_natural_element(component));
            std::array<double, Dim * k> tangents {};
            for (std::size_t j = 0; j < k; ++j) {
                for (std::size_t vertex = 0; vertex < (std::size_t(1) << Dim); ++vertex) {
                    if ((vertex >> axes[j]) & 1)
                        continue;
                    auto corner = node;
                    double weight = 1;
                    for (std::size_t d = 0; d < Dim; ++d) {
                        bool upper = (vertex >> d) & 1;
                        ddc::detail::array(corner)[d] += upper;
                        if (d != axes[j])
                            weight *= upper ? point[d] : 1 - point[d];
                    }
                    auto const edge = detail::edge_vector<PositionIndex>(position, corner, axes[j]);
                    for (std::size_t d = 0; d < Dim; ++d)
                        tangents[d * k + j] += weight * edge[d];
                }
            }
            double value = 0;
            ddc::device_for_each(accessor.domain(), [&](auto source) {
                auto const rows
                        = detail::flat_natural_elem_ids(accessor.canonical_natural_element(source));
                std::array<double, k * k> minor {};
                for (std::size_t i = 0; i < k; ++i)
                    for (std::size_t j = 0; j < k; ++j)
                        minor[i * k + j] = tangents[rows[i] * k + j];
                value += detail::reduction_determinant<k>(minor)
                         * physical[source.template uid<Index>()];
            });
            return value;
        }
    });
    ddc::device_for_each(accessor.domain(), [&](auto component) {
        output.mem(component) = integral[component.template uid<Index>()];
    });
}

// Factor and solve the tensor-product cardinal cubic collocation systems.
// Nodal rows have weights (1,4,1)/6, with identity endpoint rows (natural
// closure). Integrating the derivative basis gives the edge system, whose
// endpoint diagonal is 5/6. These systems commute with forward differences.
template <class Index, class Exec, class... Grid>
class CubicSplineCoefficients
{
    using Domain = ddc::DiscreteDomain<Grid...>;
    using Element = typename Domain::discrete_element_type;
    using Factors = Kokkos::View<double**, typename Exec::memory_space>;
    Domain m_domain;
    std::array<Factors, sizeof...(Grid)> m_factors;

public:
    explicit CubicSplineCoefficients(Domain const& domain) : m_domain(domain)
    {
        for (std::size_t axis = 0; axis < sizeof...(Grid); ++axis) {
            int const nodes = ddc::detail::array(domain.extents())[axis];
            if (nodes < 2)
                throw std::invalid_argument("Spline axis requires two vertices");
            Factors factors("cubic pivots", 2, nodes);
            auto host = Kokkos::create_mirror_view(factors);
            for (int edge = 0; edge < 2; ++edge) {
                int const count = nodes - edge;
                double previous = 0;
                for (int i = 0; i < count; ++i) {
                    bool const fixed = !edge && (i == 0 || i == count - 1);
                    double diagonal = 4 + edge * ((i == 0) + (i == count - 1));
                    host(edge, i) = fixed ? 1 : 1 / (diagonal - previous);
                    previous = fixed ? 0 : host(edge, i);
                }
            }
            Kokkos::deep_copy(factors, host);
            m_factors[axis] = factors;
        }
    }

    template <CochainType Input, CochainType Storage>
    void operator()(Exec const& exec, Storage const& storage, Input const& input) const
    {
        assert(storage.domain() == input.domain() && storage.non_indices_domain() == m_domain);
        ddc::parallel_deepcopy(exec, storage.coefficients(), input.coefficients());
        for (std::size_t axis = 0; axis < sizeof...(Grid); ++axis) {
            auto extents = m_domain.extents();
            int const nodes = ddc::detail::array(extents)[axis];
            ddc::detail::array(extents)[axis] = 1;
            Factors const factors = m_factors[axis];
            ddc::parallel_for_each(
                    exec,
                    Domain(m_domain.front(), extents),
                    KOKKOS_LAMBDA(Element origin) {
                        ddc::device_for_each(storage.accessor().domain(), [&](auto component) {
                            bool const edge = detail::spans_axis<Index>(component, axis);
                            int const count = nodes - edge;
                            Element elem = origin;
                            double previous = 0;
                            for (int i = 0; i < count; ++i) {
                                ddc::detail::array(elem)[axis]
                                        = ddc::detail::array(origin)[axis] + i;
                                double& rhs = storage.mem(elem, component);
                                if (edge || (i > 0 && i < count - 1))
                                    rhs = (6 * rhs - previous) * factors(edge, i);
                                previous = rhs;
                            }
                            for (int i = count - 2; i >= 0; --i) {
                                ddc::detail::array(elem)[axis]--;
                                double& rhs = storage.mem(elem, component);
                                if (edge || i > 0)
                                    rhs -= factors(edge, i) * previous;
                                previous = rhs;
                            }
                        });
                    });
        }
    }
};

// Midpoint sampling converts the reconstructed physical component into the
// edge-scaled flux consumed by the Cartesian DEC codifferential. The outer
// padded edge has zero exterior flux. Vertex sampling returns physical forms.
template <class Index, class Exec, class Output, class Method, class... Grid>
void sample_cartesian_vertices(
        Exec const& exec,
        Form<Output> const& output,
        Method const& method,
        ddc::DiscreteDomain<Grid...> const& domain)
{
    ddc::parallel_for_each(
            exec,
            domain,
            KOKKOS_LAMBDA(ddc::DiscreteElement<Grid...> node) {
                auto cell = node;
                std::array<double, sizeof...(Grid)> point {};
                for (std::size_t axis = 0; axis < point.size(); ++axis)
                    if (ddc::detail::array(node)[axis] == ddc::detail::array(domain.back())[axis]) {
                        --ddc::detail::array(cell)[axis];
                        point[axis] = 1;
                    }
                auto const value = method(cell, point);
                ddc::device_for_each(output.accessor().domain(), [&](auto component) {
                    output.mem(node, component) = value[component.template uid<Index>()];
                });
            });
}

template <class Index, class Exec, CochainType Output, class Method, class... Grid>
void sample_cartesian_edge_flux(
        Exec const& exec,
        Output const& output,
        Method const& method,
        ddc::DiscreteDomain<Grid...> const& domain,
        std::array<double, sizeof...(Grid)> const& spacing)
{
    static_assert(Index::rank() == 1);
    ddc::parallel_for_each(
            exec,
            domain,
            KOKKOS_LAMBDA(ddc::DiscreteElement<Grid...> node) {
                auto cell = node;
                std::array<double, sizeof...(Grid)> point {};
                for (std::size_t axis = 0; axis < point.size(); ++axis)
                    if (ddc::detail::array(node)[axis] == ddc::detail::array(domain.back())[axis]) {
                        --ddc::detail::array(cell)[axis];
                        point[axis] = 1;
                    }
                ddc::device_for_each(output.accessor().domain(), [&](auto component) {
                    auto const direction = component.template uid<Index>();
                    if (point[direction] == 1) {
                        output.mem(node, component) = 0;
                    } else {
                        point[direction] = .5;
                        output.mem(node, component)
                                = spacing[direction] * method(cell, point)[direction];
                        point[direction] = 0;
                    }
                });
            });
}

// For natural cubic splines the edge moment solve has symbol 1 - 2s/3
// and midpoint evaluation has symbol 1 - s/2, s = sin^2(theta/2).
// Both matrices use the same reflected edge closure. Their ratio is at
// most 3/2. Linear and quadratic Lagrange edge forms integrate exactly by
// the midpoint rule, as do linear splines.
template <class Basis>
inline constexpr double midpoint_flux_bound
        = std::is_same_v<Basis, basis_function::Spline<3>> ? 1.5 : 1.;

} // namespace sil::exterior
