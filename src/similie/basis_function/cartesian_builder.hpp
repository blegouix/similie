// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <stdexcept>

#include "cartesian_evaluator.hpp"

namespace sil::basis_function {

/** Prepare degree-one or degree-two Lagrange coefficients on a Cartesian patch.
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

namespace splines {

// Factor and solve the tensor-product cardinal cubic collocation systems.
// Nodal rows have weights (1,4,1)/6, with identity endpoint rows (natural
// closure). Integrating the derivative basis gives the edge system, whose
// endpoint diagonal is 5/6. These systems commute with forward differences.
template <class Index, class Exec, class... Grid>
class CubicSplineBuilder
{
    using Domain = ddc::DiscreteDomain<Grid...>;
    using Element = typename Domain::discrete_element_type;
    using Factors = Kokkos::View<double**, typename Exec::memory_space>;
    Exec m_exec;
    Domain m_domain;
    std::array<Factors, sizeof...(Grid)> m_factors;

public:
    explicit CubicSplineBuilder(Exec const& exec, Domain const& domain)
        : m_exec(exec)
        , m_domain(domain)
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

    template <class Input, class Storage>
    Storage operator()(Storage const& storage, Input const& input) const
    {
        Exec const& exec = m_exec;
        assert(storage.domain() == input.domain() && storage.non_indices_domain() == m_domain);
        ddc::parallel_deepcopy(exec, storage, input);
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
        return storage;
    }
};

template <int Degree, class Index, class Exec, class... Grid>
    requires(Degree == 1 || Degree == 3)
using CartesianSplineBuilder = std::conditional_t<
        Degree == 1,
        LagrangeBuilder<1, Exec, Grid...>,
        CubicSplineBuilder<Index, Exec, Grid...>>;

} // namespace splines
} // namespace sil::basis_function
