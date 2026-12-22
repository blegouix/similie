// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <stdexcept>

#include "open_boundary.hpp"
#include "splines.hpp"

namespace sil::basis_function {

// Keep the physical vertex mesh unchanged. DDC's open cubic Greville grid
// adds one point a third of a cell from each end. Supply the missing values
// by one-sided interpolation, including tensor-product corner traces.
template <class Axis>
struct GrevilleGrid : ddc::NonUniformPointSampling<Axis>
{
};

// Enforce the same one-sided interpolation as the builder on control
// coefficients. Each column represents one homogeneous boundary constraint.
template <class Basis, class Boundary = OpenBoundary, class Matrix>
void greville_constraints(ddc::DiscreteDomain<Basis> const& domain, Matrix const& columns)
{
    static_assert(Basis::degree() == 3);
    int const n = domain.size();
    if (columns.extent_int(0) != n || columns.extent_int(1) != 2)
        throw std::invalid_argument("Invalid Greville constraint dimensions");
    if (n < 6)
        throw std::invalid_argument("Cubic Greville closure needs four samples");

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
                                   ddc::Coordinate<typename Basis::continuous_dimension_type>(
                                           side ? n - 3 - t : t))
                              .uid();
            for (int j = 0; j < 4; ++j)
                columns(first + j, side) += weight * values[j];
        };
        add(1. / 3., 1.);
        for (int j = 0; j < 4; ++j)
            add(j, -Boundary::weight(j, 3, 1. / 3.));
    }
}
namespace detail {
template <bool Transpose, class Boundary, class Exec, class Samples, class Input>
void transfer_greville(Exec const& exec, Samples const& samples, Input const& input)
{
    ddc::parallel_for_each(
            exec,
            samples.domain(),
            KOKKOS_LAMBDA(typename Samples::discrete_element_type node) {
                static_cast<void>(samples);
                auto source = input.domain().front();
                std::array<int, 2> count {};
                std::array<double, 2> t {};
                for (int axis = 0; axis < 2; ++axis) {
                    int const n = ddc::detail::array(input.domain().extents())[axis];
                    int const k = ddc::detail::array(node)[axis]
                                  - ddc::detail::array(samples.domain().front())[axis];
                    bool const extra = k == 1 || k == n;
                    count[axis] = extra ? 4 : 1;
                    t[axis] = k == 1 ? 1. / 3. : 8. / 3.;
                    ddc::detail::array(source)[axis] += k <= 1       ? 0
                                                        : k == n     ? n - 4
                                                        : k == n + 1 ? n - 1
                                                                     : k - 1;
                }
                double value = 0.;
                for (int i = 0; i < count[0]; ++i)
                    for (int j = 0; j < count[1]; ++j) {
                        auto sample = source;
                        ddc::detail::array(sample)[0] += i;
                        ddc::detail::array(sample)[1] += j;
                        double const w = Boundary::weight(i, count[0] - 1, t[0])
                                         * Boundary::weight(j, count[1] - 1, t[1]);
                        if constexpr (Transpose)
                            Kokkos::atomic_add(&input(sample), w * samples(node));
                        else
                            value += w * input(sample);
                    }
                if constexpr (!Transpose)
                    samples(node) = value;
            });
}
} // namespace detail

template <class Exec, class Builder, class Grid, class Boundary = OpenBoundary>
class GrevilleBuilder2D
{
    Exec m_exec;
    Builder m_builder;
    mutable ddc::Chunk<double, Grid, ddc::KokkosAllocator<double, typename Exec::memory_space>>
            m_samples;

public:
    GrevilleBuilder2D(Exec const& exec, Builder builder, Grid const& mesh)
        : m_exec(exec)
        , m_builder(std::move(builder))
        , m_samples(mesh, ddc::KokkosAllocator<double, typename Exec::memory_space>())
    {
    }

    static constexpr std::size_t dimension = 2;
    template <class Coefficients, class Input>
    void operator()(Coefficients const& coefficients, Input const& input) const
    {
        detail::transfer_greville<false, Boundary>(m_exec, m_samples.span_view(), input);
        m_builder(coefficients, m_samples.span_cview());
    }
    template <class Output, class Coefficients>
    void adjoint(Output const& output, Coefficients const& coefficients) const
    {
        m_builder.adjoint(m_samples.span_view(), coefficients);
        ddc::parallel_fill(m_exec, output, 0.);
        detail::transfer_greville<true, Boundary>(m_exec, m_samples.span_cview(), output);
    }
};
} // namespace sil::basis_function
