// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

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

    template <class Output, class Input>
    void operator()(Output const& coefficients, Input const& input) const
    {
        auto const samples = m_samples.span_view();
        ddc::parallel_for_each(
                m_exec,
                samples.domain(),
                KOKKOS_LAMBDA(typename Grid::discrete_element_type node) {
                    auto source = input.domain().front();
                    std::array<int, 2> count {};
                    std::array<double, 2> t {};
                    for (int axis = 0; axis < 2; ++axis) {
                        int const n = ddc::detail::array(input.domain().extents())[axis];
                        int const k = ddc::detail::array(node)[axis];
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
                            value += Boundary::weight(i, count[0] - 1, t[0])
                                     * Boundary::weight(j, count[1] - 1, t[1]) * input(sample);
                        }
                    samples(node) = value;
                });
        m_builder(coefficients, samples.span_cview());
    }
};
} // namespace sil::basis_function
