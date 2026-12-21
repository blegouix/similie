// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <cmath>
#include <stdexcept>

#include <ddc/ddc.hpp>

#include <similie/exterior/structured_complex.hpp>

namespace sil::exterior {

namespace detail {
template <int K, class Complex>
struct BoundaryRows
{
    Complex complex;

    template <class Action>
    KOKKOS_FUNCTION void for_each(int row, Action const& visit) const
    {
        complex.template boundary<K>(row, visit);
    }
};

// Both implicit boundaries and cached stencil rows use the same action.
// The transpose adds to its destination so an existing load can be retained.
template <bool Transpose, class Exec, class Rows, class Output, class Input>
void apply_incidence(Exec const& exec, Rows const& rows, Output const& output, Input const& input)
{
    Kokkos::parallel_for(
            Transpose ? "transposed coboundary" : "coboundary",
            Kokkos::RangePolicy<Exec>(exec, 0, Transpose ? input.size() : output.size()),
            KOKKOS_LAMBDA(int row) {
                (void)input;
                (void)output;
                (void)rows;
                if constexpr (Transpose) {
                    double const value = input(row);
                    rows.for_each(row, [&](int col, double sign) {
                        Kokkos::atomic_add(&output(col), sign * value);
                    });
                } else {
                    double sum = 0.;
                    rows.for_each(row, [&](int col, double sign) { sum += sign * input(col); });
                    output(row) = sum;
                }
            });
}
} // namespace detail

// The same oriented boundary supplies the forward action and its Euclidean transpose.
template <int K, class Complex>
struct Incidence
{
    Complex complex;

    template <class Exec, class Output, class Input>
    void operator()(Exec const& exec, Output const& output, Input const& input) const
    {
        auto const topology = complex;
        int const rows = topology.template space<K + 1>().size();
        if (input.data() == output.data() || input.size() != topology.template space<K>().size()
            || output.size() != rows)
            throw std::invalid_argument("Invalid incidence dimensions");
        detail::apply_incidence<
                false>(exec, detail::BoundaryRows<K, Complex> {topology}, output, input);
    }
    template <class Exec, class Output, class Input>
    void adjoint(Exec const& exec, Output const& output, Input const& input) const
    {
        auto const topology = complex;
        int const rows = topology.template space<K + 1>().size();
        if (input.data() == output.data() || input.size() != rows
            || output.size() != topology.template space<K>().size())
            throw std::invalid_argument("Invalid transposed incidence dimensions");
        Kokkos::deep_copy(exec, output, 0.);
        detail::apply_incidence<
                true>(exec, detail::BoundaryRows<K, Complex> {topology}, output, input);
    }
};

// Cache the oriented boundary of each face, optionally restricting the
// edge space (for example, to impose a gauge).
// Encoding a column as ±(index+1) reserves zero for a missing edge.
template <class MemorySpace>
class StructuredCoboundary
{
    Kokkos::View<int* [4], MemorySpace> m_columns;

    template <class View>
    auto column(View const& cochain) const
    {
        if (cochain.extent(0) != m_columns.extent(0) || cochain.extent(1) == 0)
            throw std::invalid_argument("Invalid structured incidence dimensions");
        return Kokkos::subview(cochain, Kokkos::ALL, 0);
    }

public:
    template <class Active>
    StructuredCoboundary(StructuredComplex3D const& grid, Active const& active)
        : m_columns("edge-to-face incidence", grid.size())
    {
        auto host = Kokkos::create_mirror_view(m_columns);
        for (int face = 0; face < grid.size(); ++face) {
            int entry = 0;
            grid.boundary<1>(face, [&](int edge, double sign) {
                if (active(edge))
                    host(face, entry++) = int(sign) * (edge + 1);
            });
        }
        Kokkos::deep_copy(m_columns, host);
    }

    // Explicit stencils supply their own offsets and orientation.
    template <class Stencil, class Active>
    StructuredCoboundary(
            StructuredComplex3D const& grid,
            Stencil const& stencil,
            Active const& active)
        : m_columns("edge-to-face incidence", grid.size())
    {
        auto host = Kokkos::create_mirror_view(m_columns);
        for (int axis = 0; axis < 3; ++axis) {
            auto const local = stencil(axis);
            int entry = 0;
            ddc::host_for_each(local.domain(), [&](auto elem) {
                double const sign = local.mem(elem);
                if (sign == 0.)
                    return;
                if (entry == 4 || std::abs(sign) != 1.)
                    throw std::invalid_argument("Invalid oriented face stencil");
                auto const offset = ddc::detail::array(elem);
                for (int face = axis; face < grid.size(); face += 3) {
                    if (!grid.active<2>(face))
                        continue;
                    int const n = face / 3;
                    int const edge = grid
                                             .row<1>(offset[3],
                                                     n % grid.nx + offset[0],
                                                     n / grid.nx % grid.ny + offset[1],
                                                     n / (grid.nx * grid.ny) + offset[2]);
                    if (edge >= 0 && active(edge))
                        host(face, entry) = int(sign) * (edge + 1);
                }
                ++entry;
            });
            if (entry != 4)
                throw std::invalid_argument("Incomplete oriented face stencil");
        }
        Kokkos::deep_copy(m_columns, host);
    }
    template <class Action>
    KOKKOS_FUNCTION void for_each(int face, Action const& action) const
    {
        for (int n = 0; n < 4; ++n) {
            int const column = m_columns(face, n);
            if (column)
                action(Kokkos::abs(column) - 1, column > 0 ? 1. : -1.);
        }
    }

    template <class Exec, class Input>
    Kokkos::View<double**, MemorySpace> operator()(Exec const& exec, Input const& edges) const
    {
        Kokkos::View<double**, MemorySpace>
                faces(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "face cochain"),
                      m_columns.extent(0),
                      1);
        detail::apply_incidence<false>(exec, *this, column(faces), column(edges));
        return faces;
    }

    // Add d^T times a dual face cochain to an existing edge load.
    template <class Exec, class Output, class Input>
    void adjoint(Exec const& exec, Output const& edges, Input const& faces) const
    {
        detail::apply_incidence<true>(exec, *this, column(edges), column(faces));
    }
};
} // namespace sil::exterior
