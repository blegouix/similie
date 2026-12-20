// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <cmath>
#include <stdexcept>

#include <ddc/ddc.hpp>

#include <similie/exterior/structured_complex.hpp>

namespace sil::exterior {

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
        Kokkos::parallel_for(
                "coboundary",
                Kokkos::RangePolicy<Exec>(exec, 0, rows),
                KOKKOS_LAMBDA(int row) {
                    double sum = 0.;
                    topology.template boundary<K>(row, [&](int col, double sign) {
                        sum += sign * input(col);
                    });
                    output(row) = sum;
                });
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
        Kokkos::parallel_for(
                "transposed coboundary",
                Kokkos::RangePolicy<Exec>(exec, 0, rows),
                KOKKOS_LAMBDA(int row) {
                    topology.template boundary<K>(row, [&](int col, double sign) {
                        Kokkos::atomic_add(&output(col), sign * input(row));
                    });
                });
    }
};

// Store the four signed entries of each row of the edge-to-face
// coboundary. The supplied Coboundary::value stencils own the signs.
// Encoding a column as ±(index+1) reserves zero for a missing edge.
template <class MemorySpace>
class StructuredCoboundary
{
    Kokkos::View<int* [4], MemorySpace> m_columns;

public:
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
        auto const self = *this;
        Kokkos::parallel_for(
                "coboundary",
                Kokkos::RangePolicy<Exec>(exec, 0, faces.extent(0)),
                KOKKOS_LAMBDA(int f) {
                    double value = 0.;
                    self.for_each(f, [&](int e, double sign) { value += sign * edges(e, 0); });
                    faces(f, 0) = value;
                });
        return faces;
    }

    // Add d^T times a dual face cochain to an existing edge load.
    template <class Exec, class Output, class Input>
    void adjoint(Exec const& exec, Output const& edges, Input const& faces) const
    {
        auto const self = *this;
        Kokkos::parallel_for(
                "transpose coboundary",
                Kokkos::RangePolicy<Exec>(exec, 0, m_columns.extent(0)),
                KOKKOS_LAMBDA(int f) {
                    double const value = faces(f, 0);
                    self.for_each(f, [&](int e, double sign) {
                        Kokkos::atomic_add(&edges(e, 0), sign * value);
                    });
                });
    }
};
} // namespace sil::exterior
