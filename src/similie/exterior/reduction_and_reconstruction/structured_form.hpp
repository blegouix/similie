// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/concepts.hpp>
#include <similie/exterior/quadrature/form_quadrature.hpp>

namespace sil::exterior {

template <int Degree>
struct StructuredFormWeights
{
    using Field = MapSample3D::Field;
    static constexpr int dimension = 3;

    // Index the edges in the boundary of the supported faces. A global
    // line uses the canonical periodic index, including collapsed edges.
    template <class Point>
    KOKKOS_FUNCTION static int column_slot(Point const& point, int col)
    {
        int const node = col / 3;
        int const coords[]
                = {node % point.grid.nx,
                   node / point.grid.nx % point.grid.ny,
                   node / (point.grid.nx * point.grid.ny)};
        int slot = 0;
        for (int d = 2; d >= 0; --d) {
            auto const& line = *point.line[d];
            int offset = coords[d] - (line.period ? 0 : line.first);
            if (!line.period && point.grid.periodic(d)) {
                int const period = (d == 0   ? point.grid.nx
                                    : d == 1 ? point.grid.ny
                                             : point.grid.nz)
                                   - 1;
                offset = (offset + period) % period;
            }
            slot = slot * line.count(false) + offset;
        }
        return 3 * slot + col % 3;
    }
    template <class Point, class Action>
    KOKKOS_FUNCTION static void for_each_weight(Point const& point, Action const& action)
    {
        for (int axis = 0; axis < 3; ++axis) {
            int count[3];
            for (int d = 0; d < 3; ++d)
                count[d] = point.line[d]->count(Degree == 1 ? axis == d : axis != d);
            for (int k = 0; k < count[2]; ++k)
                for (int j = 0; j < count[1]; ++j)
                    for (int i = 0; i < count[0]; ++i) {
                        int const row = point.grid.template row<Degree>(
                                axis,
                                point.line[0]->first + i,
                                point.line[1]->first + j,
                                point.line[2]->first + k);
                        if (row < 0)
                            continue;
                        int const local[] = {i, j, k};
                        Field const logical(
                                basis_function::form_weight<Degree>(
                                        axis,
                                        point.line,
                                        local,
                                        point.i == 0 && point.grid.cylindrical()));
                        action(row,
                               point.map ? point.map->template pushforward<Degree>(logical)
                                         : logical);
                    }
        }
    }
};

// The input is a cochain in the control basis. The Euclidean adjoint
// accumulates into its dual. Quadrature weights belong to the caller.
template <int Degree>
class StructuredFormReconstruction
{
    using Field = MapSample3D::Field;

public:
    static constexpr int dimension = StructuredFormWeights<Degree>::dimension;

    template <class Point, class View>
    KOKKOS_FUNCTION Field operator()(Point const& point, View const& input) const
    {
        Field result {};
        StructuredFormWeights<Degree>::for_each_weight(point, [&](int row, Field const& weight) {
            for (int d = 0; d < 3; ++d)
                result[d] += weight[d] * input(row, 0);
        });
        return result;
    }

    template <class View, class Point>
    KOKKOS_FUNCTION void adjoint(View const& output, Point const& point, Field const& value) const
    {
        StructuredFormWeights<Degree>::for_each_weight(point, [&](int row, Field const& weight) {
            double work = 0.;
            for (int d = 0; d < 3; ++d)
                work += weight[d] * value[d];
            Kokkos::atomic_add(&output(row, 0), work);
        });
    }
};
static_assert(basis_function::BasisFunctionEvaluatorNDConcept<
              StructuredFormReconstruction<1>,
              FormQuadrature3D<Kokkos::HostSpace>::Point,
              Kokkos::View<double**, Kokkos::HostSpace>,
              MapSample3D::Field>);
static_assert(basis_function::BasisFunctionEvaluatorNDConcept<
              StructuredFormReconstruction<2>,
              FormQuadrature3D<Kokkos::HostSpace>::Point,
              Kokkos::View<double**, Kokkos::HostSpace>,
              MapSample3D::Field>);
} // namespace sil::exterior
