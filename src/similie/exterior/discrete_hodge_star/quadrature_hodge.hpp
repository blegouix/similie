// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/reduction_and_reconstruction/mapped_cell.hpp>

#include <Kokkos_Core.hpp>

namespace sil::exterior {

// Average line integrals over parallel, shifted dual grids. Each logical
// segment uses the physical tangent of the map and the Gauss subinterval
// assigned to that side. The same offsets in adjacent cells give continuous
// paths across shared faces. No trial basis enters this reduction.
template <class Point, class Action>
KOKKOS_FUNCTION void for_each_dual_edge(Point const& point, Action const& action)
{
    for (int axis = 0; axis < 3; ++axis) {
        for (int side = 0; side < 2; ++side) {
            int const face = point.grid.template row<2>(
                    axis,
                    point.i + (axis == 0) * side,
                    point.j + (axis == 1) * side,
                    point.k + (axis == 2) * side);
            if (face < 0)
                continue;
            double const fraction = side ? 1. - point.lower[axis] : point.lower[axis];
            double const scale = fraction * point.line[axis]->width * point.reference_weight;
            MapSample3D::Field weight {};
            if (point.map) {
                for (int d = 0; d < 3; ++d)
                    weight[d] = scale * point.map->tangent[axis][d];
            } else
                weight[axis] = scale;
            action(face, weight);
        }
    }
}

template <class Output, class Point, class Field>
KOKKOS_FUNCTION void reduce_dual_edges(Output const& output, Point const& point, Field const& value)
{
    for_each_dual_edge(point, [&](int face, Field const& weight) {
        double work = 0.;
        for (int d = 0; d < 3; ++d)
            work += weight[d] * value[d];
        Kokkos::atomic_add(&output(face, 0), work);
    });
}

// A constant Cartesian 2-form contributes one quarter of each
// cross-section to the dual face surrounding a primal edge.
template <class Output, class Point, class Field>
void reduce_dual_faces(Output const& output, Point const& point, Field const& current)
{
    auto const flux = point.map ? point.map->template pullback<2>(current) : current;
    for (int d = 0; d < 3; ++d) {
        double const area = point.line[(d + 1) % 3]->width * point.line[(d + 2) % 3]->width;
        for (int n = 0; n < 8; ++n) {
            if (n & (1 << d))
                continue;
            int const edge = point.grid.template row<
                    1>(d, point.i + (n & 1), point.j + ((n >> 1) & 1), point.k + (n >> 2));
            if (edge >= 0)
                output(edge, 0) += .25 * area * flux[d];
        }
    }
}

// Quadrature discrete Hodge. The pointwise law can be a continuous
// Hodge star, a nonlinear material response, or its linearization.
template <class Exec, class Quadrature, class Evaluator, class Input, class Law, class Reduce>
Kokkos::View<double**, typename Input::memory_space> quadrature_hodge(
        Exec const& exec,
        Quadrature const& quadrature,
        Evaluator const& evaluator,
        Input const& input,
        Law const& law,
        Reduce const& reduce)
{
    Kokkos::View<double**, typename Input::memory_space>
            dual(Kokkos::view_alloc(exec, "dual cochain"), input.extent(0), 1);
    Kokkos::parallel_for(
            "discrete Hodge",
            Kokkos::RangePolicy<Exec>(exec, 0, quadrature.size()),
            KOKKOS_LAMBDA(int q) {
                auto const point = quadrature.point(q);
                reduce(evaluator, dual, point, law(q, evaluator(point, input)));
            });
    return dual;
}
} // namespace sil::exterior
