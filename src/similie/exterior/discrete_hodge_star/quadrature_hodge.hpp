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
// paths across shared faces. On a Fourier line, project onto the resolved
// spectrum and integrate on the staggered dual grid instead.
template <class Point, class Action>
KOKKOS_FUNCTION void for_each_dual_edge(Point const& point, Action const& action)
{
    for (int axis = 0; axis < 3; ++axis) {
        int count[3];
        for (int d = 0; d < 3; ++d)
            count[d] = point.line[d]->period ? point.line[d]->period : 1 + int(axis == d);
        for (int k = 0; k < count[2]; ++k)
            for (int j = 0; j < count[1]; ++j)
                for (int i = 0; i < count[0]; ++i) {
                    int const face
                            = point.grid
                                      .template row<2>(axis, point.i + i, point.j + j, point.k + k);
                    if (face < 0)
                        continue;
                    int const local[] = {i, j, k};
                    double scale = point.line[axis]->width * point.reference_weight;
                    for (int d = 0; d < 3; ++d) {
                        auto const& line = *point.line[d];
                        if (line.period) {
                            auto const& w = line.kernel[local[d] ? line.period - local[d] : 0];
                            scale *= axis == d ? w.dual_edge : w.dual_node;
                        } else if (axis == d)
                            scale *= local[d] ? 1. - point.lower[d] : point.lower[d];
                    }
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

namespace detail {
// Sum factorization for face cochains. Expand the last axis first, so
// the global Fourier sum is shared by all transverse quadrature points.
// The reverse sweep contracts either test forms or staggered dual edges.
template <int D, bool Transpose, class Exec, class Rule, class Coarse, class Fine>
void contract_faces(
        Exec const& exec,
        Rule const& rule,
        Coarse const& coarse,
        Fine const& fine,
        bool galerkin)
{
    auto const grid = rule.grid();
    int const p = rule.points_per_axis();
    int const nx = D == 0 ? (grid.nx - 1) * p : grid.nx;
    int const ny = D <= 1 ? (grid.ny - 1) * p : grid.ny;
    Kokkos::parallel_for(
            "face basis contraction",
            Kokkos::RangePolicy<Exec>(exec, 0, fine.extent(0)),
            KOKKOS_LAMBDA(int n) {
                int const x = n % nx, y = n / nx % ny, z = n / (nx * ny);
                int const cell = (D == 0 ? x / p : 0)
                                 + (grid.nx - 1) * ((D <= 1 ? y / p : 0) + (grid.ny - 1) * (z / p));
                int const q = (D == 0 ? x % p : 0)
                              + p * ((D <= 1 ? y % p : 0) + p * (z % p + p * cell));
                auto const point = rule.point(q);
                auto const& line = *point.line[D];
                int const i = D == 0 ? point.i : D == 1 ? point.j : point.k;
                bool const dual = Transpose && !galerkin;
                // A fourth channel carries the angular derivative of the
                // theta-normal face on the collapsed first radial cell.
                for (int a = 0; a < (grid.cylindrical() && !dual ? 4 : 3); ++a) {
                    int const axis = a == 3 ? 2 : a;
                    bool const spans = axis != D;
                    int const count = dual && !line.period ? 1 + int(!spans) : line.count(spans);
                    double sum = 0.;
                    for (int l = 0; l < count; ++l) {
                        int index = (dual ? i : line.first) + l;
                        if (D != 2 && grid.periodic(D)) {
                            int const period = (D == 0 ? grid.nx : grid.ny) - 1;
                            index = (index + period) % period;
                        }
                        int row;
                        int column;
                        if constexpr (D == 2) {
                            row = grid.template row<2>(axis, x, y, index);
                            if (row < 0)
                                continue;
                            column = 0;
                        } else {
                            row = D == 1 ? x + grid.nx * (index + grid.ny * z)
                                         : index + grid.nx * (y + ny * z);
                            column = a;
                        }
                        double w;
                        if (dual) {
                            if (line.period) {
                                auto const& k = line.kernel[l ? line.period - l : 0];
                                w = spans ? k.dual_node : k.dual_edge;
                            } else
                                w = spans ? 1. : l ? 1. - point.lower[D] : point.lower[D];
                            if (!spans)
                                w *= line.width;
                        } else if (a == 3 && D == 2)
                            w = line.gradient(l);
                        else if (a == 3 && D == 0)
                            w = i == 0 ? 1. : 0.;
                        else
                            w = line.value(l, spans);
                        if (Transpose)
                            Kokkos::atomic_add(&coarse(row, column), w * fine(n, a));
                        else
                            sum += w * coarse(row, column);
                    }
                    if (!Transpose)
                        fine(n, a) = sum;
                }
            });
}

template <class Exec, class Rule, class Input>
auto expand_faces(Exec const& exec, Rule const& rule, Input const& input)
{
    auto const g = rule.grid();
    int const p = rule.points_per_axis();
    using Buffer = Kokkos::View<double* [4], typename Input::memory_space>;
    auto const alloc = Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "face samples");
    Buffer z(alloc, g.nx * g.ny * (g.nz - 1) * p),
            yz(alloc, g.nx * (g.ny - 1) * (g.nz - 1) * p * p), xyz(alloc, rule.size());
    contract_faces<2, false>(exec, rule, input, z, true);
    contract_faces<1, false>(exec, rule, z, yz, true);
    contract_faces<0, false>(exec, rule, yz, xyz, true);
    return xyz;
}

template <class Point, class Samples>
KOKKOS_FUNCTION MapSample3D::Field face_value(Point const& point, Samples const& samples, int n)
{
    MapSample3D::Field b {samples(n, 0), samples(n, 1), samples(n, 2)};
    if (point.grid.cylindrical() && point.i == 0) {
        double const r = point.line[0]->nodal[1];
        b[0] = r * b[0] - r * (1. - r) * samples(n, 3);
        b[1] *= 2. * r;
    }
    return point.map ? point.map->template pushforward<2>(b) : b;
}
} // namespace detail

template <class Exec, class Rule, class Input, class Law>
Kokkos::View<double**, typename Input::memory_space> factored_face_hodge(
        Exec const& exec,
        Rule const& rule,
        Input const& input,
        Input const& base,
        Law const& law,
        bool galerkin)
{
    auto const g = rule.grid();
    int const p = rule.points_per_axis();
    auto const samples = detail::expand_faces(exec, rule, input);
    using Buffer = Kokkos::View<double* [4], typename Input::memory_space>;
    Buffer const state = base.extent(0) ? detail::expand_faces(exec, rule, base) : Buffer();
    Kokkos::parallel_for(
            "face material response",
            Kokkos::RangePolicy<Exec>(exec, 0, rule.size()),
            KOKKOS_LAMBDA(int q) {
                auto const point = rule.point(q);
                int const x = p * point.i + q % p, y = p * point.j + q / p % p,
                          z = p * point.k + q / (p * p) % p;
                int const n = x + p * (g.nx - 1) * (y + p * (g.ny - 1) * z);
                auto const b0 = state.extent(0) ? detail::face_value(point, state, n)
                                                : MapSample3D::Field {};
                auto const h = law(q, b0, detail::face_value(point, samples, n));
                auto const logical = point.map ? point.map->template pullback<1>(h) : h;
                double const scale
                        = galerkin ? point.weight() / (point.map ? point.map->determinant : 1.)
                                   : point.reference_weight;
                for (int a = 0; a < 3; ++a)
                    samples(n, a) = scale * logical[a];
                samples(n, 3) = 0.;
                if (galerkin && g.cylindrical() && point.i == 0) {
                    double const r = point.line[0]->nodal[1];
                    samples(n, 3) = -r * (1. - r) * samples(n, 0);
                    samples(n, 0) *= r;
                    samples(n, 1) *= 2. * r;
                }
            });
    auto const alloc = Kokkos::view_alloc(exec, "dual face samples");
    Buffer z(alloc, g.nx * g.ny * (g.nz - 1) * p),
            yz(alloc, g.nx * (g.ny - 1) * (g.nz - 1) * p * p);
    Kokkos::View<double**, typename Input::memory_space> dual(alloc, input.extent(0), 1);
    detail::contract_faces<0, true>(exec, rule, yz, samples, galerkin);
    detail::contract_faces<1, true>(exec, rule, z, yz, galerkin);
    detail::contract_faces<2, true>(exec, rule, dual, z, galerkin);
    return dual;
}
} // namespace sil::exterior
