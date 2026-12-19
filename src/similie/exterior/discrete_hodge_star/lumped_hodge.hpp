// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/patch.hpp>

namespace sil::exterior {

// The transverse mass of an edge and the normal mass of a face use
// integrals of the same nodal basis. Integrate every active function,
// including those whose control point lies outside the current cell.
struct LumpedHodge3D
{
    int order;
    Kokkos::View<double*, Kokkos::SharedSpace> ratios[3];

    template <class Coordinates>
    LumpedHodge3D(
            basis_function::TensorProductBasis<3> const& basis,
            Coordinates const& x,
            Coordinates const& y,
            Coordinates const& z,
            std::array<std::vector<bool>, 3> const& cuts = {})
        : order(basis.radius())
    {
        if (order == 1)
            return;
        int axis = 0;
        for (auto const& coords : {x, y, z}) {
            auto const h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), coords);
            int const cells = h.extent(0) - 1;
            auto const spans = basis_function::
                    uniform_spans(cells, basis_function::degree(basis.axes[axis]), h, cuts[axis]);
            auto& mass = ratios[axis++];
            mass = Kokkos::View<double*, Kokkos::SharedSpace>("lumped_hodge", cells + 1);
            for (int i = 0; i < cells; ++i) {
                auto const w = spans[i].mean(i);
                for (int k = 0; k <= spans[i].degree; ++k)
                    mass(spans[i].first + k) += (h(i + 1) - h(i)) * w[k];
            }
            for (int i = 0; i <= cells; ++i)
                mass(i) /= .5 * (h(std::min(i + 1, cells)) - h(std::max(i - 1, 0)));
        }
    }

    KOKKOS_FUNCTION double face(int axis, int i, int j, int k) const
    {
        if (order == 1)
            return 1.;
        return ratios[axis](axis == 0 ? i : axis == 1 ? j : k);
    }

    KOKKOS_FUNCTION double edge(int axis, int i, int j, int k) const
    {
        return face((axis + 1) % 3, i, j, k) * face((axis + 2) % 3, i, j, k);
    }

    KOKKOS_FUNCTION double volume(int i, int j, int k) const
    {
        return face(0, i, j, k) * edge(0, i, j, k);
    }
};

// B samples control points at vertices. Its compatible edge map E is
// determined by E d = d B. Apply the transpose to loads so virtual work
// is invariant under the change from cochains to coefficient unknowns.
template <class Field, class Coordinates>
void transform_edges(
        Field const& field,
        Coordinates const& x,
        Coordinates const& y,
        Coordinates const& z,
        bool transpose,
        std::array<std::vector<bool>, 3> const& cuts = {},
        basis_function::TensorProductBasis<3> const& basis = 3)
{
    int const sizes[] = {int(x.extent(0)), int(y.extent(0)), int(z.extent(0))};
    int const total = sizes[0] * sizes[1] * sizes[2];
    int axis = 0, stride = 1;
    for (auto const& coords : {x, y, z}) {
        int const n = sizes[axis];
        if (basis.axes[axis] != basis_function::Reconstruction::Spline3) {
            stride *= n;
            ++axis;
            continue;
        }
        auto const spans = basis_function::uniform_spans(n - 1, 3, coords, cuts[axis]);
        std::vector<std::array<double, 4>> vertex(n), edge(n);
        for (int i = 0; i < n; ++i) {
            int const cell = std::min(i, n - 2);
            auto const& s = spans[cell];
            vertex[i] = s.weights(s.parameter(cell, i - cell)).value;
            if (i == n - 1)
                continue;
            auto const next = s.weights(s.parameter(i, 1.)).value;
            double sum = 0.;
            for (int k = 0; k < s.degree; ++k) {
                sum += vertex[i][k] - next[k];
                edge[i][k] = sum;
            }
        }
        std::vector<double> out(n);
        for (int start = 0; start < total; start += n * stride)
            for (int line = start; line < start + stride; ++line)
                for (int component = 0; component < 3; ++component) {
                    auto const row = [&](int i) { return 3 * (line + i * stride) + component; };
                    std::fill(out.begin(), out.end(), 0.);
                    bool const longitudinal = axis == component;
                    for (int i = 0; i < n - int(longitudinal); ++i) {
                        auto const& s = spans[std::min(i, n - 2)];
                        auto const& w = longitudinal ? edge[i] : vertex[i];
                        for (int k = 0; k <= s.degree - int(longitudinal); ++k) {
                            int const j = s.first + k;
                            if (transpose)
                                out[j] += w[k] * field(row(i), 0);
                            else
                                out[i] += w[k] * field(row(j), 0);
                        }
                    }
                    for (int i = 0; i < n; ++i)
                        field(row(i), 0) = out[i];
                }
        stride *= n;
        ++axis;
    }
}
} // namespace sil::exterior
