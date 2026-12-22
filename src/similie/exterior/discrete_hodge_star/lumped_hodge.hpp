// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/patch.hpp>
#include <similie/exterior/structured_complex.hpp>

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

    // On an open tensor grid a transverse direction contributes the
    // integrated nodal weight, a spanned direction the inverse edge length.
    template <int Degree, class Coordinates>
    KOKKOS_FUNCTION double mass(
            int component,
            std::array<int, 3> const& index,
            std::array<Coordinates, 3> const& coordinates) const
    {
        int const mask = StructuredComplex3D::Space<Degree>::mask(component);
        double result = 1.;
        for (int d = 0; d < 3; ++d) {
            auto const& x = coordinates[d];
            int const i = index[d];
            if (mask & (1 << d))
                result /= x(i + 1) - x(i);
            else {
                int const lo = i == 0 ? i : i - 1;
                int const hi = i + 1 == x.extent_int(0) ? i : i + 1;
                result *= .5 * (x(hi) - x(lo)) * face(d, index[0], index[1], index[2]);
            }
        }
        return result;
    }
};

// Rows of G^T M1 and the inverse vertex mass for the lumped
// codifferential M0^{-1} G^T M1 on an open tensor grid.
template <class MemorySpace>
class LumpedGradientTranspose
{
    Kokkos::View<int* [6], MemorySpace> m_columns;
    Kokkos::View<double* [6], MemorySpace> m_weights;
    Kokkos::View<double*, MemorySpace> m_inverse_mass;

public:
    template <class Coordinates>
    void build(
            StructuredComplex3D const& grid,
            LumpedHodge3D const& hodge,
            std::array<Coordinates, 3> const& coordinates)
    {
        if (grid.periodic(0) || grid.periodic(1) || grid.periodic(2))
            throw std::invalid_argument("Open axes required for lumped vertex weights");
        int const vertices = grid.space<0>().size();
        m_columns = decltype(m_columns)("incident edges", vertices);
        m_weights = decltype(m_weights)("weighted incidence", vertices);
        m_inverse_mass = decltype(m_inverse_mass)("inverse vertex mass", vertices);
        using Exec = typename MemorySpace::execution_space;
        Exec const exec;
        auto const rows = *this;
        Kokkos::parallel_for(
                "lumped gradient transpose",
                Kokkos::RangePolicy<Exec>(exec, 0, size()),
                KOKKOS_LAMBDA(int n) {
                    std::array<int, 3> const
                            node {n % grid.nx, n / grid.nx % grid.ny, n / (grid.nx * grid.ny)};
                    rows.m_inverse_mass(n) = 1. / hodge.mass<0>(0, node, coordinates);
                    for (int d = 0; d < 3; ++d) {
                        int const edge = grid.space<1>().row(d, node);
                        if (edge < 0)
                            continue;
                        double const mass = hodge.mass<1>(d, node, coordinates);
                        grid.boundary<0>(edge, [&](int vertex, double sign) {
                            // Each end owns a distinct slot, so adjacent
                            // edges can fill the transpose concurrently.
                            int const slot = 2 * d + int(sign > 0.);
                            rows.m_columns(vertex, slot) = edge;
                            rows.m_weights(vertex, slot) = sign * mass;
                        });
                    }
                });
        exec.fence();
    }

    KOKKOS_FUNCTION int size() const
    {
        return m_inverse_mass.extent_int(0);
    }
    KOKKOS_FUNCTION double inverse_mass(int vertex) const
    {
        return m_inverse_mass(vertex);
    }

    template <class Visit>
    KOKKOS_FUNCTION void for_each(int vertex, Visit const& visit) const
    {
        for (int slot = 0; slot < 6; ++slot) {
            double const weight = m_weights(vertex, slot);
            if (weight != 0.)
                visit(m_columns(vertex, slot), weight);
        }
    }

    // Apply one vertex contribution of M1 G M0^{-1} G^T M1.
    template <class Input, class Add>
    KOKKOS_FUNCTION void apply_row(int vertex, Input const& input, Add const& add) const
    {
        double value = 0.;
        for_each(vertex, [&](int edge, double w) { value += w * input(edge); });
        value *= inverse_mass(vertex);
        for_each(vertex, [&](int edge, double w) { add(edge, w * value); });
    }

    template <bool DiagonalOnly, class Add>
    KOKKOS_FUNCTION void assemble_row(int vertex, Add const& add) const
    {
        double const scale = inverse_mass(vertex);
        for_each(vertex, [&](int row, double w) {
            if constexpr (DiagonalOnly)
                add(row, row, scale * w * w);
            else
                for_each(vertex, [&](int col, double v) { add(row, col, scale * w * v); });
        });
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
