// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/patch.hpp>
#include <similie/exterior/form.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

namespace sil::exterior {

/** Tensor-product edge and curl reconstruction on a rectilinear grid.
 * \important This operator and documentation is fully AI-generated.
 * For nodal basis N, the compatible edge basis is E_i = -sum_{j<=i} N'_j.
 * Thus N'_i = E_{i-1}-E_i. The curl below is exactly the signed edge-to-face
 * incidence followed by reconstruction with N_x E_y E_z and cyclic permutations.
 * Both trial fields and test fields use these same physical two-forms.
 */
template <class MemorySpace>
class CompatibleCurl3D
{
public:
    using Field = Form<std::array<double, 3>>;
    using Rule = GaussLegendreQuadrature<3, 2>;
    struct Edge
    {
        int row;
        double value;
        Field curl;
    };
    struct Line
    {
        int first, degree;
        double width;
        std::array<double, 4> nodal, derivative, edge;
    };
    // Natural magnetic boundary conditions retain tangential edges.
    // Only the padding after the last edge of each line is constrained.
    KOKKOS_FUNCTION static bool constrained(int axis, int i, int j, int k, int nx, int ny, int nz)
    {
        return axis == 0 ? i + 1 == nx : axis == 1 ? j + 1 == ny : k + 1 == nz;
    }
    struct Point
    {
        int i, j, k;
        int nx, ny, nz;
        Line const* line[3];
        KOKKOS_FUNCTION double weight() const
        {
            return line[0]->width * line[1]->width * line[2]->width * Rule::weight(0);
        }

        template <class Action>
        KOKKOS_FUNCTION void for_each_edge(Action const& action) const
        {
            for (int axis = 0; axis < 3; ++axis) {
                int const b = (axis + 1) % 3, c = (axis + 2) % 3;
                auto const& x = *line[axis];
                auto const& y = *line[b];
                auto const& z = *line[c];
                for (int u = 0; u < x.degree; ++u)
                    for (int v = 0; v <= y.degree; ++v)
                        for (int w = 0; w <= z.degree; ++w) {
                            int node[3];
                            node[axis] = x.first + u;
                            node[b] = y.first + v;
                            node[c] = z.first + w;
                            if (constrained(axis, node[0], node[1], node[2], nx, ny, nz))
                                continue;
                            Edge e {};
                            e.row = 3 * (node[0] + nx * (node[1] + ny * node[2])) + axis;
                            e.value = x.edge[u] * y.nodal[v] * z.nodal[w];
                            e.curl[b] = x.edge[u] * y.nodal[v] * z.derivative[w];
                            e.curl[c] = -x.edge[u] * y.derivative[v] * z.nodal[w];
                            action(e);
                        }
            }
        }
    };

private:
    Kokkos::View<Line*, MemorySpace> m_lines[3];
    Kokkos::View<Edge**, Kokkos::LayoutLeft, MemorySpace> m_edges;
    Kokkos::View<int*, MemorySpace> m_counts;
    int m_nx, m_ny, m_nz, m_capacity;

public:
    template <class Coordinates>
    CompatibleCurl3D(
            int order,
            Coordinates const& x,
            Coordinates const& y,
            Coordinates const& z,
            bool cache,
            std::array<std::vector<bool>, 3> const& cuts = {})
        : m_nx(x.extent(0))
        , m_ny(y.extent(0))
        , m_nz(z.extent(0))
        , m_capacity(3 * order * (order + 1) * (order + 1))
    {
        int axis = 0;
        for (auto const& coords : {x, y, z}) {
            auto const h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), coords);
            int const cells = h.extent(0) - 1;
            auto const spans = basis_function::uniform_spans(cells, order, h, cuts[axis]);
            auto& lines = m_lines[axis++];
            lines = Kokkos::View<Line*, MemorySpace>("edge basis", 2 * cells);
            auto host = Kokkos::create_mirror_view(lines);
            for (int i = 0; i < cells; ++i) {
                auto const& s = spans[i];
                double const dx = h(i + 1) - h(i);
                double const scale = (s.parameter(i, 1.) - s.parameter(i, 0.)) / dx;
                for (int q = 0; q < 2; ++q) {
                    auto const w = s.weights(s.parameter(i, Rule::point(q)[0]));
                    Line& l = host(2 * i + q);
                    l.first = s.first;
                    l.degree = s.degree;
                    l.width = dx;
                    l.nodal = w.value;
                    double sum = 0.;
                    for (int a = 0; a <= s.degree; ++a) {
                        l.derivative[a] = scale * w.derivative[a];
                        sum -= l.derivative[a];
                        l.edge[a] = sum;
                    }
                }
            }
            Kokkos::deep_copy(lines, host);
        }
        if (cache)
            cache_edges();
    }

    void cache_edges()
    {
        if (cached())
            return;
        m_counts = decltype(m_counts)("edge counts", size());
        m_edges = decltype(m_edges)(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "curl samples"),
                size(),
                m_capacity);
        auto const self = *this;
        Kokkos::parallel_for(
                "cache compatible curl",
                Kokkos::RangePolicy<typename MemorySpace::execution_space>(0, size()),
                KOKKOS_LAMBDA(int q) {
                    int count = 0;
                    self.point(q).for_each_edge(
                            [&](Edge const& e) { self.m_edges(q, count++) = e; });
                    self.m_counts(q) = count;
                });
        Kokkos::fence();
    }
    KOKKOS_FUNCTION int size() const
    {
        return (m_nx - 1) * (m_ny - 1) * (m_nz - 1) * Rule::size;
    }
    KOKKOS_FUNCTION int capacity() const
    {
        return m_capacity;
    }
    KOKKOS_FUNCTION bool cached() const
    {
        return m_counts.extent(0) != 0;
    }
    KOKKOS_FUNCTION int count(int q) const
    {
        return m_counts(q);
    }
    KOKKOS_FUNCTION Edge const& edge(int q, int a) const
    {
        return m_edges(q, a);
    }
    KOKKOS_FUNCTION Point point(int q) const
    {
        int const cell = q / Rule::size;
        int const i = cell % (m_nx - 1), j = cell / (m_nx - 1) % (m_ny - 1),
                  k = cell / ((m_nx - 1) * (m_ny - 1));
        return {i,
                j,
                k,
                m_nx,
                m_ny,
                m_nz,
                {&m_lines[0](2 * i + q % 2),
                 &m_lines[1](2 * j + q / 2 % 2),
                 &m_lines[2](2 * k + q / 4 % 2)}};
    }
    template <class Action>
    KOKKOS_FUNCTION void for_each_edge(int q, Action const& action) const
    {
        if (cached()) {
            for (int a = 0; a < count(q); ++a)
                action(edge(q, a));
        } else
            point(q).for_each_edge(action);
    }
    template <class View>
    KOKKOS_FUNCTION Field operator()(int q, View const& input) const
    {
        Field result {};
        for_each_edge(q, [&](Edge const& e) {
            for (int d = 0; d < 3; ++d)
                result[d] += e.curl[d] * input(e.row, 0);
        });
        return result;
    }
};
} // namespace sil::exterior
