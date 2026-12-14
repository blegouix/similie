// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/patch.hpp>
#include <similie/exterior/form.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

#include "mapped_cell.hpp"

namespace sil::exterior {

/** Tensor-product edge and curl reconstruction on a logical tensor grid.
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
        Field value; // Logical one-form, including the spoke correction at the axis.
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
    // The logical axes are radius, height, angle. Duplicate seam rows and
    // zero-length angular edges carry no unknowns. Radial spokes plus the
    // axial line form a spanning tree when a gauge is requested.
    KOKKOS_FUNCTION static bool inactive(
            GridTopology3D topology,
            int axis,
            int i,
            int j,
            int k,
            int nx,
            int ny,
            int nz)
    {
        if (constrained(axis, i, j, k, nx, ny, nz))
            return true;
        if (topology == GridTopology3D::Open)
            return false;
        return k == nz - 1 || (!i && (axis == 2 || (axis == 1 && k)))
               || (topology == GridTopology3D::CylindricalTreeGauge
                   && (axis == 0 || (!i && axis == 1)));
    }
    struct Point
    {
        int i, j, k;
        int nx, ny, nz;
        Line const* line[3];
        MapSample3D const* map;
        GridTopology3D topology;
        KOKKOS_FUNCTION double weight() const
        {
            return line[0]->width * line[1]->width * line[2]->width * Rule::weight(0)
                   * (map ? map->determinant : 1.);
        }

        // Pair the logical one-form with the pulled-back current two-form.
        template <class Action>
        KOKKOS_FUNCTION void reduce_current(Field const& physical, Action const& add) const
        {
            auto const logical = map ? map->pullback<2>(physical) : physical;
            double const measure = weight() / (map ? map->determinant : 1.);
            for_each_edge([&](Edge const& edge) {
                double work = 0.;
                for (int d = 0; d < 3; ++d)
                    work += edge.value[d] * logical[d];
                add(edge.row, measure * work);
            });
        }

        // Integration by parts for J = d(stream) with zero boundary trace.
        template <class Action>
        KOKKOS_FUNCTION void reduce_curl_source(Field const& stream, Action const& add) const
        {
            for_each_edge([&](Edge const& edge) {
                double work = 0.;
                for (int d = 0; d < 3; ++d)
                    work += edge.curl[d] * stream[d];
                add(edge.row, weight() * work);
            });
        }

        template <class View>
        KOKKOS_FUNCTION Field reconstruct_potential(View const& input) const
        {
            Field logical {};
            for_each_edge([&](Edge const& e) {
                for (int d = 0; d < 3; ++d)
                    logical[d] += e.value[d] * input(e.row, 0);
            });
            return map ? map->pushforward<1>(logical) : logical;
        }

        template <class Action>
        KOKKOS_FUNCTION void for_each_edge(Action const& action) const
        {
            for (int axis = topology == GridTopology3D::CylindricalTreeGauge ? 1 : 0; axis < 3;
                 ++axis) {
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
                            if (topology != GridTopology3D::Open) {
                                node[2] = (node[2] + nz - 1) % (nz - 1);
                                if (!node[0] && axis == 1)
                                    node[2] = 0;
                            }
                            if (inactive(topology, axis, node[0], node[1], node[2], nx, ny, nz))
                                continue;
                            Edge e {};
                            e.row = 3 * (node[0] + nx * (node[1] + ny * node[2])) + axis;
                            e.value[axis] = x.edge[u] * y.nodal[v] * z.nodal[w];
                            e.curl[b] = x.edge[u] * y.nodal[v] * z.derivative[w];
                            e.curl[c] = -x.edge[u] * y.derivative[v] * z.nodal[w];
                            // Whitney forms on the triangular fan. With radial
                            // fraction r the outer edge carries r² dθ. The spoke
                            // correction r(1-r) dNθ keeps dN in the edge space.
                            // The axial curl then vanishes linearly in logical
                            // coordinates, cancelling the zero of det DF.
                            if (!i && topology != GridTopology3D::Open) {
                                double const r = line[0]->nodal[1];
                                if (axis == 2) {
                                    e.value[2] *= r;
                                    e.curl[0] *= r;
                                    e.curl[1] *= 2 * r;
                                } else if (axis == 0) {
                                    double const correction = r * (1. - r) * z.derivative[w];
                                    e.value[2] = correction * y.nodal[v];
                                    e.curl[0] = correction * y.derivative[v];
                                    e.curl[1] *= 2 * r;
                                }
                            }
                            if (map)
                                e.curl = map->pushforward<2>(e.curl);
                            action(e);
                        }
            }
        }
    };

private:
    Kokkos::View<Line*, MemorySpace> m_lines[3];
    Kokkos::View<Edge**, Kokkos::LayoutLeft, MemorySpace> m_edges;
    Kokkos::View<int*, MemorySpace> m_counts;
    Kokkos::View<MapSample3D*, MemorySpace> m_maps;
    GridTopology3D m_topology;
    int m_nx, m_ny, m_nz, m_capacity;

public:
    template <class Coordinates>
    CompatibleCurl3D(
            int order,
            Coordinates const& x,
            Coordinates const& y,
            Coordinates const& z,
            bool cache,
            std::array<std::vector<bool>, 3> const& cuts = {},
            std::vector<MappedCell3D> const& geometry = {},
            GridTopology3D topology = GridTopology3D::Open)
        : m_topology(topology)
        , m_nx(x.extent(0))
        , m_ny(y.extent(0))
        , m_nz(z.extent(0))
        , m_capacity(3 * order * (order + 1) * (order + 1))
    {
        if (order < 1 || order > 3 || m_nx < 2 || m_ny < 2 || m_nz < 2)
            throw std::invalid_argument("Invalid compatible curl degree or grid dimensions");
        if (topology != GridTopology3D::Open && (geometry.empty() || m_nz < 5))
            throw std::invalid_argument(
                    "Cylindrical reconstruction requires mapped cells and at least four sectors");
        std::array<std::vector<double>, 3> widths;
        int axis = 0;
        for (auto const& coords : {x, y, z}) {
            auto const h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), coords);
            int const cells = h.extent(0) - 1;
            if (!cuts[axis].empty() && cuts[axis].size() != static_cast<std::size_t>(cells))
                throw std::invalid_argument("Wrong number of material cuts");
            auto breaks = cuts[axis];
            if (axis == 0 && topology != GridTopology3D::Open && cells > 1) {
                breaks.resize(cells);
                breaks[1] = true;
            }
            bool const periodic = axis == 2 && topology != GridTopology3D::Open;
            auto const spans = periodic ? basis_function::periodic_spans(cells, order, breaks)
                                        : basis_function::uniform_spans(cells, order, h, breaks);
            auto& lines = m_lines[axis++];
            lines = Kokkos::View<Line*, MemorySpace>("edge basis", 2 * cells);
            auto host = Kokkos::create_mirror_view(lines);
            for (int i = 0; i < cells; ++i) {
                auto const& s = spans[i];
                double const dx = h(i + 1) - h(i);
                if (!(dx > 0.))
                    throw std::invalid_argument("Expected increasing logical coordinates");
                widths[axis - 1].push_back(dx);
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
        if (!geometry.empty()) {
            if (geometry.size() != size() / Rule::size)
                throw std::invalid_argument("Wrong mapped grid size");
            m_maps = decltype(m_maps)("map samples", size());
            auto host = Kokkos::create_mirror_view(m_maps);
            for (int q = 0; q < size(); ++q) {
                int const cell = q / Rule::size;
                int const i = cell % (m_nx - 1), j = cell / (m_nx - 1) % (m_ny - 1),
                          k = cell / ((m_nx - 1) * (m_ny - 1));
                host(q) = geometry
                        [cell](Rule::point(q % Rule::size),
                               {widths[0][i], widths[1][j], widths[2][k]});
                if (!(host(q).determinant > 0.) || !std::isfinite(host(q).determinant))
                    throw std::invalid_argument("Inverted or singular mapped cell");
            }
            Kokkos::deep_copy(m_maps, host);
        }
        if (cache)
            cache_edges();
    }

    KOKKOS_FUNCTION GridTopology3D topology() const
    {
        return m_topology;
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
                 &m_lines[2](2 * k + q / 4 % 2)},
                m_maps.data() ? &m_maps(q) : nullptr,
                m_topology};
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
