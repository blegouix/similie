// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/form_basis.hpp>
#include <similie/exterior/reduction_and_reconstruction/mapped_cell.hpp>
#include <similie/exterior/structured_complex.hpp>

#include "quadrature.hpp"

namespace sil::exterior {
template <class MemorySpace>
class FormQuadrature3D
{
    using Line = basis_function::FormBasisLine;
    Kokkos::View<Line*, MemorySpace> m_lines[3];
    Kokkos::View<MapSample3D*, MemorySpace> m_maps;
    GridTopology3D m_topology;
    int m_nx, m_ny, m_nz;

public:
    using Rule = GaussLegendreQuadrature<3, 2>;
    struct Point
    {
        int i, j, k;
        StructuredComplex3D grid;
        Line const* line[3];
        MapSample3D const* map;
        KOKKOS_FUNCTION double weight() const
        {
            return line[0]->width * line[1]->width * line[2]->width * Rule::weight(0)
                   * (map ? map->determinant : 1.);
        }
    };
    template <class Coordinates>
    FormQuadrature3D(
            int order,
            Coordinates const& x,
            Coordinates const& y,
            Coordinates const& z,
            std::array<std::vector<bool>, 3> const& cuts = {},
            std::vector<MappedCell3D> const& geometry = {},
            GridTopology3D topology = GridTopology3D::Open)
        : m_topology(topology)
        , m_nx(x.extent(0))
        , m_ny(y.extent(0))
        , m_nz(z.extent(0))
    {
        if (order < 1 || order > 3 || m_nx < 2 || m_ny < 2 || m_nz < 2)
            throw std::invalid_argument("Invalid form reconstruction degree or grid dimensions");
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
            lines = Kokkos::View<Line*, MemorySpace>("form basis", 2 * cells);
            auto host = Kokkos::create_mirror_view(lines);
            for (int i = 0; i < cells; ++i) {
                auto const& s = spans[i];
                double const dx = h(i + 1) - h(i);
                if (!(dx > 0.))
                    throw std::invalid_argument("Expected increasing logical coordinates");
                widths[axis - 1].push_back(dx);
                for (int q = 0; q < 2; ++q)
                    host(2 * i + q) = Line::evaluate(s, i, dx, Rule::point(q)[0]);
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
    }
    KOKKOS_FUNCTION StructuredComplex3D grid() const
    {
        return {m_nx, m_ny, m_nz, m_topology};
    }
    KOKKOS_FUNCTION int size() const
    {
        return (m_nx - 1) * (m_ny - 1) * (m_nz - 1) * Rule::size;
    }
    KOKKOS_FUNCTION Point point(int q) const
    {
        int const cell = q / Rule::size;
        int const i = cell % (m_nx - 1), j = cell / (m_nx - 1) % (m_ny - 1),
                  k = cell / ((m_nx - 1) * (m_ny - 1));
        return {i,
                j,
                k,
                grid(),
                {&m_lines[0](2 * i + q % 2),
                 &m_lines[1](2 * j + q / 2 % 2),
                 &m_lines[2](2 * k + q / 4 % 2)},
                m_maps.data() ? &m_maps(q) : nullptr};
    }
};
} // namespace sil::exterior
