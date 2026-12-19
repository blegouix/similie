// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>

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
    Kokkos::View<basis_function::FourierWeight*, MemorySpace> m_kernels[3];
    GridTopology3D m_topology;
    std::array<bool, 3> m_periodic;
    int m_nx, m_ny, m_nz;
    int m_points;
    int m_column_capacity = 3;
    std::array<double, 4> m_nodes {}, m_weights {}, m_lower {};

    template <int N>
    void initialize_rule()
    {
        for (int q = 0; q < N; ++q) {
            m_nodes[q] = GaussLegendreQuadrature<1, N>::point(q)[0];
            m_weights[q] = GaussLegendreQuadrature<1, N>::weight(q);
        }
        // Each Gauss sample represents a subinterval of length w_q.
        // Shift every dual vertex by the same Gauss offset in its cell.
        // Average the part of this subinterval below the vertex over
        // all offsets. The rest belongs to the opposite dual edge.
        double left = 0.;
        for (int q = 0; q < N; ++q) {
            for (int r = 0; r < N; ++r)
                m_lower[q] += m_weights[r] * std::clamp((m_nodes[r] - left) / m_weights[q], 0., 1.);
            left += m_weights[q];
        }
    }

public:
    struct Point
    {
        int i, j, k;
        StructuredComplex3D grid;
        Line const* line[3];
        MapSample3D const* map;
        double reference_weight;
        std::array<double, 3> lower;
        KOKKOS_FUNCTION double weight() const
        {
            return line[0]->width * line[1]->width * line[2]->width * reference_weight
                   * (map ? map->determinant : 1.);
        }
    };
    template <class Coordinates>
    FormQuadrature3D(
            basis_function::TensorProductBasis<3> const& basis,
            Coordinates const& x,
            Coordinates const& y,
            Coordinates const& z,
            std::array<std::vector<bool>, 3> const& cuts = {},
            std::vector<MappedCell3D> const& geometry = {},
            GridTopology3D topology = GridTopology3D::Open,
            int points_per_axis = 0,
            std::array<bool, 3> periodic_axes = {})
        : m_topology(topology)
        , m_periodic(periodic_axes)
        , m_nx(x.extent(0))
        , m_ny(y.extent(0))
        , m_nz(z.extent(0))
        , m_points(points_per_axis == 0 ? basis.quadrature_points() : points_per_axis)
    {
        if (m_nx < 2 || m_ny < 2 || m_nz < 2)
            throw std::invalid_argument("Invalid form reconstruction degree or grid dimensions");
        if (grid().cylindrical() && m_periodic[0])
            throw std::invalid_argument("The collapsed radial axis cannot be periodic");
        if (topology != GridTopology3D::Open && (geometry.empty() || m_nz < 5))
            throw std::invalid_argument(
                    "Cylindrical reconstruction requires mapped cells and at least four sectors");
        // p+1 integrates products of degree-p polynomials on affine cells.
        // Keep at least two points to avoid a one-point curl-curl rule.
        switch (m_points) {
        case 2:
            initialize_rule<2>();
            break;
        case 3:
            initialize_rule<3>();
            break;
        case 4:
            initialize_rule<4>();
            break;
        default:
            throw std::invalid_argument("Expected 0 (automatic), 2, 3 or 4 Gauss points per axis");
        }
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
            bool const periodic = grid().periodic(axis);
            bool const fourier = basis.axes[axis] == basis_function::Reconstruction::Fourier;
            if (fourier && !periodic)
                throw std::invalid_argument("Fourier factors require a periodic logical axis");
            auto& kernel = m_kernels[axis];
            int const order = basis_function::degree(basis.axes[axis]);
            if (fourier) {
                double const step = (h(cells) - h(0)) / cells;
                for (int i = 0; i < cells; ++i)
                    if (!(step > 0.) || std::abs(h(i + 1) - h(i) - step) > 1.e-10 * step)
                        throw std::invalid_argument(
                                "Fourier factors require uniform logical spacing");
                // Material jumps change the constitutive law, never the period.
                auto const weights = basis_function::fourier_weights(
                        cells,
                        step,
                        {m_nodes.data(), static_cast<std::size_t>(m_points)});
                kernel = Kokkos::View<
                        basis_function::FourierWeight*,
                        MemorySpace>("Fourier cardinal weights", weights.size());
                auto mirror = Kokkos::create_mirror_view(kernel);
                std::copy(weights.begin(), weights.end(), mirror.data());
                Kokkos::deep_copy(kernel, mirror);
            }
            auto const spans = fourier    ? std::vector<basis_function::IndexedSpan> {}
                               : periodic ? basis_function::periodic_spans(cells, order, breaks)
                                          : basis_function::uniform_spans(cells, order, h, breaks);
            m_column_capacity *= fourier ? cells : order + 1;
            auto& lines = m_lines[axis++];
            lines = Kokkos::View<Line*, MemorySpace>("form basis", m_points * cells);
            auto host = Kokkos::create_mirror_view(lines);
            for (int i = 0; i < cells; ++i) {
                double const dx = h(i + 1) - h(i);
                if (!(dx > 0.))
                    throw std::invalid_argument("Expected increasing logical coordinates");
                widths[axis - 1].push_back(dx);
                for (int q = 0; q < m_points; ++q) {
                    Line& line = host(m_points * i + q);
                    if (fourier) {
                        line.first = i;
                        line.width = dx;
                        line.period = cells;
                        line.kernel = kernel.data() + q * cells;
                    } else
                        line = Line::evaluate(spans[i], i, dx, m_nodes[q]);
                }
            }
            Kokkos::deep_copy(lines, host);
        }
        if (!geometry.empty()) {
            if (geometry.size() != size() / points_per_cell())
                throw std::invalid_argument("Wrong mapped grid size");
            m_maps = decltype(m_maps)("map samples", size());
            auto host = Kokkos::create_mirror_view(m_maps);
            for (int q = 0; q < size(); ++q) {
                int const cell = q / points_per_cell();
                int const i = cell % (m_nx - 1), j = cell / (m_nx - 1) % (m_ny - 1),
                          k = cell / ((m_nx - 1) * (m_ny - 1));
                host(q) = geometry
                        [cell](reference_point(q), {widths[0][i], widths[1][j], widths[2][k]});
                if (!(host(q).determinant > 0.) || !std::isfinite(host(q).determinant))
                    throw std::invalid_argument("Inverted or singular mapped cell");
            }
            Kokkos::deep_copy(m_maps, host);
        }
    }
    int global_capacity() const
    {
        return global(0) || global(1) || global(2) ? m_column_capacity : 0;
    }
    bool global(int axis) const
    {
        return m_kernels[axis].extent(0) != 0;
    }
    KOKKOS_FUNCTION StructuredComplex3D grid() const
    {
        return {m_nx, m_ny, m_nz, m_topology, m_periodic};
    }
    KOKKOS_FUNCTION int points_per_axis() const
    {
        return m_points;
    }
    KOKKOS_FUNCTION int points_per_cell() const
    {
        return m_points * m_points * m_points;
    }
    KOKKOS_FUNCTION std::array<double, 3> reference_point(int q) const
    {
        return {m_nodes[q % m_points],
                m_nodes[q / m_points % m_points],
                m_nodes[q / (m_points * m_points) % m_points]};
    }
    KOKKOS_FUNCTION int size() const
    {
        return (m_nx - 1) * (m_ny - 1) * (m_nz - 1) * points_per_cell();
    }
    KOKKOS_FUNCTION Point point(int q) const
    {
        int const cell = q / points_per_cell();
        int const i = cell % (m_nx - 1), j = cell / (m_nx - 1) % (m_ny - 1),
                  k = cell / ((m_nx - 1) * (m_ny - 1));
        int const a = q % m_points, b = q / m_points % m_points,
                  c = q / (m_points * m_points) % m_points;
        return {i,
                j,
                k,
                grid(),
                {&m_lines[0](m_points * i + a),
                 &m_lines[1](m_points * j + b),
                 &m_lines[2](m_points * k + c)},
                m_maps.data() ? &m_maps(q) : nullptr,
                m_weights[a] * m_weights[b] * m_weights[c],
                {m_lower[a], m_lower[b], m_lower[c]}};
    }
};
} // namespace sil::exterior
