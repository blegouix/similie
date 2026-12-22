// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <similie/basis_function/form_basis.hpp>
#include <similie/exterior/reduction_and_reconstruction/mapped_cell.hpp>
#include <similie/exterior/structured_complex.hpp>

#include "quadrature.hpp"

namespace sil::exterior {
namespace detail {
// Axis zero varies fastest. FormQuadrature groups samples by axis, while
// mapped cells keep all samples of a cell together for material lookups.
template <int Dimension, class MemorySpace>
struct FormQuadratureTable
{
    TensorProductComplex<Dimension> grid {};
    std::array<basis_function::FormBasisTable<MemorySpace>, Dimension> lines;
    std::array<int, Dimension> counts {};
    int size = 1;
    int points_per_cell = 1;

    template <class Coordinates>
    void tabulate(
            int axis,
            basis_function::Reconstruction method,
            Coordinates const& coordinates,
            std::span<double const> offsets,
            std::vector<bool> const& cuts = {})
    {
        int const cells = coordinates.extent_int(0) - 1;
        if (cells < 1 || offsets.empty()
            || offsets.size() > std::numeric_limits<int>::max() / size / cells)
            throw std::invalid_argument("Invalid form quadrature size");
        grid.cells[axis] = cells;
        counts[axis] = offsets.size();
        size *= cells * counts[axis];
        points_per_cell *= counts[axis];
        lines[axis] = basis_function::FormBasisTable<
                MemorySpace>(method, coordinates, grid.periodic[axis], offsets, cuts);
    }

    struct Location
    {
        std::array<int, Dimension> cell;
        std::array<int, Dimension> sample;
    };

    KOKKOS_FUNCTION Location locate(int index, bool cell_major) const
    {
        Location result;
        int cell = cell_major ? index / points_per_cell : 0;
        for (int d = 0; d < Dimension; ++d) {
            result.sample[d] = index % counts[d];
            index /= counts[d];
            int& remaining = cell_major ? cell : index;
            result.cell[d] = remaining % grid.cells[d];
            remaining /= grid.cells[d];
        }
        return result;
    }
};
} // namespace detail

/** Tensor product of independent line integration rules. Logical coordinates
 * include both ends, including the duplicate endpoint of a periodic line.
 * The mapping supplies its metric at (cell, reference coordinates).
 * \important This operator and documentation is fully AI-generated.
 */
template <int Dimension, class MemorySpace>
class FormQuadrature
{
    detail::FormQuadratureTable<Dimension, MemorySpace> m_table;
    std::array<Kokkos::View<double* [2], MemorySpace>, Dimension> m_rules;
    int m_fixed_axes = 0;

    FormQuadrature() = default;

    // Integrate the two halves separately so each contribution belongs
    // to a single dual cell, even for quadrature with endpoint samples.
    template <QuadratureConcept Rule>
    struct Bisected
    {
        Rule rule;
        static constexpr std::size_t size = 2 * Rule::size;
        std::array<double, 1> point(std::size_t q) const
        {
            std::array<double, 1> result {};
            result[0] = .5 * (q / Rule::size + rule.point(q % Rule::size)[0]);
            return result;
        }
        double weight(std::size_t q) const
        {
            return .5 * rule.weight(q % Rule::size);
        }
    };

    template <class Coordinates, QuadratureConcept Rule>
    void tabulate(
            int axis,
            basis_function::Reconstruction method,
            Coordinates const& coordinates,
            Rule const& rule)
    {
        static_assert(std::tuple_size_v<decltype(rule.point(0))> == 1);
        std::array<double, Rule::size> offsets;
        Kokkos::View<double* [2], MemorySpace> samples("line quadrature", Rule::size);
        auto host = Kokkos::create_mirror_view(samples);
        for (std::size_t q = 0; q < Rule::size; ++q) {
            offsets[q] = host(q, 0) = rule.point(q)[0];
            host(q, 1) = rule.weight(q);
        }
        Kokkos::deep_copy(samples, host);
        m_rules[axis] = samples;
        m_table.tabulate(axis, method, coordinates, offsets);
    }

public:
    struct Point
    {
        std::array<int, Dimension> cell;
        std::array<double, Dimension> coordinates;
        std::array<basis_function::FormBasisLine const*, Dimension> line;
        double measure = 1.;
        int upper_half = 0;
        KOKKOS_FUNCTION double weight() const
        {
            return measure;
        }
    };

    template <class Coordinates, QuadratureConcept... Rules>
    FormQuadrature(
            basis_function::TensorProductBasis<Dimension> const& basis,
            std::array<Coordinates, Dimension> const& coordinates,
            std::array<bool, Dimension> const& periodic,
            Rules const&... rules)
    {
        m_table.grid.periodic = periodic;
        static_assert(sizeof...(Rules) == Dimension);
        int d = 0;
        auto const add_axis = [&]<class Rule>(Rule const& rule) {
            // Integrate each side of the discontinuous nodal trace.
            if (basis.axes[d] == basis_function::Reconstruction::Constant)
                tabulate(d, basis.axes[d], coordinates[d], Bisected<Rule> {rule});
            else
                tabulate(d, basis.axes[d], coordinates[d], rule);
            ++d;
        };
        (add_axis(rules), ...);
    }
    template <class Coordinates, QuadratureConcept Rule>
    static FormQuadrature dual(
            basis_function::TensorProductBasis<Dimension> const& basis,
            std::array<Coordinates, Dimension> const& coordinates,
            std::array<bool, Dimension> const& periodic,
            int fixed_axes,
            Rule const& rule)
    {
        FormQuadrature result;
        result.m_table.grid.periodic = periodic;
        result.m_fixed_axes = fixed_axes;
        for (int d = 0; d < Dimension; ++d) {
            if (fixed_axes & (1 << d))
                result.tabulate(d, basis.axes[d], coordinates[d], GaussLegendreQuadrature<1, 1> {});
            else
                result.tabulate(d, basis.axes[d], coordinates[d], Bisected<Rule> {rule});
        }
        return result;
    }

    KOKKOS_FUNCTION TensorProductComplex<Dimension> grid() const
    {
        return m_table.grid;
    }
    KOKKOS_FUNCTION int size() const
    {
        return m_table.size;
    }
    KOKKOS_FUNCTION Point point(int index) const
    {
        Point result {};
        auto const location = m_table.locate(index, false);
        result.cell = location.cell;
        for (int d = 0; d < Dimension; ++d) {
            int const q = location.sample[d];
            result.coordinates[d] = m_rules[d](q, 0);
            result.line[d] = &m_table.lines[d](result.cell[d], q);
            if (!(m_fixed_axes & (1 << d))) {
                result.measure *= result.line[d]->width * m_rules[d](q, 1);
                if (2 * q >= m_table.counts[d])
                    result.upper_half |= 1 << d;
            }
        }
        return result;
    }
};

template <class MemorySpace>
class FormQuadrature3D
{
    using Line = basis_function::FormBasisLine;
    detail::FormQuadratureTable<3, MemorySpace> m_table;
    Kokkos::View<MapSample3D*, MemorySpace> m_maps;
    StructuredComplex3D m_grid;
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
        : m_grid {x.extent_int(0), y.extent_int(0), z.extent_int(0), topology, periodic_axes}
        , m_points(points_per_axis == 0 ? basis.quadrature_points() : points_per_axis)
    {
        if (m_grid.nx < 2 || m_grid.ny < 2 || m_grid.nz < 2)
            throw std::invalid_argument("Invalid form reconstruction degree or grid dimensions");
        if (grid().cylindrical() && periodic_axes[0])
            throw std::invalid_argument("The collapsed radial axis cannot be periodic");
        if (topology != GridTopology3D::Open && (geometry.empty() || m_grid.nz < 5))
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
        TensorProductComplex<3> support {};
        int axis = 0;
        for (auto const& coords : {x, y, z}) {
            int const cells = coords.extent_int(0) - 1;
            if (!cuts[axis].empty() && cuts[axis].size() != static_cast<std::size_t>(cells))
                throw std::invalid_argument("Wrong number of material cuts");
            auto breaks = cuts[axis];
            if (axis == 0 && topology != GridTopology3D::Open && cells > 1) {
                breaks.resize(cells);
                breaks[1] = true;
            }
            m_table.grid.periodic[axis] = grid().periodic(axis);
            m_table.tabulate(
                    axis,
                    // The lowest-order structured element uses constant
                    // longitudinal edges and linear transverse traces.
                    basis.axes[axis] == basis_function::Reconstruction::Constant
                            ? basis_function::Reconstruction::Lagrange1
                            : basis.axes[axis],
                    coords,
                    {m_nodes.data(), static_cast<std::size_t>(m_points)},
                    breaks);
            int const nodes = m_table.lines[axis].max_nodes();
            support.cells[axis] = nodes - 1;
            m_column_capacity *= nodes;
            if (!geometry.empty()) {
                auto const h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), coords);
                for (int i = 0; i < cells; ++i)
                    widths[axis].push_back(h(i + 1) - h(i));
            }
            ++axis;
        }
        // Local stencils store only edges in the support. Batched global
        // assembly also addresses every component of each nodal slot.
        if (!global(0) && !global(1) && !global(2))
            m_column_capacity = support.space<1>().size();
        if (!geometry.empty()) {
            if (geometry.size() != size() / points_per_cell())
                throw std::invalid_argument("Wrong mapped grid size");
            m_maps = decltype(m_maps)("map samples", size());
            auto host = Kokkos::create_mirror_view(m_maps);
            for (int q = 0; q < size(); ++q) {
                int const cell = q / points_per_cell();
                auto const index = m_table.locate(q, true).cell;
                host(q) = geometry
                        [cell](reference_point(q),
                               {widths[0][index[0]], widths[1][index[1]], widths[2][index[2]]});
                if (!(host(q).determinant > 0.) || !std::isfinite(host(q).determinant))
                    throw std::invalid_argument("Inverted or singular mapped cell");
            }
            Kokkos::deep_copy(m_maps, host);
        }
    }
    int support_nodes(int axis) const
    {
        return m_table.lines[axis].max_nodes();
    }
    int column_capacity() const
    {
        return m_column_capacity;
    }
    int global_capacity() const
    {
        return global(0) || global(1) || global(2) ? m_column_capacity : 0;
    }
    bool global(int axis) const
    {
        return m_table.lines[axis].global();
    }
    KOKKOS_FUNCTION StructuredComplex3D grid() const
    {
        return m_grid;
    }
    KOKKOS_FUNCTION int points_per_axis() const
    {
        return m_points;
    }
    KOKKOS_FUNCTION int points_per_cell() const
    {
        return m_table.points_per_cell;
    }
    KOKKOS_FUNCTION std::array<double, 3> reference_point(int q) const
    {
        auto const sample = m_table.locate(q, true).sample;
        return {m_nodes[sample[0]], m_nodes[sample[1]], m_nodes[sample[2]]};
    }
    KOKKOS_FUNCTION int size() const
    {
        return m_table.size;
    }
    KOKKOS_FUNCTION Point point(int q) const
    {
        auto const location = m_table.locate(q, true);
        auto const& [i, j, k] = location.cell;
        auto const& [a, b, c] = location.sample;
        return {i,
                j,
                k,
                grid(),
                {&m_table.lines[0](i, a), &m_table.lines[1](j, b), &m_table.lines[2](k, c)},
                m_maps.data() ? &m_maps(q) : nullptr,
                m_weights[a] * m_weights[b] * m_weights[c],
                {m_lower[a], m_lower[b], m_lower[c]}};
    }
};
} // namespace sil::exterior
