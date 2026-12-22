// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>

#include <similie/exterior/structured_complex.hpp>

#include <Kokkos_Core.hpp>

namespace sil::exterior {

// Row-relative storage for bilinear products of structured edge stencils.
// A global line spans its period. Local support may also cover a short
// period, in which case opposite offsets share one canonical slot.
class EdgeStencilLayout
{
    StructuredComplex3D m_grid;
    std::array<int, 3> m_extent, m_radius, m_width;

public:
    template <class Rule>
    explicit EdgeStencilLayout(Rule const& rule)
        : m_grid(rule.grid())
        , m_extent {m_grid.nx, m_grid.ny, m_grid.nz}
    {
        for (int d = 0; d < 3; ++d) {
            m_radius[d] = rule.support_nodes(d) - 1;
            m_width[d] = 2 * m_radius[d] + 1;
            if (m_grid.periodic(d))
                m_width[d] = std::min(m_width[d], m_extent[d] - 1);
        }
    }

    int size() const
    {
        return 3 * m_width[0] * m_width[1] * m_width[2];
    }

    KOKKOS_FUNCTION int slot(int row, int col) const
    {
        int result = col % 3, stride = 3;
        row /= 3;
        col /= 3;
        for (int d = 0; d < 3; ++d) {
            int const delta = col % m_extent[d] - row % m_extent[d];
            int const offset = m_grid.canonical_index(d, delta + m_radius[d]);
            KOKKOS_ASSERT(offset >= 0 && offset < m_width[d]);
            result += stride * offset;
            stride *= m_width[d];
            row /= m_extent[d];
            col /= m_extent[d];
        }
        return result;
    }

    int column(int row, int slot) const
    {
        // Inactive rows, including seam duplicates, contain only identity.
        if (!m_grid.active<1>(row))
            return row;
        int result = slot % 3, stride = 3;
        row /= 3;
        slot /= 3;
        for (int d = 0; d < 3; ++d) {
            int const delta = slot % m_width[d] - m_radius[d];
            result += stride * m_grid.canonical_index(d, row % m_extent[d] + delta);
            stride *= m_extent[d];
            row /= m_extent[d];
            slot /= m_width[d];
        }
        return result;
    }
};

// Stage a reconstruction composed with an incidence operator. Combine
// coincident columns before forming a diagonal or a bilinear product.
template <class MemorySpace, class Weights, int MaxColumns = Weights::max_columns>
class QuadratureStencil
{
    using Field = typename Weights::Field;

public:
    struct Entry
    {
        int row;
        Field weight;
    };

private:
    Kokkos::View<Entry**, Kokkos::LayoutLeft, MemorySpace> m_entries;
    Kokkos::View<int*, MemorySpace> m_counts;
    int m_begin = 0;

    template <class Point, class Incidence, class Lookup>
    KOKKOS_FUNCTION static void accumulate(
            Point const& point,
            Incidence const& incidence,
            Lookup const& lookup)
    {
        Weights::for_each_weight(point, [&](int row, Field const& weight) {
            incidence.for_each(row, [&](int col, double sign) {
                Entry& entry = lookup(col);
                for (std::size_t d = 0; d < weight.size(); ++d)
                    entry.weight[d] += sign * weight[d];
            });
        });
    }

    template <class Point, class Incidence, class Action>
    KOKKOS_FUNCTION static void compose(
            Point const& point,
            Incidence const& incidence,
            Action const& action)
    {
        Entry local[MaxColumns] {};
        int count = 0;
        accumulate(point, incidence, [&](int col) -> Entry& {
            int n = 0;
            while (n < count && local[n].row != col)
                ++n;
            if (n == count) {
                KOKKOS_ASSERT(n < MaxColumns);
                local[n] = {col, {}};
                ++count;
            }
            return local[n];
        });
        for (int n = 0; n < count; ++n)
            action(local[n]);
    }

public:
    template <class Quadrature, class Incidence>
    void build(Quadrature const& quadrature, Incidence const& incidence)
    {
        build(quadrature, incidence, quadrature.column_capacity());
    }

    template <class Quadrature, class Incidence>
    void build(Quadrature const& quadrature, Incidence const& incidence, int capacity)
    {
        if (cached() || quadrature.global_capacity())
            return;
        m_counts = decltype(m_counts)("stencil counts", quadrature.size());
        m_entries = decltype(m_entries)(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "quadrature stencils"),
                quadrature.size(),
                capacity);
        auto const self = *this;
        Kokkos::parallel_for(
                "stage reconstruction and incidence",
                Kokkos::RangePolicy<typename MemorySpace::execution_space>(0, quadrature.size()),
                KOKKOS_LAMBDA(int q) {
                    int count = 0;
                    compose(quadrature.point(q), incidence, [&](Entry const& e) {
                        KOKKOS_ASSERT(count < capacity);
                        self.m_entries(q, count++) = e;
                    });
                    self.m_counts(q) = count;
                });
    }
    template <class Quadrature, class Incidence, class Action>
    void for_each_batch(
            Quadrature const& quadrature,
            Incidence const& incidence,
            Action const& action) const
    {
        int const capacity = quadrature.global_capacity();
        if (!capacity) {
            action(*this, 0, quadrature.size());
            return;
        }
        // Keep the temporary column map and weights within 128 MiB.
        int const batch
                = std::max(1, int((128u << 20) / (capacity * (sizeof(Entry) + sizeof(int)))));
        for (int begin = 0; begin < quadrature.size(); begin += batch) {
            int const length = std::min(batch, quadrature.size() - begin);
            QuadratureStencil stencil;
            stencil.build_batch(quadrature, incidence, begin, length, capacity);
            action(stencil, begin, length);
        }
    }

    // A nonlocal factor can couple every plane of the grid. Compose in
    // bounded batches and use a direct column index instead of a fixed
    // thread-local list. Each thread owns one quadrature point.
    template <class Quadrature, class Incidence>
    void build_batch(
            Quadrature const& quadrature,
            Incidence const& incidence,
            int begin,
            int length,
            int capacity)
    {
        m_begin = begin;
        m_counts = decltype(m_counts)("batch counts", length);
        m_entries = decltype(m_entries)(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "batch stencils"),
                length,
                capacity);
        Kokkos::View<int**, Kokkos::LayoutLeft, MemorySpace>
                indices("column positions", length, capacity);
        auto const self = *this;
        Kokkos::parallel_for(
                "stage global basis",
                Kokkos::RangePolicy<typename MemorySpace::execution_space>(0, length),
                KOKKOS_LAMBDA(int q) {
                    auto const point = quadrature.point(begin + q);
                    int count = 0;
                    accumulate(point, incidence, [&](int col) -> Entry& {
                        int const slot = Weights::column_slot(point, col);
                        KOKKOS_ASSERT(slot >= 0 && slot < capacity);
                        int& index = indices(q, slot);
                        if (!index) {
                            self.m_entries(q, count) = {col, {}};
                            index = ++count;
                        }
                        Entry& e = self.m_entries(q, index - 1);
                        KOKKOS_ASSERT(e.row == col);
                        return e;
                    });
                    self.m_counts(q) = count;
                });
    }
    KOKKOS_FUNCTION bool cached() const
    {
        return m_counts.extent(0) != 0;
    }
    KOKKOS_FUNCTION int capacity() const
    {
        return m_entries.extent(1);
    }
    KOKKOS_FUNCTION int count(int q) const
    {
        return m_counts(q - m_begin);
    }
    KOKKOS_FUNCTION Entry const& entry(int q, int n) const
    {
        return m_entries(q - m_begin, n);
    }

    template <class Quadrature, class Incidence, class Action>
    KOKKOS_FUNCTION void for_each(
            int q,
            Quadrature const& quadrature,
            Incidence const& incidence,
            Action const& action) const
    {
        if (cached()) {
            for (int n = 0; n < count(q); ++n)
                action(entry(q, n));
        } else
            compose(quadrature.point(q), incidence, action);
    }
};
} // namespace sil::exterior
