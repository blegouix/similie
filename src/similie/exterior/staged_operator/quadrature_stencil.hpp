// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <Kokkos_Core.hpp>

namespace sil::exterior {

// Stage a reconstruction composed with an incidence operator. Combine
// coincident columns before forming a diagonal or a bilinear product.
template <class MemorySpace, class Weights, int MaxColumns>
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

    template <class Point, class Incidence, class Action>
    KOKKOS_FUNCTION static void compose(
            Point const& point,
            Incidence const& incidence,
            Action const& action)
    {
        Entry local[MaxColumns];
        int count = 0;
        Weights::for_each_weight(point, [&](int row, Field const& weight) {
            incidence.for_each(row, [&](int col, double sign) {
                int n = 0;
                while (n < count && local[n].row != col)
                    ++n;
                if (n == count) {
                    KOKKOS_ASSERT(n < MaxColumns);
                    local[n] = {col, {}};
                    ++count;
                }
                for (int d = 0; d < Weights::dimension; ++d)
                    local[n].weight[d] += sign * weight[d];
            });
        });
        for (int n = 0; n < count; ++n)
            action(local[n]);
    }

public:
    template <class Quadrature, class Incidence>
    void build(Quadrature const& quadrature, Incidence const& incidence, int capacity)
    {
        if (cached())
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
        return m_counts(q);
    }
    KOKKOS_FUNCTION Entry const& entry(int q, int n) const
    {
        return m_entries(q, n);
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
