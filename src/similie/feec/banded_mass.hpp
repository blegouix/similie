// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <ddc/ddc.hpp>

namespace sil::feec {

/** Inverse of a positive definite banded mass along one tensor-product axis.
 * Store M(i,j) at (i,i-j) for j <= i. Each optional column of C represents
 * a homogeneous constraint C^T u = 0 on the coefficients. For M = L L^T,
 * orthonormalize L^-1 C into Q once, then apply L^-T (I - Q Q^T) L^-1
 * independently on each line. No boundary or basis information is needed.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Space>
class BandedMassInverse
{
    Kokkos::View<double**, Space> m_lower, m_columns;

public:
    using Matrix = Kokkos::
            View<double**, typename Kokkos::View<double**, Space>::array_layout, Kokkos::HostSpace>;

    BandedMassInverse() = default;

    // Factor the host assembly buffers in place before transferring them.
    explicit BandedMassInverse(Matrix const& lower, Matrix const& columns = {})
    {
        int const n = lower.extent_int(0), width = lower.extent_int(1) - 1;
        int const count = columns.extent_int(1);
        if (!n || width < 0 || count > n || (count && columns.extent_int(0) != n))
            throw std::invalid_argument("Invalid banded mass dimensions");
        for (int i = 0; i < n; ++i)
            for (int j = std::max(0, i - width); j <= i; ++j) {
                double entry = lower(i, i - j);
                for (int k = std::max(0, i - width); k < j; ++k)
                    entry -= lower(i, i - k) * lower(j, j - k);
                if (i == j && !(entry > 0.))
                    throw std::invalid_argument("Mass matrix is not positive definite");
                lower(i, i - j) = i == j ? std::sqrt(entry) : entry / lower(j, 0);
            }
        for (int c = 0; c < count; ++c) {
            for (int i = 0; i < n; ++i) {
                for (int d = 1; d <= width && d <= i; ++d)
                    columns(i, c) -= lower(i, d) * columns(i - d, c);
                columns(i, c) /= lower(i, 0);
            }
            double initial = 0.;
            for (int i = 0; i < n; ++i)
                initial += columns(i, c) * columns(i, c);
            for (int j = 0; j < c; ++j) {
                double dot = 0.;
                for (int i = 0; i < n; ++i)
                    dot += columns(i, j) * columns(i, c);
                for (int i = 0; i < n; ++i)
                    columns(i, c) -= dot * columns(i, j);
            }
            double norm = 0.;
            for (int i = 0; i < n; ++i)
                norm += columns(i, c) * columns(i, c);
            double const tolerance = n * std::numeric_limits<double>::epsilon();
            if (!(norm > tolerance * tolerance * initial))
                throw std::invalid_argument("Dependent mass constraints");
            for (int i = 0; i < n; ++i)
                columns(i, c) /= std::sqrt(norm);
        }
        m_lower = Kokkos::create_mirror_view_and_copy(Space(), lower);
        if (count)
            m_columns = Kokkos::create_mirror_view_and_copy(Space(), columns);
    }

    template <class Axis, int Width, int Count = 0, class Exec, class Field>
    void solve(Exec const& exec, Field const& field) const
    {
        static_assert(Width >= 0 && Count >= 0);
        auto const lower = m_lower, columns = m_columns;
        int const n = lower.extent_int(0);
        if (!n || field.domain().template extent<Axis>() != n || lower.extent_int(1) != Width + 1
            || columns.extent_int(1) != Count)
            throw std::invalid_argument("Incompatible banded mass solve");
        ddc::DiscreteElement<Axis> const origin(field.domain().front());
        auto const lines = ddc::remove_dims_of<Axis>(field.domain());
        ddc::parallel_for_each(
                "banded mass solve",
                exec,
                lines,
                KOKKOS_LAMBDA(typename decltype(lines)::discrete_element_type line) {
                    auto const at = [&](int i) -> double& {
                        return field(line, origin + ddc::DiscreteVector<Axis>(i));
                    };
                    std::array<double, Count> projection {};
                    for (int i = 0; i < n; ++i) {
                        double value = at(i);
                        for (int d = 1; d <= Width && d <= i; ++d)
                            value -= lower(i, d) * at(i - d);
                        at(i) = value / lower(i, 0);
                        for (int c = 0; c < Count; ++c)
                            projection[c] += at(i) * columns(i, c);
                    }
                    for (int i = n - 1; i >= 0; --i) {
                        double value = at(i);
                        for (int c = 0; c < Count; ++c)
                            value -= projection[c] * columns(i, c);
                        for (int d = 1; d <= Width && i + d < n; ++d)
                            value -= lower(i + d, d) * at(i + d);
                        at(i) = value / lower(i, 0);
                    }
                });
    }
};
} // namespace sil::feec
