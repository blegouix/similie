// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <ddc/ddc.hpp>

#include <similie/basis_function/open_boundary.hpp>

namespace sil::feec {

// Solve the scalar Gram system on the image of the Greville builder.
// For M = L L^T and boundary constraints C c = 0, the constrained inverse
// is L^-T P L^-1, with P projecting off the columns of L^-1 C^T.
template <class Space>
class SplineMassInverse
{
    Kokkos::View<double**, Space> m_lower;
    Kokkos::View<double**, Space> m_constraints;

public:
    SplineMassInverse() = default;

    template <class Basis, class Bands>
    SplineMassInverse(ddc::DiscreteDomain<Basis> const& domain, Bands const& bands)
    {
        constexpr int p = Basis::degree();
        static_assert(p == 1 || p == 3);
        int const n = domain.size();
        m_lower = decltype(m_lower)("spline mass Cholesky", n, p + 1);
        auto lower = Kokkos::create_mirror_view(m_lower);
        auto const mass = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bands);
        for (int i = 0; i < n; ++i)
            for (int j = std::max(0, i - p); j <= i; ++j) {
                double entry = mass(i, p + j - i, 0);
                for (int k = std::max(0, i - p); k < j; ++k)
                    entry -= lower(i, i - k) * lower(j, j - k);
                if (i == j && !(entry > 0.))
                    throw std::invalid_argument("Singular spline mass");
                lower(i, i - j) = i == j ? std::sqrt(entry) : entry / lower(j, 0);
            }
        Kokkos::deep_copy(m_lower, lower);
        if constexpr (p == 3) {
            if (n < 6)
                throw std::invalid_argument("Cubic Greville closure needs four samples");
            m_constraints = decltype(m_constraints)("Greville boundary constraints", n, 2);
            auto columns = Kokkos::create_mirror_view(m_constraints);
            auto const& basis = ddc::discrete_space<Basis>();
            for (int side = 0; side < 2; ++side) {
                // The two extra Greville values must match the one-sided
                // interpolants of the first and last four physical samples.
                auto add = [&](double t, double weight) {
                    std::array<double, 4> values;
                    int const first
                            = basis.eval_basis(
                                           Kokkos::mdspan<double, Kokkos::extents<std::size_t, 4>>(
                                                   values.data()),
                                           ddc::Coordinate<
                                                   typename Basis::continuous_dimension_type>(
                                                   side ? n - 3 - t : t))
                                      .uid();
                    for (int j = 0; j < 4; ++j)
                        columns(first + j, side) += weight * values[j];
                };
                add(1. / 3., 1.);
                for (int j = 0; j < 4; ++j)
                    add(j, -basis_function::OpenBoundary::weight(j, 3, 1. / 3.));
                for (int i = 0; i < n; ++i) {
                    for (int d = 1; d <= p && d <= i; ++d)
                        columns(i, side) -= lower(i, d) * columns(i - d, side);
                    columns(i, side) /= lower(i, 0);
                }
                if (side) {
                    double dot = 0.;
                    for (int i = 0; i < n; ++i)
                        dot += columns(i, 0) * columns(i, 1);
                    for (int i = 0; i < n; ++i)
                        columns(i, 1) -= dot * columns(i, 0);
                }
                double norm = 0.;
                for (int i = 0; i < n; ++i)
                    norm += columns(i, side) * columns(i, side);
                if (!(norm > 0.))
                    throw std::invalid_argument("Dependent Greville constraints");
                for (int i = 0; i < n; ++i)
                    columns(i, side) /= std::sqrt(norm);
            }
            Kokkos::deep_copy(m_constraints, columns);
        }
    }

    template <class Basis, class Exec, class Field>
    void solve(Exec const& exec, Field const& field) const
    {
        auto const lower = m_lower, columns = m_constraints;
        int const n = lower.extent_int(0);
        constexpr int p = Basis::degree();
        auto const lines = ddc::remove_dims_of<Basis>(field.domain());
        ddc::parallel_for_each(
                "consistent spline mass",
                exec,
                lines,
                KOKKOS_LAMBDA(typename decltype(lines)::discrete_element_type line) {
                    static_cast<void>(columns);
                    auto at = [&](int i) -> double& {
                        return field(line, ddc::DiscreteElement<Basis>(i));
                    };
                    double left = 0., right = 0.;
                    for (int i = 0; i < n; ++i) {
                        double value = at(i);
                        for (int d = 1; d <= p && d <= i; ++d)
                            value -= lower(i, d) * at(i - d);
                        at(i) = value / lower(i, 0);
                        if constexpr (p == 3) {
                            left += at(i) * columns(i, 0);
                            right += at(i) * columns(i, 1);
                        }
                    }
                    for (int i = n - 1; i >= 0; --i) {
                        double value = at(i);
                        if constexpr (p == 3)
                            value -= left * columns(i, 0) + right * columns(i, 1);
                        for (int d = 1; d <= p && i + d < n; ++d)
                            value -= lower(i + d, d) * at(i + d);
                        at(i) = value / lower(i, 0);
                    }
                });
    }
};
} // namespace sil::feec
