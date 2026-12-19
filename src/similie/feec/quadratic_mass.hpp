// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <ddc/ddc.hpp>

#include <similie/basis_function/open_boundary.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

namespace sil::feec {

enum class MassQuadrature { Simpson, GaussLegendre };

/** Inverse consistent scalar mass along one uniform quadratic Lagrange axis.
 * \important This operator and documentation is fully AI-generated.
 * Adjacent elements share a vertex, so the Cholesky factor has just two
 * subdiagonals. Store each row as (diagonal, first, second subdiagonal).
 * The cell width cancels with the volume factor in the gradient Gram matrix.
 */
template <class Axis, class Space>
class QuadraticMassInverse
{
    Kokkos::View<double* [3], Space> m_factor;

public:
    QuadraticMassInverse() = default;

    explicit QuadraticMassInverse(ddc::DiscreteDomain<Axis> const& domain)
        : m_factor("quadratic mass factor", domain.size())
    {
        auto factor = Kokkos::create_mirror_view(m_factor);
        int const n = domain.size();
        if (n < 2)
            throw std::invalid_argument("A scalar mass matrix requires at least one cell");
        for (int first = 0; first < n - 1; first += 2) {
            // Match the linear last element when the cell count is odd.
            int const p = std::min(2, n - 1 - first);
            for (int i = 0; i <= p; ++i)
                for (int j = 0; j <= i; ++j)
                    factor(first + i, i - j) += exterior::quadrature(
                            exterior::GaussLegendreQuadrature<1, 3>(),
                            [&](std::array<double, 1> const& point, std::size_t) {
                                return basis_function::OpenBoundary::weight(i, p, p * point[0])
                                       * basis_function::OpenBoundary::weight(j, p, p * point[0]);
                            },
                            [&](auto const&, std::size_t) { return double(p); });
        }
        for (int i = 0; i < n; ++i)
            for (int j = std::max(0, i - 2); j <= i; ++j) {
                double value = factor(i, i - j);
                for (int k = std::max(0, i - 2); k < j; ++k)
                    value -= factor(i, i - k) * factor(j, j - k);
                factor(i, i - j) = i == j ? std::sqrt(value) : value / factor(j, 0);
            }
        Kokkos::deep_copy(m_factor, factor);
    }

    template <class Exec, class Field>
    void operator()(Exec const& exec, Field const& field) const
    {
        auto const factor = m_factor;
        int const n = factor.extent(0);
        if (n == 0 || field.domain().template extent<Axis>() != n)
            throw std::invalid_argument("Scalar field extent does not match the mass factor");
        ddc::DiscreteElement<Axis> const origin(field.domain().front());
        auto const lines = ddc::remove_dims_of<Axis>(field.domain());
        ddc::parallel_for_each(
                exec,
                lines,
                KOKKOS_LAMBDA(typename decltype(lines)::discrete_element_type line) {
                    auto const at = [&](int i) -> double& {
                        return field(line, origin + ddc::DiscreteVector<Axis>(i));
                    };
                    for (int i = 0; i < n; ++i) {
                        double value = at(i);
                        for (int d = 1; d <= 2 && d <= i; ++d)
                            value -= factor(i, d) * at(i - d);
                        at(i) = value / factor(i, 0);
                    }
                    for (int i = n - 1; i >= 0; --i) {
                        double value = at(i);
                        for (int d = 1; d <= 2 && i + d < n; ++d)
                            value -= factor(i + d, d) * at(i + d);
                        at(i) = value / factor(i, 0);
                    }
                });
    }
};
} // namespace sil::feec
