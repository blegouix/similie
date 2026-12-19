// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/discrete_hodge_star/periodic_mapping.hpp>

#include "periodic_form_transfer.hpp"

namespace sil::exterior {

/** Conservative differentiation of symmetric two-point fluxes on a mapped
 * periodic mesh. For x = xi + u the area vector for physical direction i is
 * e_i + e_i div u - d_i u + curl(u_j grad u_k - u_k grad u_j)/2 (cyclic).
 * Only the periodic displacement is differentiated. Since the logical
 * derivatives commute, every such column has zero discrete divergence.
 * Arithmetic averaging gives both ends of each flux pair the same area.
 * The volume is the scalar Hodge row sum in reference-cell units.
 * \important This operator and documentation is fully AI-generated.
 */
class MappedVertexDerivative
{
    PeriodicVertexDerivative m_derivative;
    Kokkos::View<double* [3][3]> m_area;
    Kokkos::View<double*> m_volume;

public:
    MappedVertexDerivative(
            PeriodicVertexDerivative const& derivative,
            PeriodicMapping const& map,
            Kokkos::View<double*> const& volume)
        : m_derivative(derivative)
        , m_volume(volume)
    {
        if (!map.displacement.data())
            return;
        int const cells = map.n * map.n * map.n;
        if (volume.extent_int(0) != cells)
            throw std::invalid_argument("Invalid mapped volume extent");
        m_area = decltype(m_area)("contravariant areas", cells);
        initialize(derivative, map, cells);
    }

    // CUDA extended lambdas require an addressable enclosing function.
    void initialize(
            PeriodicVertexDerivative const& derivative,
            PeriodicMapping const& map,
            int cells)
    {
        auto const area = m_area;
        auto const u = map.displacement;
        decltype(m_area) const potential("metric potentials", cells);
        Kokkos::parallel_for(
                "periodic metric potentials",
                cells,
                KOKKOS_LAMBDA(int p) {
                    double du[3][3] {};
                    for (int a = 0; a < 3; ++a)
                        derivative.pairs(p, a, [&](int l, int r, double w) {
                            for (int i = 0; i < 3; ++i)
                                du[i][a] += .5 * w * (u(r, i) - u(l, i));
                        });
                    double const trace = du[0][0] + du[1][1] + du[2][2];
                    for (int i = 0; i < 3; ++i) {
                        int const j = (i + 1) % 3, k = (i + 2) % 3;
                        for (int a = 0; a < 3; ++a) {
                            area(p, a, i) = (a == i ? 1. + trace : 0.) - du[a][i];
                            potential(p, a, i) = .5 * (u(p, j) * du[k][a] - u(p, k) * du[j][a]);
                        }
                    }
                });
        Kokkos::parallel_for(
                "periodic metric curl",
                cells,
                KOKKOS_LAMBDA(int p) {
                    for (int a = 0; a < 3; ++a) {
                        int const b = (a + 1) % 3, c = (a + 2) % 3;
                        derivative.pairs(p, a, [&](int l, int r, double w) {
                            for (int i = 0; i < 3; ++i) {
                                area(p, c, i) += .5 * w * (potential(r, b, i) - potential(l, b, i));
                                area(p, b, i) -= .5 * w * (potential(r, c, i) - potential(l, c, i));
                            }
                        });
                    }
                });
    }

    template <class Action>
    KOKKOS_FUNCTION void pairs(int p, int i, Action const& action) const
    {
        if (!m_area.data()) {
            m_derivative.pairs(p, i, action);
            return;
        }
        // Split each pair at its centre. The extra centre flux cancels
        // by the discrete metric identity, also for a constant state.
        for (int a = 0; a < 3; ++a)
            m_derivative.pairs(p, a, [&](int l, int r, double w) {
                double const factor = .5 * w / m_volume(p);
                action(l, p, factor * (m_area(p, a, i) + m_area(l, a, i)));
                action(p, r, factor * (m_area(p, a, i) + m_area(r, a, i)));
            });
    }
};
} // namespace sil::exterior
