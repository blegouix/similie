// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <memory>
#include <numbers>
#include <span>

#include <similie/basis_function/periodic_filter.hpp>

#include "periodic_mass.hpp"

namespace sil::feec {

/** Tensor-product FEEC Hodge factors on a uniform periodic cube.
 * The normalized masses G_k multiply the geometric stars. Consequently
 * delta_k = G_{k-1}^{-1} delta_geometric G_k. In d delta + delta d all
 * transverse factors cancel, leaving the same scalar symbol for every degree.
 * \important This operator and documentation is fully AI-generated.
 */
class PeriodicHodge
{
    std::unique_ptr<basis_function::detail::PeriodicFilter> m_filter;
    Kokkos::View<PeriodicMass*> m_mass;
    Kokkos::View<double*> m_laplacian;

public:
    PeriodicHodge() = default;
    PeriodicHodge(double h, std::span<PeriodicMass const> spectrum)
    {
        int const n = spectrum.size();
        if (n < 2 || !(h > 0.))
            throw std::invalid_argument("Invalid periodic mesh");
        if (std::all_of(spectrum.begin(), spectrum.end(), [](PeriodicMass m) {
                return m.nodal == 1. && m.edge == 1.;
            }))
            return;
        m_filter = std::make_unique<basis_function::detail::PeriodicFilter>(n);
        m_mass = Kokkos::View<PeriodicMass*>("periodic Gram", n);
        m_laplacian = Kokkos::View<double*>("periodic Hodge Laplacian", n);
        auto mass = Kokkos::create_mirror_view(m_mass);
        auto lap = Kokkos::create_mirror_view(m_laplacian);
        for (int i = 0; i < n; ++i) {
            double const angle = std::numbers::pi * (2. * std::min(i, n - i) / n);
            mass(i) = spectrum[i];
            double const difference = 2. * std::sin(angle / 2.) / h;
            lap(i) = difference * difference * mass(i).edge / mass(i).nodal;
        }
        Kokkos::deep_copy(m_mass, mass);
        Kokkos::deep_copy(m_laplacian, lap);
    }
    PeriodicMass symbol(std::size_t k) const
    {
        if (!m_filter)
            return {1., 1.};
        if (k >= m_mass.extent(0))
            throw std::out_of_range("Periodic mode outside spectrum");
        PeriodicMass value;
        Kokkos::deep_copy(value, Kokkos::subview(m_mass, k));
        return value;
    }
    explicit operator bool() const
    {
        return bool(m_filter);
    }
    template <class Index>
    void mass(double* data, bool inverse = false) const
    {
        if (!m_filter)
            return;
        auto const weights = m_mass;
        for (int c = 0; c < int(Index::mem_size()); ++c) {
            std::array<bool, 3> axes {};
            for (std::size_t axis : Index::mem_id_to_canonical_natural_ids(c))
                axes[axis] = true;
            double* const field = data + c;
            m_filter->apply(
                    field,
                    field,
                    Index::mem_size(),
                    KOKKOS_LAMBDA(std::array<int, 3> const& k) {
                        double factor = 1.;
                        for (int d = 0; d < 3; ++d) {
                            PeriodicMass const w = weights(k[d]);
                            factor *= axes[d] ? w.edge : w.nodal;
                        }
                        return inverse ? 1. / factor : factor;
                    });
        }
    }
    void positive_laplacian(double const* input, double* output) const
    {
        if (!m_filter)
            throw std::logic_error("The identity mass uses the geometric DEC Laplacian");
        auto const lap = m_laplacian;
        m_filter->apply(
                input,
                output,
                1,
                KOKKOS_LAMBDA(std::array<int, 3> const& k) {
                    return lap(k[0]) + lap(k[1]) + lap(k[2]);
                });
    }
};
} // namespace sil::feec
