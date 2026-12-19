// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <memory>
#include <numbers>
#include <span>

#include <similie/basis_function/periodic_filter.hpp>
#include <similie/basis_function/periodic_stencil.hpp>

#include "periodic_hodge_symbol.hpp"

namespace sil::exterior {

/** Tensor-product Hodge factors on a uniform periodic cube.
 * The normalized factors G_k multiply the geometric stars. Consequently
 * delta_k = G_{k-1}^{-1} delta_geometric G_k. In d delta + delta d all
 * transverse factors cancel, leaving the same scalar symbol for every degree.
 * \important This operator and documentation is fully AI-generated.
 */
class PeriodicHodge
{
    struct Spatial
    {
        int n;
        double scale;
        PeriodicHodgeRows rows;
        Kokkos::View<double*> buffer;
        basis_function::detail::PeriodicStencil nodal, edge, inverse_nodal, inverse_edge, lap;

        Spatial(double h, int size, PeriodicHodgeRows const& r)
            : n(size)
            , scale(1. / (h * h))
            , rows(r)
            , buffer("Hodge workspace", n * n * n)
            , nodal(n, r.nodal, r.collocation)
            , edge(n, r.edge, r.collocation)
            , inverse_nodal(n, r.collocation, r.nodal)
            , inverse_edge(n, r.collocation, r.edge)
            , lap(n, r.edge, r.nodal, true)
        {
        }
    };
    std::unique_ptr<Spatial> m_spatial;
    std::unique_ptr<basis_function::detail::PeriodicFilter> m_filter;
    Kokkos::View<PeriodicHodgeSymbol*> m_mass;
    Kokkos::View<double*> m_laplacian;

public:
    PeriodicHodge() = default;
    PeriodicHodge(double h, int cells, PeriodicHodgeRows const& rows)
    {
        if (cells < 2 || !(h > 0.))
            throw std::invalid_argument("Invalid periodic mesh");
        m_spatial = std::make_unique<Spatial>(h, cells, rows);
    }

    // Only the Fourier basis is represented by mode weights.
    PeriodicHodge(double h, std::span<PeriodicHodgeSymbol const> spectrum)
    {
        int const n = spectrum.size();
        if (n < 2 || !(h > 0.))
            throw std::invalid_argument("Invalid periodic mesh");
        if (std::all_of(spectrum.begin(), spectrum.end(), [](PeriodicHodgeSymbol m) {
                return m.nodal == 1. && m.edge == 1.;
            }))
            return;
        m_filter = std::make_unique<basis_function::detail::PeriodicFilter>(n);
        m_mass = Kokkos::View<PeriodicHodgeSymbol*>("periodic Hodge weights", n);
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
    PeriodicHodgeSymbol symbol(std::size_t k) const
    {
        if (m_spatial) {
            if (k >= std::size_t(m_spatial->n))
                throw std::out_of_range("Periodic mode outside mesh");
            return m_spatial->rows.symbol(2. * std::numbers::pi * k / m_spatial->n);
        }
        if (!m_filter)
            return {1., 1.};
        if (k >= m_mass.extent(0))
            throw std::out_of_range("Periodic mode outside spectrum");
        PeriodicHodgeSymbol value;
        Kokkos::deep_copy(value, Kokkos::subview(m_mass, k));
        return value;
    }
    explicit operator bool() const
    {
        return m_spatial || m_filter;
    }
    template <class Index>
    void mass(double* data, bool inverse = false) const
    {
        if (!*this)
            return;
        auto const weights = m_mass;
        for (int c = 0; c < int(Index::mem_size()); ++c) {
            std::array<bool, 3> axes {};
            for (std::size_t axis : Index::mem_id_to_canonical_natural_ids(c))
                axes[axis] = true;
            double* const field = data + c;
            if (m_spatial) {
                Spatial const& w = *m_spatial;
                for (int d = 0; d < 3; ++d) {
                    auto const& row = axes[d] ? (inverse ? w.inverse_edge : w.edge)
                                              : (inverse ? w.inverse_nodal : w.nodal);
                    row.apply(field, w.buffer.data(), w.n, d, Index::mem_size());
                }
                continue;
            }
            m_filter->apply(
                    field,
                    field,
                    Index::mem_size(),
                    KOKKOS_LAMBDA(std::array<int, 3> const& k) {
                        double factor = 1.;
                        for (int d = 0; d < 3; ++d) {
                            PeriodicHodgeSymbol const w = weights(k[d]);
                            factor *= axes[d] ? w.edge : w.nodal;
                        }
                        return inverse ? 1. / factor : factor;
                    });
        }
    }
    // Sum the three line operators D^T G_edge G_nodal^-1 D. When a
    // geometric stencil was staged separately, add just the difference
    // from D^T D on each axis, avoiding a multidimensional inverse.
    void spatial_laplacian(double const* input, double* output, int stride, bool correct) const
    {
        int const n = m_spatial->n;
        double const scale = m_spatial->scale;
        auto const row = m_spatial->lap;
        Kokkos::parallel_for(
                "periodic Hodge line Laplacian",
                n * n * n,
                KOKKOS_LAMBDA(int i) {
                    double sum = 0.;
                    for (int step = 1; step <= n * n; step *= n) {
                        sum += row.difference(input, i, n, step, stride);
                        if (correct) {
                            int const pos = i / step % n;
                            int const left = i + (pos == 0 ? n - 1 : -1) * step;
                            int const right = i + (pos == n - 1 ? 1 - n : 1) * step;
                            sum += (input[left * stride] - input[i * stride])
                                   + (input[right * stride] - input[i * stride]);
                        }
                    }
                    output[i * stride] = (correct ? output[i * stride] : 0.) + scale * sum;
                });
    }

    void correct_laplacian(double const* input, double* data, int stride = 1) const
    {
        if (m_spatial) {
            spatial_laplacian(input, data, stride, true);
            return;
        }
        if (!m_filter)
            return;
        auto const lap = m_laplacian;
        auto const weights = m_mass;
        m_filter->apply(
                data,
                data,
                stride,
                KOKKOS_LAMBDA(std::array<int, 3> const& k) {
                    double geometric = 0., selected = 0.;
                    for (int i : k) {
                        selected += lap(i);
                        geometric += lap(i) * weights(i).nodal / weights(i).edge;
                    }
                    return geometric == 0. ? 0. : selected / geometric;
                });
    }
    void positive_laplacian(double const* input, double* output) const
    {
        if (m_spatial) {
            spatial_laplacian(input, output, 1, false);
            return;
        }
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
} // namespace sil::exterior
