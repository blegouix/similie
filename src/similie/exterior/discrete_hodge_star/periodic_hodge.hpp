// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include <similie/basis_function/fourier.hpp>
#include <similie/basis_function/periodic_filter.hpp>
#include <similie/basis_function/periodic_stencil.hpp>
#include <similie/exterior/formulation.hpp>

#include "quadrature_hodge.hpp"

namespace sil::exterior {

struct PeriodicHodgeSymbol
{
    double nodal, edge;

    // Normalized line factors. The strong star integrates a mode over
    // the dual interval. The Gram pairs two reconstructed modes, and a
    // real Nyquist sine or cosine has half the mean square.
    KOKKOS_FUNCTION static PeriodicHodgeSymbol fourier(
            double angle,
            bool nyquist,
            Formulation formulation)
    {
        double const mean = basis_function::fourier_cell_mean(angle);
        if (formulation == Formulation::FEEC) {
            double const norm = nyquist ? .5 : 1.;
            return {norm, norm / (mean * mean)};
        }
        return {mean, 1. / mean};
    }

    // Only the longitudinal factor survives in M0^-1 D^T M1 D.
    KOKKOS_FUNCTION double laplacian(double angle, double spacing) const
    {
        double const difference = 2. * Kokkos::sin(.5 * angle) / spacing;
        return difference * difference * edge / nodal;
    }
};

// Restore physical units for a single component on a flat tensor grid.
template <class... Grid>
KOKKOS_FUNCTION double fourier_hodge(
        basis_function::FourierBasis<Grid...> const& basis,
        typename basis_function::FourierBasis<Grid...>::Mode const& k,
        Formulation formulation = Formulation::StrongFormulation)
{
    double scale = 1.;
    for (int d = 0; d < basis.dimension; ++d) {
        PeriodicHodgeSymbol const line
                = PeriodicHodgeSymbol::fourier(basis.angle(k, d), basis.nyquist(k, d), formulation);
        scale *= basis.integrated[d] ? line.edge / basis.spacing[d] : line.nodal * basis.spacing[d];
    }
    return scale;
}

template <class Evaluate>
std::vector<PeriodicHodgeSymbol> periodic_line_spectrum(int cells, Evaluate const& evaluate)
{
    if (cells < 2)
        throw std::invalid_argument("Invalid periodic line size");
    std::vector<PeriodicHodgeSymbol> result(cells);
    for (int k = 0; k <= cells / 2; ++k) {
        result[k] = evaluate(std::numbers::pi * (2. * k / cells), 2 * k == cells);
        if (k)
            result[cells - k] = result[k];
    }
    return result;
}

// Each row groups opposite offsets. Both degrees use the same change
// of coordinates from controls to cochains, by the commuting derivative.
struct PeriodicHodgeRows
{
    std::vector<double> nodal, edge, collocation;

    PeriodicHodgeSymbol symbol(double angle) const
    {
        auto evaluate = [angle](std::vector<double> const& row) {
            double result = 0.;
            for (std::size_t j = 0; j < row.size(); ++j)
                result += row[j] * std::cos(j * angle);
            return result;
        };
        double const scale = evaluate(collocation);
        PeriodicHodgeSymbol const result {evaluate(nodal) / scale, evaluate(edge) / scale};
        if (!(scale > 0. && result.nodal > 0. && result.edge > 0.))
            throw std::invalid_argument("Invalid periodic Hodge factors");
        return result;
    }

    std::vector<PeriodicHodgeSymbol> spectrum(int cells) const
    {
        return periodic_line_spectrum(cells, [this](double angle, bool) { return symbol(angle); });
    }
};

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
            lap(i) = mass(i).laplacian(angle, h);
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

namespace detail {
// Stage the translation-invariant line action by applying the same
// reconstruction and reduction as on a mapped grid to unit cochains.
// A reference ring wider than twice the support avoids aliasing local
// weights, even when the target grid has an odd number of cells.
struct PeriodicLine
{
    using Rule = FormQuadrature<1, Kokkos::HostSpace>;
    basis_function::TensorProductBasis<1> basis;
    std::array<Kokkos::View<double*, Kokkos::HostSpace>, 1> coordinates;

    explicit PeriodicLine(basis_function::Reconstruction method, int cells)
        : basis(std::array {method})
    {
        int const n = method == basis_function::Reconstruction::Fourier ? cells
                                                                        : 2 * (basis.radius() + 1);
        coordinates[0] = Kokkos::View<double*, Kokkos::HostSpace>("unit line", n + 1);
        for (int i = 0; i <= n; ++i)
            coordinates[0](i) = i;
    }

    template <QuadratureConcept LineRule>
    Rule volume(LineRule const& rule) const
    {
        return Rule(basis, coordinates, {true}, rule);
    }

    template <int K, class Reduction>
    std::vector<double> response(Rule const& rule, Reduction const& reduce) const
    {
        auto const space = rule.grid().template space<K>();
        TensorProductReconstruction const evaluator(space);
        int const n = space.size();
        Kokkos::View<double*, Kokkos::HostSpace> load("line response", n);
        int const origins = basis_function::periodic_origins(basis.axes[0]);
        std::vector<double> row(n / 2 + 1);
        for (int p = 0; p < origins; ++p) {
            Kokkos::deep_copy(load, 0.);
            for (int q = 0; q < rule.size(); ++q) {
                auto const point = rule.point(q);
                auto const value
                        = evaluator(point, [p] KOKKOS_FUNCTION(int i) { return double(i == p); });
                reduce(evaluator, load, point, value);
            }
            for (int i = 0; i < n; ++i)
                row[std::min(i, n - i)] += load((i + p) % n) / origins;
        }
        while (row.size() > 1 && row.back() == 0.)
            row.pop_back();
        return row;
    }
    template <int K>
    std::vector<double> dual() const
    {
        auto const rule
                = Rule::dual(basis, coordinates, {true}, K, GaussLegendreQuadrature<1, 2> {});
        return response<K>(rule, DualCellReduction {rule.grid().template space<K>(), 0});
    }
};
} // namespace detail

inline PeriodicHodgeRows periodic_strong_rows(basis_function::Reconstruction method)
{
    if (method == basis_function::Reconstruction::Fourier)
        throw std::invalid_argument("Fourier uses mode weights");
    detail::PeriodicLine const line(method, 0);
    return {line.dual<0>(), line.dual<1>(), basis_function::periodic_collocation(method)};
}

inline std::vector<PeriodicHodgeSymbol> periodic_strong_spectrum(
        int cells,
        basis_function::Reconstruction method)
{
    if (method != basis_function::Reconstruction::Fourier)
        return periodic_strong_rows(method).spectrum(cells);
    return periodic_line_spectrum(cells, [](double angle, bool nyquist) {
        return PeriodicHodgeSymbol::fourier(angle, nyquist, Formulation::StrongFormulation);
    });
}

inline PeriodicHodge periodic_strong_hodge(
        double h,
        int cells,
        basis_function::Reconstruction method)
{
    if (method == basis_function::Reconstruction::Constant)
        return {};
    if (method == basis_function::Reconstruction::Fourier)
        return PeriodicHodge(h, periodic_strong_spectrum(cells, method));
    return PeriodicHodge(h, cells, periodic_strong_rows(method));
}
} // namespace sil::exterior
