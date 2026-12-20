// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <numbers>

#include <similie/basis_function/form_basis.hpp>
#include <similie/basis_function/periodic_filter.hpp>
#include <similie/basis_function/periodic_stencil.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

#include "periodic_form_transfer.hpp"

namespace sil::exterior {
// Periodic interpolation and integration are circulant. For samples at
// edge centres, integrate the interpolant over [-1/2,1/2]. For vertex
// input integrate over [0,1]. VertexFormProjection and its transpose
// already supply the half-step shift and cos(angle/2), factored out here.
namespace {
struct TransferRows
{
    std::vector<double> mean, collocation, projection, observation;
};

// VertexFormProjection supplies the average of neighbouring vertices.
// Factor it out of a symmetric half-step row. If a_j is the sum of the
// weights at -j and j+1, the remaining symmetric stencil satisfies
// a_0 = c_0 + c_1/2 and 2 a_j = c_j + c_{j+1} for j > 0.
void factor_average(std::vector<double>& row)
{
    double next = 0.;
    for (int j = int(row.size()) - 1; j > 0; --j) {
        row[j] = 2. * row[j] - next;
        next = row[j];
    }
    row[0] -= .5 * next;
}

TransferRows transfer_rows(basis_function::Reconstruction basis)
{
    if (basis == basis_function::Reconstruction::Constant)
        return {{1.}, {1.}, {1.}, {1.}};
    TransferRows rows;
    rows.collocation = basis_function::periodic_collocation(basis);
    int const origins = basis_function::periodic_origins(basis);
    auto const add
            = [&](std::vector<double>& row, int origin, double x, double weight, bool centered) {
                  auto const line = basis_function::periodic_polynomial_line(basis, origin, x);
                  for (int i = 0; i < line.count(false); ++i) {
                      int const offset = line.first + i;
                      std::size_t const j
                              = centered ? std::abs(offset) : std::max(-offset, offset - 1);
                      if (row.size() <= j)
                          row.resize(j + 1);
                      row[j] += weight * line.value(i, false);
                  }
              };
    // A centred quadratic interpolant has its middle node at the
    // sample. Vertex-to-edge transfers average both element origins.
    GaussLegendreQuadrature<1, 2> const rule;
    for (std::size_t q = 0; q < rule.size; ++q) {
        double const x = rule.point(q)[0];
        add(rows.mean, origins / 2, .5 * x, rule.weight(q), true);
        for (int p = 0; p < origins; ++p)
            add(rows.projection, p, x, rule.weight(q) / origins, false);
    }
    for (int p = 0; p < origins; ++p)
        add(rows.observation, p, .5, 1. / origins, false);
    factor_average(rows.projection);
    factor_average(rows.observation);
    return rows;
}
} // namespace

PeriodicFormSymbol PeriodicFormSymbol::evaluate(basis_function::Reconstruction basis, double angle)
{
    if (basis == basis_function::Reconstruction::Fourier) {
        double const x = .5 * angle;
        double const mean = basis_function::fourier_cell_mean(angle);
        // The real Nyquist mode vanishes after the half-cell shift.
        double const shift = std::abs(angle) >= std::numbers::pi ? 0. : 1. / std::cos(x);
        return {mean, shift * mean, shift};
    }
    TransferRows const rows = transfer_rows(basis);
    auto evaluate = [angle](std::vector<double> const& row) {
        double value = 0.;
        for (std::size_t j = 0; j < row.size(); ++j)
            value += row[j] * std::cos(j * angle);
        return value;
    };
    double const scale = evaluate(rows.collocation);
    return {evaluate(rows.mean) / scale,
            evaluate(rows.projection) / scale,
            evaluate(rows.observation) / scale};
}

struct PeriodicFormTransfer::Workspace
{
    int n;
    std::unique_ptr<basis_function::detail::PeriodicFilter> fourier;
    Kokkos::View<PeriodicFormSymbol*> weights;
    Kokkos::View<double*> buffer;
    basis_function::detail::PeriodicStencil mean, inverse, projection, observation, half_step;
    Workspace(int size, basis_function::Reconstruction basis) : n(size)
    {
        buffer = Kokkos::View<double*>("form transfer workspace", n * n * n);
        if (basis == basis_function::Reconstruction::Constant)
            return;
        if (basis != basis_function::Reconstruction::Fourier) {
            TransferRows const rows = transfer_rows(basis);

            mean = {n, rows.mean, rows.collocation};
            inverse = {n, rows.collocation, rows.mean};
            projection = {n, rows.projection, rows.collocation};
            observation = {n, rows.observation, rows.mean};
            half_step = {n, rows.observation, rows.collocation};
            return;
        }
        fourier = std::make_unique<basis_function::detail::PeriodicFilter>(n);
        weights = Kokkos::View<PeriodicFormSymbol*>("periodic form symbols", n);
        auto host = Kokkos::create_mirror_view(weights);
        for (int i = 0; i < n; ++i)
            host(i) = PeriodicFormSymbol::
                    evaluate(basis, std::numbers::pi * (2 * std::min(i, n - i) / double(n)));
        Kokkos::deep_copy(weights, host);
    }
};
PeriodicFormTransfer::PeriodicFormTransfer(int n, basis_function::Reconstruction basis)
{
    if (n < 2)
        throw std::invalid_argument("Invalid periodic line size");
    m_workspace = std::make_shared<Workspace>(n, basis);
}

PeriodicVertexDerivative::PeriodicVertexDerivative(
        int n,
        double h,
        basis_function::Reconstruction basis)
    : m_n(n)
{
    if (n < 2 || !(h > 0.))
        throw std::invalid_argument("Invalid periodic derivative mesh");
    std::vector<double> row((n - 1) / 2);
    if (basis == basis_function::Reconstruction::Fourier) {
        // Real trigonometric differentiation, with zero Nyquist derivative.
        for (int j = 1; j <= int(row.size()); ++j) {
            double const a = std::numbers::pi * j / n;
            row[j - 1] = (j % 2 ? 1. : -1.) * 2. * std::numbers::pi / (n * h)
                         * (n % 2 ? 1. / std::sin(a) : 1. / std::tan(a));
        }
    } else {
        TransferRows const rows = transfer_rows(basis);
        basis_function::detail::PeriodicStencil const observation(n, rows.observation, rows.mean);
        auto const weights
                = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), observation.weights);
        std::vector<double> centered(n);
        centered[0] = 1.;
        for (int j = 1; j <= weights.extent_int(0); ++j) {
            centered[0] -= 2. * weights(j - 1);
            centered[j] += weights(j - 1);
            centered[n - j] += weights(j - 1);
        }
        // Averaging the two incident differences gives a central
        // difference. Convolve it with the vertex observation weights.
        for (int j = 1; j <= int(row.size()); ++j)
            row[j - 1] = (centered[j - 1] - centered[j + 1]) / h;
        while (!row.empty() && row.back() == 0.)
            row.pop_back();
    }
    m_weights = Kokkos::View<double*>("vertex derivative", row.size());
    auto host = Kokkos::create_mirror_view(m_weights);
    for (std::size_t j = 0; j < row.size(); ++j)
        host(j) = row[j];
    Kokkos::deep_copy(m_weights, host);
}

void PeriodicFormTransfer::shift(double const* input, double* output, int axis, bool forward) const
{
    Workspace& w = *m_workspace;
    int const n = w.n, step = axis == 0 ? n * n : axis == 1 ? n : 1;
    auto const buffer = w.buffer;
    Kokkos::parallel_for(
            "periodic half step",
            n * n * n,
            KOKKOS_LAMBDA(int i) {
                int const x = i / step % n;
                int const delta = forward ? (x == n - 1 ? 1 - n : 1) : (x == 0 ? n - 1 : -1);
                buffer(i) = .5 * (input[i] + input[i + delta * step]);
            });
    if (w.fourier) {
        auto const weights = w.weights;
        w.fourier->apply(
                buffer.data(),
                output,
                1,
                KOKKOS_LAMBDA(std::array<int, 3> const& k) {
                    return weights(k[axis]).vertex_observation;
                });
    } else {
        Kokkos::parallel_for(
                "sample periodic trace",
                n * n * n,
                KOKKOS_LAMBDA(int i) { output[i] = buffer(i); });
        w.half_step.apply(output, buffer.data(), n, axis, 1);
    }
}

void PeriodicFormTransfer::apply(
        double* data,
        std::size_t size,
        int components,
        int component,
        std::array<bool, 3> const& axes,
        bool reduce,
        bool vertices) const
{
    Workspace& w = *m_workspace;
    int const cells = w.n * w.n * w.n;
    if (size % (components * cells))
        throw std::invalid_argument("Periodic form extent mismatch");
    auto const weights = w.weights;
    auto const integrated = axes;
    for (std::size_t start = 0; start < size; start += components * cells) {
        double* const field = data + start + component;
        if (!w.fourier) {
            auto const& row = vertices ? (reduce ? w.projection : w.observation)
                                       : (reduce ? w.mean : w.inverse);
            for (int d = 0; d < 3; ++d)
                if (axes[d])
                    row.apply(field, w.buffer.data(), w.n, d, components);
            continue;
        }
        w.fourier->apply(
                field,
                field,
                components,
                KOKKOS_LAMBDA(std::array<int, 3> const& k) {
                    double factor = 1.;
                    for (int d = 0; d < 3; ++d)
                        if (integrated[d]) {
                            auto const s = weights(k[d]);
                            if (vertices)
                                factor *= reduce ? s.vertex_projection
                                                 : s.vertex_observation / s.mean;
                            else
                                factor *= reduce ? s.mean : 1. / s.mean;
                        }
                    return factor;
                });
    }
}
} // namespace sil::exterior
