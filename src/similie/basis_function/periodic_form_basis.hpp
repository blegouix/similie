// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/quadrature/periodic_trapezoid.hpp>

#include "form_basis.hpp"

namespace sil::basis_function {

template <class Visit>
void visit_periodic_polynomial_spans(Reconstruction method, Visit const& visit)
{
    // A centred P2 reconstruction averages both choices of element
    // origin. Cardinal splines advance by one interval per cell.
    int const patches = method == Reconstruction::Lagrange2 ? 2 : 1;
    for (int cell = 0; cell < patches; ++cell) {
        Span const span = method == Reconstruction::Spline3 ? Span {-1, 3, 0, -1}
                                                            : Span {-cell, degree(method)};
        visit(span);
    }
}

// Tabulate the compatible shapes on one unit cell. Each visit supplies
// the nodal trace at zero (the cochain-to-sample map) and the shape
// values at the quadrature points. The caller consumes the tables before
// returning, so Fourier kernels need only live for the duration of a visit.
template <class Visit>
void visit_periodic_form_basis(int cells, Reconstruction method, Visit const& visit)
{
    if (method == Reconstruction::Fourier) {
        // Two samples per cell integrate products of resolved modes over
        // the period exactly, including the real Nyquist sine and cosine.
        exterior::PeriodicTrapezoidQuadrature<2> const rule;
        std::array<double, rule.size> offsets;
        for (std::size_t q = 0; q < rule.size; ++q)
            offsets[q] = rule.point(q)[0];
        std::vector<FourierWeight> const kernel = fourier_weights(cells, 1., offsets);
        std::array<FormBasisLine, rule.size> lines {};
        for (std::size_t q = 0; q < rule.size; ++q) {
            lines[q].period = cells;
            lines[q].kernel = kernel.data() + q * cells;
        }
        visit(rule, lines.front(), lines);
        return;
    }
    if (method == Reconstruction::Constant) {
        FormBasisLine line {};
        line.degree = 1;
        line.nodal[0] = line.edge[0] = 1.;
        visit(exterior::GaussLegendreQuadrature<1, 1>(), line, std::array {line});
        return;
    }
    exterior::GaussLegendreQuadrature<1, 4> const rule;
    visit_periodic_polynomial_spans(method, [&](Span const& span) {
        std::array<FormBasisLine, rule.size> lines;
        for (std::size_t q = 0; q < rule.size; ++q)
            lines[q] = FormBasisLine::evaluate(span, 0, 1., rule.point(q)[0]);
        visit(rule, FormBasisLine::evaluate(span, 0, 1., 0.), lines);
    });
}
} // namespace sil::basis_function
