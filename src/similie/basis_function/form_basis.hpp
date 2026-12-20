// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include "patch.hpp"

namespace sil::basis_function {
struct FourierWeight
{
    double nodal, edge, dual_node, dual_edge;
};
std::vector<FourierWeight> fourier_weights(
        int cells,
        double width,
        std::span<double const> offsets);

// N'_i = E_{i-1}-E_i makes interpolation commute with incidence.
// The input coefficients are control cochains, not point samples.
struct FormBasisLine
{
    int first, degree;
    double width;
    std::array<double, 4> nodal, derivative, edge;
    FourierWeight const* kernel = nullptr;
    int period = 0;
    KOKKOS_FUNCTION int count(bool spans) const
    {
        return period ? period : degree + 1 - int(spans);
    }
    KOKKOS_FUNCTION double value(int index, bool spans) const
    {
        if (!period)
            return spans ? edge[index] : nodal[index];
        // The support starts at this cell. The translated impulse at
        // coefficient j contributes the kernel evaluated at -j.
        auto const& w = kernel[index == 0 ? 0 : period - index];
        return spans ? w.edge : w.nodal;
    }
    KOKKOS_FUNCTION double gradient(int i) const
    {
        return period ? value(i == 0 ? period - 1 : i - 1, true) - value(i, true) : derivative[i];
    }
    static FormBasisLine evaluate(Span const& s, int i, double dx, double fraction)
    {
        FormBasisLine l {};
        double const scale = (s.parameter(i, 1.) - s.parameter(i, 0.)) / dx;

        auto const w = s.weights(s.parameter(i, fraction));

        l.first = s.first;
        l.degree = s.degree;
        l.width = dx;
        l.nodal = w.value;
        double sum = 0.;
        for (int a = 0; a <= s.degree; ++a) {
            l.derivative[a] = scale * w.derivative[a];
            sum -= l.derivative[a];
            l.edge[a] = sum;
        }

        return l;
    }
};

// Tensor products use E in each direction spanned by the simplex and
// N in the transverse directions. Components are cyclic in three dimensions.
template <int Degree>
KOKKOS_FUNCTION std::array<double, 3> form_weight(
        int axis,
        FormBasisLine const* const* line,
        int const* local,
        bool prism)
{
    static_assert(Degree == 1 || Degree == 2);
    std::array<double, 3> w {};
    double value = 1.;
    for (int d = 0; d < 3; ++d) {
        bool const spans = Degree == 1 ? axis == d : axis != d;
        value *= line[d]->value(local[d], spans);
    }
    w[axis] = value;
    if (prism) {
        // Whitney traces on a collapsed radial cell. The angular edge
        // scales as r², the radial-angular face as 2r. The off-axis
        // terms follow from d(r(1-r) dN_theta) on the radial spokes.
        double const r = line[0]->nodal[1];
        if constexpr (Degree == 1) {
            if (axis == 2)
                w[2] *= r;
            if (axis == 0)
                w[2] = r * (1. - r) * line[1]->value(local[1], false) * line[2]->gradient(local[2]);
        } else {
            if (axis == 0)
                w[0] *= r;
            if (axis == 1)
                w[1] *= 2 * r;
            if (axis == 2)
                w[0] = -r * (1. - r) * line[1]->value(local[1], true) * line[2]->gradient(local[2]);
        }
    }
    return w;
}
} // namespace sil::basis_function
