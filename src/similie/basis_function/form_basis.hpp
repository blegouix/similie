// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <span>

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
    // A direction spanned by the primal cell is transverse to its dual.
    // Polynomial lines split a dual interval between adjacent vertices.
    // Fourier lines project onto the whole staggered grid.
    KOKKOS_FUNCTION int dual_count(bool primal_spans) const
    {
        return period ? period : 1 + int(!primal_spans);
    }
    KOKKOS_FUNCTION double dual_value(int index, bool primal_spans, double lower) const
    {
        if (period) {
            auto const& w = kernel[index == 0 ? 0 : period - index];
            return primal_spans ? w.dual_node : width * w.dual_edge;
        }
        return primal_spans ? 1. : width * (index == 0 ? lower : 1. - lower);
    }
    KOKKOS_FUNCTION double gradient(int i) const
    {
        return period ? value(i == 0 ? period - 1 : i - 1, true) - value(i, true) : derivative[i];
    }
    // A nodal constant occupies the surrounding dual interval. The
    // edge constant occupies the primal interval. These traces do
    // not commute with differentiation inside the cell.
    static FormBasisLine constant(int i, double dx, bool upper = false)
    {
        FormBasisLine l {};
        l.first = i;
        l.width = dx;
        l.degree = 1;
        l.nodal[upper] = 1.;
        l.edge[0] = 1. / dx;
        return l;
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

// A representative cell of each translated polynomial patch. Offsets
// are relative to the cell, so these rows also work across a periodic seam.
inline FormBasisLine periodic_polynomial_line(Reconstruction method, int origin, double offset)
{
    if (method == Reconstruction::Fourier)
        throw std::invalid_argument("Fourier factors have global support");
    if (method == Reconstruction::Constant)
        return FormBasisLine::constant(0, 1., offset > .5);
    Span span = periodic_span(degree(method), origin);
    span.first -= origin;
    return FormBasisLine::evaluate(span, 0, 1., offset);
}

// Nodal samples and integral cochains use the same collocation row.
// Store the diagonal and the sums of opposite offsets.
inline std::vector<double> periodic_collocation(Reconstruction method)
{
    FormBasisLine const trace = periodic_polynomial_line(method, 0, 0.);
    std::vector<double> row(1);
    for (int i = 0; i < trace.count(false); ++i) {
        double const w = trace.value(i, false);
        if (w == 0.)
            continue;
        std::size_t const j = std::abs(trace.first + i);
        if (j >= row.size())
            row.resize(j + 1);
        row[j] += w;
    }
    return row;
}

/** Tabulate a compatible nodal/edge pair at offsets in each logical cell.
 * A periodic coordinate array includes its upper endpoint for computing
 * widths. The complex identifies the endpoint degrees of freedom.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Space>
class FormBasisTable
{
    Kokkos::View<FormBasisLine*, Space> m_lines;
    // Keep the storage referenced by the global cardinal functions alive.
    Kokkos::View<FourierWeight*, Space> m_kernel;
    int m_points = 0;
    int m_max_nodes = 0;

public:
    FormBasisTable() = default;

    template <class Coordinates>
    FormBasisTable(
            Reconstruction method,
            Coordinates const& coordinates,
            bool periodic,
            std::span<double const> offsets,
            std::vector<bool> const& cuts = {})
        : m_points(offsets.size())
    {
        auto const h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), coordinates);
        int const cells = h.extent_int(0) - 1;
        if (cells < 1 || offsets.empty() || (!cuts.empty() && int(cuts.size()) != cells))
            throw std::invalid_argument("Invalid basis table dimensions");
        for (int i = 0; i < cells; ++i)
            if (!(h(i + 1) > h(i)) || !std::isfinite(h(i + 1) - h(i)))
                throw std::invalid_argument("Expected increasing logical coordinates");
        bool const fourier = method == Reconstruction::Fourier;
        std::vector<IndexedSpan> spans;
        if (fourier) {
            if (!periodic)
                throw std::invalid_argument("Fourier factors require a periodic logical axis");
            double const step = (h(cells) - h(0)) / cells;
            for (int i = 0; i < cells; ++i)
                if (std::abs(h(i + 1) - h(i) - step) > 1.e-10 * step)
                    throw std::invalid_argument("Fourier factors require uniform logical spacing");
            auto const weights = fourier_weights(cells, step, offsets);
            m_kernel = decltype(m_kernel)("Fourier cardinal weights", weights.size());
            auto mirror = Kokkos::create_mirror_view(m_kernel);
            std::copy(weights.begin(), weights.end(), mirror.data());
            Kokkos::deep_copy(m_kernel, mirror);
        } else if (method != Reconstruction::Constant) {
            spans = periodic ? periodic_spans(cells, degree(method), cuts)
                             : uniform_spans(cells, degree(method), h, cuts);
        }
        m_lines = decltype(m_lines)("compatible basis", cells * m_points);
        auto host = Kokkos::create_mirror_view(m_lines);
        for (int i = 0; i < cells; ++i) {
            double const dx = h(i + 1) - h(i);
            for (int q = 0; q < m_points; ++q) {
                FormBasisLine& line = host(m_points * i + q);
                if (method == Reconstruction::Constant)
                    line = FormBasisLine::constant(
                            i,
                            dx,
                            offsets[q] > .5 || (offsets[q] == .5 && 2 * q >= m_points));
                else if (fourier) {
                    line = {};
                    line.first = i;
                    line.width = dx;
                    line.period = cells;
                    line.kernel = m_kernel.data() + q * cells;
                } else
                    line = FormBasisLine::evaluate(spans[i], i, dx, offsets[q]);
                m_max_nodes = std::max(m_max_nodes, line.count(false));
            }
        }
        Kokkos::deep_copy(m_lines, host);
    }

    int max_nodes() const
    {
        return m_max_nodes;
    }

    bool global() const
    {
        return m_kernel.data() != nullptr;
    }

    KOKKOS_FUNCTION FormBasisLine const& operator()(int cell, int sample) const
    {
        return m_lines(cell * m_points + sample);
    }
};

// Enumerate a tensor product with the first coordinate varying fastest.
// Primal reconstruction and dual reduction have different line supports.
template <int Dimension, class Factor, class Visit>
KOKKOS_FUNCTION void for_each_tensor_weight(
        std::array<int, Dimension> const& first,
        std::array<int, Dimension> const& count,
        Factor const& factor,
        Visit const& visit)
{
    std::array<int, Dimension> local {};
    for (;;) {
        std::array<int, Dimension> index {};
        double weight = 1.;
        for (int d = 0; d < Dimension; ++d) {
            index[d] = first[d] + local[d];
            weight *= factor(d, local[d]);
        }
        visit(index, local, weight);
        int d = 0;
        for (; d < Dimension; ++d) {
            if (++local[d] < count[d])
                break;
            local[d] = 0;
        }
        if (d == Dimension)
            break;
    }
}

// The mask selects edge factors in the oriented directions and nodal
// factors transversely. Layout and identification of rows belong to the complex.
template <int Dimension, class Lines, class Visit>
KOKKOS_FUNCTION void for_each_form_weight(Lines const& lines, int mask, Visit const& visit)
{
    std::array<int, Dimension> first, count;
    for (int d = 0; d < Dimension; ++d) {
        first[d] = lines[d]->first;
        count[d] = lines[d]->count(mask & (1 << d));
    }
    for_each_tensor_weight<Dimension>(
            first,
            count,
            [&](int d, int i) { return lines[d]->value(i, mask & (1 << d)); },
            visit);
}

template <int Dimension, class Lines, class Visit>
KOKKOS_FUNCTION void for_each_dual_weight(
        Lines const& lines,
        int mask,
        std::array<int, Dimension> const& cell,
        std::array<double, Dimension> const& lower,
        Visit const& visit)
{
    std::array<int, Dimension> count;
    for (int d = 0; d < Dimension; ++d)
        count[d] = lines[d]->dual_count(mask & (1 << d));
    for_each_tensor_weight<Dimension>(
            cell,
            count,
            [&](int d, int i) { return lines[d]->dual_value(i, mask & (1 << d), lower[d]); },
            visit);
}

// Nonzero entries (face component, tensor channel, coefficient) of the
// Whitney trace on the first radial cell. Channel 3 carries the angular
// derivative of the theta-normal face. Reversing the indices gives its adjoint.
template <class Visit>
KOKKOS_FUNCTION void for_each_face_trace(double r, Visit const& visit)
{
    visit(0, 0, r);
    visit(0, 3, -r * (1. - r));
    visit(1, 1, 2. * r);
    visit(2, 2, 1.);
}

// Components on the collapsed structured grid use cyclic order.
template <int Degree>
KOKKOS_FUNCTION std::array<double, Degree == 0 || Degree == 3 ? 1 : 3> form_weight(
        int axis,
        FormBasisLine const* const* line,
        std::array<int, 3> const& local,
        double value,
        bool prism)
{
    static_assert(Degree >= 0 && Degree <= 3);
    std::array<double, Degree == 0 || Degree == 3 ? 1 : 3> w {};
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
        } else if constexpr (Degree == 2) {
            double const angular
                    = axis == 2 ? line[1]->value(local[1], true) * line[2]->gradient(local[2]) : 0.;
            w = {};
            for_each_face_trace(r, [&](int component, int channel, double factor) {
                if (channel == axis)
                    w[component] += factor * value;
                else if (channel == 3)
                    w[component] += factor * angular;
            });
        } else if constexpr (Degree == 3) {
            // The volume inherits the radial-angular face factor.
            // Its integral over the unit radius is one.
            w[0] *= 2 * r;
        }
    }
    return w;
}
} // namespace sil::basis_function
