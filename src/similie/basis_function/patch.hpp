// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "open_boundary.hpp"
#include "spline_line.hpp"

namespace sil::basis_function {
enum class Reconstruction { Constant, Lagrange1, Lagrange2, Spline1, Spline3, Fourier };

inline Reconstruction reconstruction_method(double value)
{
    if (!(value >= 0. && value <= 4.) || value != std::floor(value))
        throw std::invalid_argument("Invalid reconstruction method");
    return static_cast<Reconstruction>(static_cast<int>(value));
}

inline Reconstruction reconstruction_method(std::string_view value)
{
    if (value == "cell-local-constant-form")
        return Reconstruction::Constant;
    if (value == "lagrange-1")
        return Reconstruction::Lagrange1;
    if (value == "lagrange-2")
        return Reconstruction::Lagrange2;
    if (value == "splines-1")
        return Reconstruction::Spline1;
    if (value == "splines-3")
        return Reconstruction::Spline3;
    throw std::invalid_argument("Unknown SIMILIE_RECONSTRUCTION");
}

KOKKOS_FUNCTION constexpr int degree(Reconstruction method)
{
    return method == Reconstruction::Spline3 ? 3 : method == Reconstruction::Lagrange2 ? 2 : 1;
}

// A Fourier factor has global support. Only polynomial factors contribute
// to the local stencil radius.
template <std::size_t N>
struct TensorProductBasis
{
    std::array<Reconstruction, N> axes;
    TensorProductBasis(std::array<Reconstruction, N> const& methods) : axes(methods) {}
    TensorProductBasis(int order)
    {
        if (order < 1 || order > 3)
            throw std::invalid_argument("Invalid form reconstruction degree");
        axes.fill(
                order == 3   ? Reconstruction::Spline3
                : order == 2 ? Reconstruction::Lagrange2
                             : Reconstruction::Lagrange1);
    }
    bool commuting() const
    {
        return std::find(axes.begin(), axes.end(), Reconstruction::Constant) == axes.end();
    }
    int radius() const
    {
        int p = 1;
        for (auto method : axes)
            if (method != Reconstruction::Fourier)
                p = std::max(p, degree(method));
        return p;
    }
    int quadrature_points() const
    {
        return std::find(axes.begin(), axes.end(), Reconstruction::Fourier) != axes.end()
                       ? 4
                       : radius() + 1;
    }
};

// A span indexes the active coefficients. Cubic splines advance by one
// control point per knot interval. The first and last intervals each
// contain an extra Greville point.
struct Span
{
    int first;
    int degree;
    int knot = 0;
    int intervals = 0;

    template <class Boundary = OpenBoundary>
    static Span support(int cell, int cells, int order, int offset = 0)
    {
        if (order != 3 || cells < 3) {
            int const first = Boundary::first(cell, order);
            return {offset + first, std::min(order, cells - first)};
        }
        int const k = std::clamp(cell - 1, 0, cells - 3);
        return {offset + k, 3, k, cells - 2};
    }

    // Physical cell average of each trial function. Two-point Gauss
    // quadrature is exact for every supported degree.
    std::array<double, 4> mean(int cell) const
    {
        auto const a = weights(parameter(cell, .5 - .5 / std::sqrt(3.)));
        auto const b = weights(parameter(cell, .5 + .5 / std::sqrt(3.)));
        std::array<double, 4> result {};
        for (int i = 0; i <= degree; ++i)
            result[i] = .5 * (a.value[i] + b.value[i]);
        return result;
    }

    double parameter(int cell, double fraction) const
    {
        if (intervals < 0)
            return fraction;
        if (!intervals)
            return (cell - first + fraction) / degree;
        auto const point = [&](int i) {
            int const node = i - first + knot;
            if (node == 0)
                return 0.;
            if (node == 1)
                return 1. / 3.;
            if (node == intervals + 1)
                return intervals - 1. / 3.;
            if (node == intervals + 2)
                return double(intervals);
            return double(node - 1);
        };
        return std::lerp(point(cell), point(cell + 1), fraction) - knot;
    }

    SplineWeights weights(double t) const
    {
        SplineWeights w {};
        if (!intervals) {
            for (int i = 0; i <= degree; ++i) {
                w.value[i] = value(i, t);
                w.derivative[i] = derivative(i, t);
            }
            return w;
        }
        w = cardinal_weights(t);
        if (intervals < 0)
            return w;
        // Dual of the end control conversion in greville_line_builder.
        // Clamping makes the first and last coefficients the traces.
        auto clamp = [&](std::array<double, 4>& a) {
            if (intervals == 1) {
                // Both clamped end pairs belong to this same interval.
                double const left = a[1] - 4 * a[0] - a[3], right = a[2] - 4 * a[3] - a[0];
                a = {6 * a[0], 2 * left - right, 2 * right - left, 6 * a[3]};
                return;
            }
            for (int side : {0, 1}) {
                int const index = side ? intervals + 2 - knot : -knot;
                int const sign = side ? -1 : 1;
                if (index >= 0 && index < 4) {
                    a[index + sign] -= 4 * a[index];
                    a[index + 2 * sign] -= a[index];
                    a[index] *= 6.;
                }
                int const adjacent = index + sign;
                if (adjacent >= 0 && adjacent < 4) {
                    a[adjacent + sign] -= .5 * a[adjacent];
                    a[adjacent] *= 1.5;
                }
            }
        };
        clamp(w.value);
        clamp(w.derivative);
        return w;
    }

    KOKKOS_FUNCTION double value(int i, double t) const
    {
        return OpenBoundary::weight(i, degree, t * degree);
    }

    KOKKOS_FUNCTION double derivative(int i, double t) const
    {
        double result = 0.;
        for (int k = 0; k <= degree; ++k) {
            if (k == i)
                continue;
            double weight = double(degree) / (i - k);
            for (int j = 0; j <= degree; ++j)
                if (j != i && j != k)
                    weight *= (t * degree - j) / (i - j);
            result += weight;
        }
        return result;
    }

    // Integrals of the cardinal functions on [0,1] (row sums of the
    // consistent one-dimensional mass matrix).
    KOKKOS_FUNCTION double integral(int i) const
    {
        if (degree == 2)
            return i == 1 ? 2. / 3. : 1. / 6.;
        return .5;
    }
};

// On a piecewise-uniform mesh, start a new span when the grid spacing
// changes. Interpolating through a jump in spacing can fold the geometry.
struct IndexedSpan : Span
{
    int index;
};

template <class Coordinate>
std::vector<IndexedSpan> uniform_spans(
        int cells,
        int order,
        Coordinate const& coordinate,
        std::vector<bool> const& cuts = {})
{
    std::vector<IndexedSpan> result(cells);
    int index = 0;
    for (int first = 0; first < cells; ++index) {
        double const h = coordinate(first + 1) - coordinate(first);
        int p = 1;
        while ((order == 3 || p < order) && first + p < cells) {
            double const step = coordinate(first + p + 1) - coordinate(first + p);
            if ((!cuts.empty() && cuts[first + p]) || std::abs(step - h) > 1.e-6 * std::abs(h))
                break;
            ++p;
        }
        if (order == 3) {
            for (int i = 0; i < p; ++i)
                result[first + i] = {Span::support(i, p, order, first), first + i};
        } else
            std::fill_n(result.begin() + first, p, IndexedSpan {{first, p}, index});
        first += p;
    }
    return result;
}

// A centred reconstruction visits each possible element origin once.
// Cardinal splines advance by one knot interval per cell.
inline int periodic_origins(Reconstruction method)
{
    return method == Reconstruction::Lagrange2 ? 2 : 1;
}

inline Span periodic_span(int order, int cell)
{
    if (order < 1 || order > 3)
        throw std::invalid_argument("Invalid periodic span order");
    if (order == 3)
        return {cell - 1, 3, 0, -1};
    return {cell - cell % order, order};
}

// A smooth periodic cubic uses the four cardinal weights. At material
// interfaces rotate the line to a cut and retain the shared end trace.
// Consumers wrap the resulting support indices modulo the cell count.
inline std::vector<IndexedSpan> periodic_spans(
        int cells,
        int order,
        std::vector<bool> const& cuts = {})
{
    if (order < 1 || order > 3 || cells < order + 1
        || (!cuts.empty() && cuts.size() != static_cast<std::size_t>(cells)))
        throw std::invalid_argument("Invalid periodic span domain");
    auto const cut = std::find(cuts.begin(), cuts.end(), true);
    std::vector<IndexedSpan> result(cells);
    if (cut == cuts.end() && (order == 3 || cells % order == 0)) {
        for (int i = 0; i < cells; ++i)
            result[i] = {periodic_span(order, i), order == 3 ? i : i / order};
        return result;
    }
    int const offset = cut == cuts.end() ? 0 : cut - cuts.begin();
    std::vector<bool> rotated = cuts;
    std::rotate(rotated.begin(), rotated.begin() + offset, rotated.end());
    auto const spans = uniform_spans(cells, order, [](int i) { return double(i); }, rotated);
    for (int i = 0; i < cells; ++i) {
        int const cell = (i + offset) % cells;
        result[cell] = spans[i];
        result[cell].first += cell - i;
    }
    return result;
}

// Convert both coordinates of a mapped tensor grid from Greville samples
// to control points. Shared segment endpoints are interpolatory.
template <class Position>
std::vector<std::array<double, 2>> control_net(
        int nx,
        int ny,
        Position const& position,
        std::vector<int> const& ends)
{
    std::vector<std::array<double, 2>> net(nx * ny);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            net[i + nx * j] = position(i, j);
    auto transform = [&](int start, int size, int stride, int lines, int pitch) {
        auto build = greville_line_builder(size - 1);
        std::vector<double> line(size);
        for (int j = 0; j < lines; ++j)
            for (int component = 0; component < 2; ++component) {
                for (int i = 0; i < size; ++i)
                    line[i] = net[start + j * pitch + i * stride][component];
                build(line);
                for (int i = 1; i < size - 1; ++i)
                    net[start + j * pitch + i * stride][component] = line[i];
            }
    };
    int begin = 0;
    for (int end : ends) {
        transform(begin, end - begin + 1, 1, ny, nx);
        begin = end;
    }
    transform(0, ny, nx, nx, 1);
    return net;
}
} // namespace sil::basis_function
