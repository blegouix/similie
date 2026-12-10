// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <concepts>

#include <Kokkos_Core.hpp>

namespace sil::basis_function {
// Stencil on one axis, with indices relative to the first patch vertex.
struct BasisWeights
{
    int first;
    int count;
    std::array<double, 4> weights;
};


template <class Basis>
concept CartesianBasis = requires(int cell, double t, int cells, bool edge) {
    { Basis::weights(cell, t, cells, edge) } -> std::same_as<BasisWeights>;
};

struct Constant
{
    KOKKOS_FUNCTION static BasisWeights weights(int cell, double, int, bool)
    {
        return {cell, 1, {1}};
    }
};

template <int Degree>
struct Lagrange
{
    static_assert(Degree == 1 || Degree == 2);
    KOKKOS_FUNCTION static BasisWeights weights(int cell, double t, int cells, bool edge)
    {
        if constexpr (Degree == 2) {
            int const start = cell - cell % 2;
            if (start + 2 <= cells) {
                double const x = cell - start + t;
                if (edge)
                    return {start, 2, {1.5 - x, x - .5}};
                return {start, 3, {(x - 1) * (x - 2) / 2, x * (2 - x), x * (x - 1) / 2}};
            }
        }
        if (edge)
            return {cell, 1, {1}};
        return {cell, 2, {1 - t, t}};
    }
};

namespace splines {
template <int Degree>
struct Spline
{
    static_assert(Degree == 1 || Degree == 3);
    KOKKOS_FUNCTION static BasisWeights weights(int cell, double t, int cells, bool edge)
    {
        if constexpr (Degree == 1)
            return Lagrange<1>::weights(cell, t, cells, edge);
        double const u = 1 - t;
        BasisWeights result = edge ? BasisWeights {cell - 1, 3, {u * u / 2, .5 + t * u, t * t / 2}}
                                   : BasisWeights {
                                             cell - 1,
                                             4,
                                             {u * u * u / 6,
                                              (4 - 6 * t * t + 3 * t * t * t) / 6,
                                              (4 - 6 * u * u + 3 * u * u * u) / 6,
                                              t * t * t / 6}};
        // Natural end conditions linearly extend nodal coefficients. Their
        // first differences (the edge coefficients) extend constantly.
        if (cell == 0) {
            result.weights[1] += (edge ? 1 : 2) * result.weights[0];
            if (!edge)
                result.weights[2] -= result.weights[0];
            for (int i = 1; i < result.count; ++i)
                result.weights[i - 1] = result.weights[i];
            ++result.first;
            --result.count;
        }
        if (cell == cells - 1) {
            int const last = --result.count;
            result.weights[last - 1] += (edge ? 1 : 2) * result.weights[last];
            if (!edge)
                result.weights[last - 2] -= result.weights[last];
        }
        return result;
    }
};
} // namespace splines
} // namespace sil::basis_function
