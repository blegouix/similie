// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/quadrature/quadrature.hpp>
#include <similie/exterior/reduction_and_reconstruction/patch_gradient.hpp>

namespace sil::exterior {
// A median dual cell meets each incident quadrilateral in one quarter.
// Each internal half-edge contributes equal and opposite fluxes to the
// two endpoint balances. External tractions enter via the boundary data.
struct DualFlux
{
    using Rule = GaussLegendreQuadrature<1, 4>;
    static constexpr int count = 4 * Rule::size;
    int axis, lower, upper;
    std::array<double, 2> point;
    double weight;

    explicit DualFlux(int sample)
    {
        int const edge = sample / Rule::size;
        axis = edge / 2;
        lower = (edge % 2) << (1 - axis);
        upper = lower + (1 << axis);
        point[axis] = .5;
        point[1 - axis] = .5 * (edge % 2 + Rule::point(sample % Rule::size)[0]);
        weight = .5 * Rule::weight(sample % Rule::size);
    }
};

template <class Position, class Add>
void integrate_dual_flux(
        PatchGradient const& patch,
        int i,
        int j,
        Position const& position,
        Add const& add)
{
    for (int q = 0; q < DualFlux::count; ++q) {
        DualFlux const flux(q);
        auto const sample
                = patch(position,
                        patch.x.parameter(i, flux.point[0]),
                        patch.y.parameter(j, flux.point[1]));
        auto const& transverse = flux.axis ? patch.x : patch.y;
        int const cell = flux.axis ? i : j;
        double const weight
                = flux.weight * (transverse.parameter(cell, 1.) - transverse.parameter(cell, 0.));
        for (int node : {flux.lower, flux.upper}) {
            int const row = i + (node & 1) - patch.x.first
                            + (patch.x.degree + 1) * (j + (node >> 1) - patch.y.first);
            add(sample.gradient,
                row,
                sample.normal[flux.axis],
                node == flux.lower ? -weight : weight);
        }
    }
}

struct DualFluxPairing
{
    static constexpr bool per_span = false;
    template <class Patch, class Position, class Add>
    void operator()(Patch const& patch, int i, int j, Position const& position, Add const& add)
            const
    {
        integrate_dual_flux(patch, i, j, position, add);
    }
};
} // namespace sil::exterior
