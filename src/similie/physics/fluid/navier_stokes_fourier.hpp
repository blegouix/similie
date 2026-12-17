// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

// Explicit evolution and fluxes are generated from the SymPy physics definition.
#include <similie/physics/fluid/navier_stokes_fourier_generated.hpp>

namespace similie::physics::fluid {

// For skew-symmetric flux differencing, transport is evaluated on pairs
// of vertices. The dissipative part instead uses a single face trace.
template <class Physics>
KOKKOS_FUNCTION typename Physics::Flux diffusive_flux(
        Physics const& physics,
        typename Physics::State const& state,
        typename Physics::VelocityGradient const& gradient,
        sil::exterior::Form<std::array<double, 3>> const& temperature_gradient,
        int normal)
{
    auto const stress = physics.stress(gradient);
    auto const velocity = physics.primitives(state).velocity;
    typename Physics::Flux flux {};
    double energy = physics.heat_flux(state, temperature_gradient)[normal];
    for (int d = 0; d < 3; ++d) {
        flux.momentum[d] = -stress[d][normal];
        energy += velocity[d] * flux.momentum[d];
    }
    flux.total_energy = typename Physics::Scalar(energy);
    return flux;
}

template <class Physics, class Derivative, class Sample>
KOKKOS_FUNCTION typename Physics::Flux transport_divergence(
        Physics const& physics,
        Derivative const& derivative,
        Sample const& sample,
        int i,
        int axis)
{
    auto const center = sample(i);
    typename Physics::Flux sum {};
    double mass = 0., energy = 0.;
    derivative.pairs(i, axis, [&](int left, int right, double weight) {
        auto const a = physics.two_point_flux(center, sample(left), {}, {}, axis);
        auto const b = physics.two_point_flux(center, sample(right), {}, {}, axis);
        mass += weight * (b.mass - a.mass);
        energy += weight * (b.total_energy - a.total_energy);
        for (int d = 0; d < 3; ++d)
            sum.momentum[d] += weight * (b.momentum[d] - a.momentum[d]);
    });
    sum.mass = typename Physics::Scalar(mass);
    sum.total_energy = typename Physics::Scalar(energy);
    return sum;
}
} // namespace similie::physics::fluid
