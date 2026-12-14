// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/form.hpp>

namespace similie::physics::magnetostatics {

// The winding follows the level curves of distance to the inner rectangle.
// Its stream one-form vanishes outside the outer contour and is constant
// across the bore. Integrating it against d(test) gives the weak current
// load without differentiating a discontinuous sampled current field.
struct RoundedWinding
{
    double half_x, half_z, width, bottom, top, density;
    using Field = sil::exterior::Form<std::array<double, 3>>;

    KOKKOS_FUNCTION Field stream(std::array<double, 3> const& p) const
    {
        if (p[1] < bottom || p[1] > top)
            return {};
        double const x = Kokkos::fmax(0., Kokkos::abs(p[0]) - half_x);
        double const z = Kokkos::fmax(0., Kokkos::abs(p[2]) - half_z);
        return {0., density * Kokkos::fmax(0., width - Kokkos::sqrt(x * x + z * z)), 0.};
    }
    KOKKOS_FUNCTION Field current(std::array<double, 3> const& p) const
    {
        if (p[1] < bottom || p[1] > top)
            return {};
        double const x = p[0] - Kokkos::fmax(-half_x, Kokkos::fmin(half_x, p[0]));
        double const z = p[2] - Kokkos::fmax(-half_z, Kokkos::fmin(half_z, p[2]));
        double const r = Kokkos::sqrt(x * x + z * z);
        if (r == 0. || r > width)
            return {};
        return {density * z / r, 0., -density * x / r};
    }
};
} // namespace similie::physics::magnetostatics
