// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include "quadrature.hpp"

namespace sil::exterior {

// Equally spaced samples on a periodic line. The right endpoint is
// the first sample of the next cell and must only be counted once.
template <std::size_t Samples>
struct PeriodicTrapezoidQuadrature
{
    static_assert(Samples > 0);
    static constexpr std::size_t size = Samples;
    KOKKOS_FUNCTION static constexpr std::array<double, 1> point(std::size_t i)
    {
        return {double(i) / Samples};
    }
    KOKKOS_FUNCTION static constexpr double weight(std::size_t)
    {
        return 1. / Samples;
    }
};

static_assert(QuadratureConcept<PeriodicTrapezoidQuadrature<2>>);
} // namespace sil::exterior
