// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include "quadrature.hpp"

namespace sil::exterior {

// Equally spaced samples on a periodic line. The right endpoint is
// the first sample of the next cell and must only be counted once.
template <std::size_t Samples, std::size_t Dimension = 1>
struct PeriodicTrapezoidQuadrature
{
    static_assert(Samples > 0 && Dimension > 0);
    static constexpr std::size_t size = [] {
        std::size_t count = 1;
        for (std::size_t axis = 0; axis < Dimension; ++axis)
            count *= Samples;
        return count;
    }();
    KOKKOS_FUNCTION static constexpr std::array<double, Dimension> point(std::size_t i)
    {
        std::array<double, Dimension> result {};
        for (double& x : result) {
            x = double(i % Samples) / Samples;
            i /= Samples;
        }
        return result;
    }
    KOKKOS_FUNCTION static constexpr double weight(std::size_t)
    {
        return 1. / size;
    }
};

static_assert(QuadratureConcept<PeriodicTrapezoidQuadrature<2>>);
} // namespace sil::exterior
