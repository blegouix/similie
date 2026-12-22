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
    : detail::TensorProductQuadrature<Dimension, detail::UniformLine<Samples, Samples>>
{
};

static_assert(QuadratureConcept<PeriodicTrapezoidQuadrature<2>>);
} // namespace sil::exterior
