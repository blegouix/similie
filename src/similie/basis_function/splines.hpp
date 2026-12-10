// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <ddc/kernels/splines.hpp>

#include "cartesian_builder.hpp"

namespace sil::basis_function::splines {

// Keep DDC's scalar spline kernel types available through the basis module.
using ddc::ConstantExtrapolationRule;
using ddc::GrevilleInterpolationPoints;
using ddc::integrals;
using ddc::KnotsAsInterpolationPoints;
using ddc::NonUniformBSplines;
using ddc::NullExtrapolationRule;
using ddc::PeriodicExtrapolationRule;
using ddc::SplineBuilder;
using ddc::SplineBuilder2D;
using ddc::SplineBuilder3D;
using ddc::SplineBuilderClosure;
using ddc::SplineEvaluator;
using ddc::SplineEvaluator2D;
using ddc::SplineEvaluator3D;
using ddc::SplineEvaluatorND;
using ddc::SplineSolver;
using ddc::UniformBSplines;

} // namespace sil::basis_function::splines

namespace ddc {
namespace splines = sil::basis_function::splines;
}
