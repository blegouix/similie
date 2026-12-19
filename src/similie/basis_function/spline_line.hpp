// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <functional>
#include <span>

namespace sil::basis_function {

// A uniform knot interval has four active cardinal B-splines. The two
// arrays are the value and derivative of each, in knot units.
struct SplineWeights
{
    std::array<double, 4> value, derivative;
};

SplineWeights cardinal_weights(double t);

// Interpolate a line of Greville samples and change the two end pairs
// from DDC's extended cardinal representation to open control points.
using LineBuilder = std::function<void(std::span<double>)>;
LineBuilder greville_line_builder(int cells);

} // namespace sil::basis_function
