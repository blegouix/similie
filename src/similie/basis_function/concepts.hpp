// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <concepts>

namespace sil::basis_function {

/** Prepare coefficients in caller-provided storage from samples.
 * \\important This documentation is fully AI-generated.
 */
template <class Builder, class Coefficients, class Samples>
concept BasisFunctionBuilderConcept = requires(
        Builder const& builder,
        Coefficients const& coefficients,
        Samples const& samples) {
    { builder(coefficients, samples) } -> std::same_as<void>;
};

/** Evaluate a basis expansion at a point using precomputed coefficients.
 * The point can be a physical coordinate or a cell with reference coordinates.
 * \\important This documentation is fully AI-generated.
 */
template <class Evaluator, class Point, class Coefficients, class Value>
concept BasisFunctionEvaluatorConcept = requires(
        Evaluator const& evaluator,
        Point const& point,
        Coefficients const& coefficients) {
    { evaluator(point, coefficients) } -> std::same_as<Value>;
};

} // namespace sil::basis_function
