// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <concepts>
#include <type_traits>

#include <ddc/ddc.hpp>

namespace sil::basis_function {
namespace detail {
// A read-only DDC input has a writable dual with the same layout and tags.
template <class T>
struct DualView
{
    using type = T;
};
template <class T, class Domain, class Layout, class Space>
struct DualView<ddc::ChunkSpan<T, Domain, Layout, Space>>
{
    using type = ddc::ChunkSpan<
            std::conditional_t<std::is_const_v<T>, std::remove_const_t<T>, T const>,
            Domain,
            Layout,
            Space>;
};
template <class T>
using dual_view_t = typename DualView<std::remove_cvref_t<T>>::type;

template <class Builder, class Coefficients, class Samples>
concept BuilderPair = requires(
        Builder const& builder,
        Coefficients const& coefficients,
        Samples const& samples,
        dual_view_t<Samples> const& sample_duals,
        dual_view_t<Coefficients> const& coefficient_duals) {
    { builder(coefficients, samples) } -> std::same_as<void>;
    { builder.adjoint(sample_duals, coefficient_duals) } -> std::same_as<void>;
};
template <class Evaluator, class Point, class Coefficients, class Value>
concept EvaluatorPair = requires(
        Evaluator const& evaluator,
        Point const& point,
        Coefficients const& coefficients,
        dual_view_t<Coefficients> const& coefficient_duals,
        Value const& value) {
    { evaluator(point, coefficients) } -> std::same_as<Value>;
    { evaluator.adjoint(coefficient_duals, point, value) } -> std::same_as<void>;
};
} // namespace detail

/** Builders overwrite coefficients in the forward direction and sample duals
 * in the reverse direction. Dimension counts interpolation axes only, so a
 * batch of independent lines is still a one-dimensional operation.
 * \important This documentation is fully AI-generated.
 */
template <class Builder, class Coefficients, class Samples>
concept BasisFunctionBuilderConcept
        = Builder::dimension == 1 && detail::BuilderPair<Builder, Coefficients, Samples>;
template <class Builder, class Coefficients, class Samples>
concept BasisFunctionBuilderNDConcept
        = Builder::dimension > 1 && detail::BuilderPair<Builder, Coefficients, Samples>;

/** Point evaluators return a value. Their Euclidean adjoints add a value's
 * contribution to the coefficient duals. The caller supplies any quadrature
 * weights and initializes the destination before the first point.
 * \important This documentation is fully AI-generated.
 */
template <class Evaluator, class Point, class Coefficients, class Value>
concept BasisFunctionEvaluatorConcept
        = Evaluator::dimension == 1 && detail::EvaluatorPair<Evaluator, Point, Coefficients, Value>;
template <class Evaluator, class Point, class Coefficients, class Value>
concept BasisFunctionEvaluatorNDConcept
        = Evaluator::dimension > 1 && detail::EvaluatorPair<Evaluator, Point, Coefficients, Value>;
} // namespace sil::basis_function
