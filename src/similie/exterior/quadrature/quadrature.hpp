// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <tuple>

#include <Kokkos_Core.hpp>

namespace sil::exterior {

template <class Rule>
concept QuadratureConcept = requires(Rule const& rule, std::size_t sample) {
    { Rule::size } -> std::convertible_to<std::size_t>;
    requires(Rule::size > 0);
    {
        rule.point(sample)
    } -> std::same_as<std::array<double, std::tuple_size<decltype(rule.point(sample))>::value>>;
    { rule.weight(sample) } -> std::same_as<double>;
};

namespace detail {
// Axis zero varies fastest. Keep this order for evaluators that cache
// geometry or reconstructed values by sample number.
template <std::size_t Dimension, QuadratureConcept Line>
struct TensorProductQuadrature
{
    static_assert(Dimension > 0);
    static_assert(std::tuple_size_v<decltype(Line::point(0))> == 1);

    static constexpr std::size_t size = [] {
        std::size_t count = 1;
        for (std::size_t axis = 0; axis < Dimension; ++axis)
            count *= Line::size;
        return count;
    }();

    [[nodiscard]] KOKKOS_FUNCTION static constexpr std::array<double, Dimension> point(
            std::size_t sample)
    {
        std::array<double, Dimension> result {};
        for (double& coordinate : result) {
            coordinate = Line::point(sample % Line::size)[0];
            sample /= Line::size;
        }
        return result;
    }

    [[nodiscard]] KOKKOS_FUNCTION static constexpr double weight(std::size_t sample)
    {
        double result = 1.;
        for (std::size_t axis = 0; axis < Dimension; ++axis) {
            result *= Line::weight(sample % Line::size);
            sample /= Line::size;
        }
        return result;
    }
};

template <std::size_t Samples, std::size_t Intervals>
struct UniformLine
{
    static_assert(Samples > 0 && Intervals > 0);
    static constexpr std::size_t size = Samples;
    KOKKOS_FUNCTION static constexpr std::array<double, 1> point(std::size_t i)
    {
        return {double(i) / Intervals};
    }
    KOKKOS_FUNCTION static constexpr double weight(std::size_t)
    {
        return 1. / Samples;
    }
};

struct SimpsonLine
{
    static constexpr std::size_t size = 3;
    KOKKOS_FUNCTION static constexpr std::array<double, 1> point(std::size_t i)
    {
        return {.5 * i};
    }
    KOKKOS_FUNCTION static constexpr double weight(std::size_t i)
    {
        return i == 1 ? 2. / 3. : 1. / 6.;
    }
};

template <std::size_t Order>
struct GaussLegendreLine
{
    static_assert(Order >= 1 && Order <= 4);
    static constexpr std::size_t size = Order;
    KOKKOS_FUNCTION static std::array<double, 1> point(std::size_t i)
    {
        if constexpr (Order == 1)
            return {.5};
        else if constexpr (Order == 2)
            return {.5 + (i == 0 ? -1. : 1.) * Kokkos::sqrt(3.) / 6.};
        else if constexpr (Order == 3)
            return {.5 + (static_cast<double>(i) - 1.) * Kokkos::sqrt(15.) / 10.};
        else {
            double const sign = i == 0 || i == 3 ? 1. : -1.;
            double const root = Kokkos::sqrt((15. + sign * 2. * Kokkos::sqrt(30.)) / 35.);
            return {.5 * (1. + (i < 2 ? -root : root))};
        }
    }
    KOKKOS_FUNCTION static double weight(std::size_t i)
    {
        if constexpr (Order == 1)
            return 1.;
        else if constexpr (Order == 2)
            return .5;
        else if constexpr (Order == 3)
            return i == 1 ? 4. / 9. : 5. / 18.;
        else
            return (18. + (i == 0 || i == 3 ? -1. : 1.) * Kokkos::sqrt(30.)) / 72.;
    }
};
} // namespace detail

/** Tensor product trapezoidal rule on the reference cube [0,1]^Dimension.
 * \important This operator and documentation is fully AI-generated.
 * Points and weights describe only integration. The evaluator independently
 * chooses how to reconstruct a field (local cochains, splines, etc.).
 */
template <std::size_t Dimension>
struct VertexQuadrature : detail::TensorProductQuadrature<Dimension, detail::UniformLine<2, 1>>
{
};

/** Tensor product Simpson rule on [0,1]^Dimension.
 * \important This operator and documentation is fully AI-generated.
 * The three nodes coincide with the quadratic Lagrange interpolation nodes.
 * Evaluating products of nodal basis functions here gives a diagonal mass.
 */
template <std::size_t Dimension>
struct SimpsonQuadrature : detail::TensorProductQuadrature<Dimension, detail::SimpsonLine>
{
};

/** Tensor product Gauss-Legendre rule on [0,1]^Dimension, with one to four
 * points per axis (exact through degree 2*Order-1 per coordinate).
 * \important This operator and documentation is fully AI-generated.
 */
template <std::size_t Dimension, std::size_t Order>
struct GaussLegendreQuadrature
    : detail::TensorProductQuadrature<Dimension, detail::GaussLegendreLine<Order>>
{
};

static_assert(QuadratureConcept<VertexQuadrature<1>>);
static_assert(QuadratureConcept<SimpsonQuadrature<1>>);
static_assert(QuadratureConcept<GaussLegendreQuadrature<1, 3>>);

/** Integrate a scalar evaluator with an independent reference-cell rule.
 * \important This operator and documentation is fully AI-generated.
 * evaluator(point, sample) supplies the reconstructed integrand, while
 * measure(point, sample) supplies the physical volume Jacobian. Neither is
 * inferred from the other. The sample number allows cached reconstructions;
 * evaluators at arbitrary points can ignore it.
 */
template <QuadratureConcept Rule, class Evaluator, class Measure>
[[nodiscard]] KOKKOS_FUNCTION double quadrature(
        Rule const& rule,
        Evaluator const& evaluator,
        Measure const& measure)
{
    double result = 0.0;
    for (std::size_t sample = 0; sample < Rule::size; ++sample) {
        auto const point = rule.point(sample);
        result += rule.weight(sample) * measure(point, sample) * evaluator(point, sample);
    }
    return result;
}

} // namespace sil::exterior
