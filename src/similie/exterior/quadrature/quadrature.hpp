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

/** Tensor product trapezoidal rule on the reference cube [0,1]^Dimension.
 * \important This operator and documentation is fully AI-generated.
 * Points and weights describe only integration. The evaluator independently
 * chooses how to reconstruct a field (local cochains, splines, etc.).
 */
template <std::size_t Dimension>
struct VertexQuadrature
{
    static_assert(Dimension > 0);
    static constexpr std::size_t size = std::size_t(1) << Dimension;

    [[nodiscard]] KOKKOS_FUNCTION static std::array<double, Dimension> point(std::size_t sample)
    {
        std::array<double, Dimension> result {};
        for (std::size_t axis = 0; axis < Dimension; ++axis)
            result[axis] = (sample >> axis) & 1;
        return result;
    }

    [[nodiscard]] KOKKOS_FUNCTION static constexpr double weight(std::size_t)
    {
        return 1.0 / size;
    }
};

/** Tensor product Simpson rule on [0,1]^Dimension.
 * \important This operator and documentation is fully AI-generated.
 * The three nodes coincide with the quadratic Lagrange interpolation nodes.
 * Evaluating products of nodal basis functions here gives a diagonal mass.
 */
template <std::size_t Dimension>
struct SimpsonQuadrature
{
    static_assert(Dimension > 0);
    static constexpr std::size_t size = [] {
        std::size_t result = 1;
        for (std::size_t axis = 0; axis < Dimension; ++axis)
            result *= 3;
        return result;
    }();

    [[nodiscard]] KOKKOS_FUNCTION static constexpr std::array<double, Dimension> point(
            std::size_t sample)
    {
        std::array<double, Dimension> result {};
        for (std::size_t axis = 0; axis < Dimension; ++axis) {
            result[axis] = 0.5 * (sample % 3);
            sample /= 3;
        }
        return result;
    }

    [[nodiscard]] KOKKOS_FUNCTION static constexpr double weight(std::size_t sample)
    {
        double result = 1.;
        for (std::size_t axis = 0; axis < Dimension; ++axis) {
            result *= sample % 3 == 1 ? 2. / 3. : 1. / 6.;
            sample /= 3;
        }
        return result;
    }
};

/** Tensor product Gauss-Legendre rule on [0,1]^Dimension, with one to four
 * points per axis (exact through degree 2*Order-1 per coordinate).
 * \important This operator and documentation is fully AI-generated.
 */
template <std::size_t Dimension, std::size_t Order>
struct GaussLegendreQuadrature
{
    static_assert(Dimension > 0 && Order >= 1 && Order <= 4);
    static constexpr std::size_t size = [] {
        std::size_t result = 1;
        for (std::size_t axis = 0; axis < Dimension; ++axis)
            result *= Order;
        return result;
    }();

    [[nodiscard]] KOKKOS_FUNCTION static std::array<double, Dimension> point(std::size_t sample)
    {
        std::array<double, Dimension> result {};
        for (std::size_t axis = 0; axis < Dimension; ++axis) {
            std::size_t const index = sample % Order;
            sample /= Order;
            if constexpr (Order == 1)
                result[axis] = 0.5;
            else if constexpr (Order == 2)
                result[axis] = 0.5 + (index == 0 ? -1.0 : 1.0) * Kokkos::sqrt(3.0) / 6.0;
            else if constexpr (Order == 3)
                result[axis] = 0.5 + (static_cast<double>(index) - 1.0) * Kokkos::sqrt(15.0) / 10.0;
            else {
                double const sign = index == 0 || index == 3 ? 1. : -1.;
                double const root = Kokkos::sqrt((15. + sign * 2. * Kokkos::sqrt(30.)) / 35.);
                result[axis] = .5 * (1. + (index < 2 ? -root : root));
            }
        }
        return result;
    }

    [[nodiscard]] KOKKOS_FUNCTION static double weight(std::size_t sample)
    {
        double result = 1.0;
        for (std::size_t axis = 0; axis < Dimension; ++axis) {
            std::size_t const index = sample % Order;
            sample /= Order;
            if constexpr (Order == 2)
                result *= 0.5;
            else if constexpr (Order == 3)
                result *= index == 1 ? 4.0 / 9.0 : 5.0 / 18.0;
            else if constexpr (Order == 4)
                result *= (18. + (index == 0 || index == 3 ? -1. : 1.) * Kokkos::sqrt(30.)) / 72.;
        }
        return result;
    }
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
    for (std::size_t sample = 0; sample < Rule::size; ++sample)
        result += rule.weight(sample) * measure(rule.point(sample), sample)
                  * evaluator(rule.point(sample), sample);
    return result;
}

} // namespace sil::exterior
