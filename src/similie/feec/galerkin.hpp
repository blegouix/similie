// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/quadrature/quadrature.hpp>

#include <Kokkos_Core.hpp>

namespace sil::feec {

// The dual pairing is evaluated in a physical frame. The evaluator's
// adjoint is unweighted, so the quadrature measure enters exactly once.
template <class Evaluator, class Output, class Point, class Field>
KOKKOS_FUNCTION void integrate_test_form(
        Evaluator const& evaluator,
        Output const& output,
        Point const& point,
        Field value)
{
    for (auto& coefficient : value)
        coefficient *= point.weight();
    evaluator.adjoint(output, point, value);
}

/** Assemble a local bilinear form from independently evaluated trial responses
 * and test functions. The callback decides how local entries are accumulated.
 * \important This operator and documentation is fully AI-generated.
 */
template <
        exterior::QuadratureConcept Rule,
        class Measure,
        class TrialResponse,
        class Pairing,
        class Accumulate>
KOKKOS_FUNCTION void assemble_bilinear_form(
        Rule const& rule,
        std::size_t trial_count,
        std::size_t test_count,
        Measure const& measure,
        TrialResponse const& response,
        Pairing const& pairing,
        Accumulate const& accumulate)
{
    for (std::size_t sample = 0; sample < Rule::size; ++sample) {
        auto const point = rule.point(sample);
        double const weight = rule.weight(sample) * measure(point, sample);
        for (std::size_t trial = 0; trial < trial_count; ++trial) {
            auto const trial_response = response(trial, point, sample);
            for (std::size_t test = 0; test < test_count; ++test)
                accumulate(test, trial, weight * pairing(test, trial_response, point, sample));
        }
    }
}

template <class Patch, class Position, class Add>
void integrate_test_gradient(Patch const& patch, Position const& position, Add const& add)
{
    patch.integrate(position, [&](auto const& gradients, double weight) {
        for (int row = 0; row < patch.count(); ++row)
            add(gradients, row, gradients[row], weight);
    });
}
} // namespace sil::feec
