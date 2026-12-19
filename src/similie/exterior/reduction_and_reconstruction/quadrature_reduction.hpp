// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <utility>
#include <vector>

#include <similie/exterior/cochain.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>

namespace sil::exterior {

/** Integrate an operator's pointwise values with a user-supplied projection.
 * The projection tabulates the reference points once and handles geometric
 * measures and basis weights. The sample callback may reuse the same storage
 * for each point, so each contribution is accumulated immediately.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Projection>
class QuadratureReduction
{
    Projection m_projection;
    std::vector<std::pair<typename Projection::Point, double>> m_samples;

public:
    template <QuadratureConcept Rule>
    QuadratureReduction(Projection projection, Rule const& rule)
        : m_projection(std::move(projection))
    {
        for (std::size_t q = 0; q < rule.size; ++q)
            m_samples.emplace_back(m_projection.tabulate(rule.point(q)), rule.weight(q));
    }

    template <class Exec, CochainType Output, class Sample>
    void operator()(Exec const& exec, Output const& output, Sample const& sample) const
    {
        m_projection.initialize(exec, output);
        for (auto const& [point, weight] : m_samples)
            m_projection.accumulate(exec, output, sample(point), point, weight);
        m_projection.finish(exec, output);
    }
};
} // namespace sil::exterior
