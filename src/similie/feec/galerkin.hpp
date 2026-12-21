// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <type_traits>
#include <utility>

#include <similie/exterior/coboundary/structured_coboundary.hpp>
#include <similie/exterior/discrete_hodge_star/quadrature_hodge.hpp>
#include <similie/exterior/laplacian/composed_laplacian.hpp>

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

struct TestFormReduction
{
    template <class Evaluator, class Output, class Point, class Field>
    KOKKOS_FUNCTION void operator()(
            Evaluator const& evaluator,
            Output const& output,
            Point const& point,
            Field const& value) const
    {
        integrate_test_form(evaluator, output, point, value);
    }
};

/** Discrete complex with a quadrature realization of B^T W G B.
 * The evaluator B reconstructs logical forms. The map provides the
 * metric pairing G, including the volume factor. W contributes the
 * logical integration weights exactly once. The same coefficient
 * coordinates are used for incidence, its transpose and the Gram.
 * An optional inverse action solves M_K x = b in place via
 * inverse.operator()<K>(exec, block). It is only needed for operators
 * that return primal coefficients from a load.
 * \important This operator and documentation is fully AI-generated.
 */
template <
        class Exec,
        class Quadrature,
        class Mapping = std::nullptr_t,
        class Inverse = std::nullptr_t>
class GalerkinComplex
{
    Exec m_exec;
    Quadrature m_quadrature;
    Mapping m_mapping;
    Inverse m_inverse;
    using Block = Kokkos::View<double*, typename Exec::memory_space>;
    Block m_work;

public:
    GalerkinComplex(
            Exec const& exec,
            Quadrature const& quadrature,
            Mapping const& mapping = {},
            Inverse inverse = {})
        requires(!std::is_null_pointer_v<Mapping> || requires { quadrature.point(0).map; })
        : m_exec(exec)
        , m_quadrature(quadrature)
        , m_mapping(mapping)
        , m_inverse(std::move(inverse))
    {
        // Tabulated maps are validated when the quadrature is built.
        if constexpr (!std::is_null_pointer_v<Mapping>)
            exterior::validate_mapping(exec, quadrature, mapping);
    }

    template <int K>
    auto space() const
    {
        return m_quadrature.grid().template space<K>();
    }

    static constexpr int dimension
            = decltype(std::declval<Quadrature const&>().grid().template space<0>())::dimension;

    // Absent neighbours contribute no block at either end of the complex.
    template <int K>
    std::size_t block_size() const
    {
        if constexpr (K < 0 || K > dimension)
            return 0;
        else
            return space<K>().size();
    }

    template <int K>
    void inverse_mass(Block const& data)
        requires(!std::is_null_pointer_v<Inverse>)
    {
        if (data.size() != space<K>().size())
            throw std::invalid_argument("Invalid inverse mass dimensions");
        m_inverse.template operator()<K>(m_exec, data);
    }

    template <int K>
    void codifferential(Block const& work, Block const& output)
        requires(!std::is_null_pointer_v<Inverse>)
    {
        exterior::composed_codifferential<K>(*this, work, output);
    }

    template <int K>
    void derivative(Block const& input, Block const& output) const
    {
        auto const topology = m_quadrature.grid();
        exterior::Incidence<K, decltype(m_quadrature.grid())> {topology}(m_exec, output, input);
    }
    template <int K>
    void transpose(Block const& input, Block const& output) const
    {
        auto const topology = m_quadrature.grid();
        exterior::Incidence<K, decltype(m_quadrature.grid())> {topology}
                .adjoint(m_exec, output, input);
    }
    template <int K>
    void mass(Block const& input, Block const& output) const
    {
        exterior::apply_mapped_hodge<
                K>(m_exec, m_quadrature, m_mapping, input, output, TestFormReduction {});
    }
    template <int K>
    void mass(Block const& data)
    {
        if (m_work.size() < data.size())
            m_work
                    = Block(Kokkos::view_alloc(m_exec, Kokkos::WithoutInitializing, "Gram load"),
                            data.size());
        Block const output = Kokkos::subview(m_work, std::make_pair(std::size_t(0), data.size()));
        mass<K>(data, output);
        Kokkos::deep_copy(m_exec, data, output);
    }
};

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

struct TestGradientPairing
{
    static constexpr bool per_span = true;
    template <class Patch, class Position, class Add>
    void operator()(Patch const& patch, int, int, Position const& position, Add const& add) const
    {
        integrate_test_gradient(patch, position, add);
    }
};
} // namespace sil::feec
