// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include "laplacian.hpp"

namespace sil::exterior {

/** Apply the Hodge Laplacian with only the codifferentials staged.
 * The two terms use the same incidence operators as the direct Laplacian.
 * Only the dual boundary rule enters the cached first-order stencils.
 * The primal boundary rule is applied to the live cochains on every call.
 * \important This operator and documentation is fully AI-generated.
 */
template <
        class Index,
        class Form,
        CochainType Tensor,
        class Exec,
        template <CellComplex, class, class, class, class, class> class Hodge = DiscreteHodgeStar>
class LaplacianWithStagedCodifferential
{
    using Domain = typename Tensor::non_indices_domain_t;
    using Memory = typename Tensor::memory_space;
    using Allocator = ddc::KokkosAllocator<double, Memory>;

    // Each term stores its intermediate cochain and the stencil of delta.
    template <bool Upper>
    struct Term
    {
        using Axis = std::conditional_t<
                Upper,
                tensor::Covariant<IndexForCodifferentialOfCoboundaryInLaplacian<
                        tensor::uncharacterize_t<Index>>>,
                Index>;
        using Intermediate = typename std::conditional_t<
                Upper,
                detail::CoboundaryIndex<Axis, Form>,
                detail::CodifferentialIndex<Axis, Form>>::type;
        using Source = std::conditional_t<Upper, Intermediate, Form>;
        using Target = std::conditional_t<Upper, Form, Intermediate>;
        using BufferDomain = misc::cartesian_prod_t<Domain, ddc::DiscreteDomain<Intermediate>>;
        ddc::Chunk<double, BufferDomain, Allocator> buffer;
        detail::StencilStorage<Axis, Source, Target, 1, Domain, Memory> stencil;

        template <class Metric, class Position, class Dual>
        Term(Exec const& exec,
             Tensor const& input,
             Metric const& metric,
             Position const& position,
             Dual const& dual,
             StencilVariation variation)
            : buffer(BufferDomain(
                             input.non_indices_domain(),
                             tensor::TensorAccessor<Intermediate>::domain()),
                     Allocator())
        {
            auto const source = [&] {
                if constexpr (Upper)
                    return Cochain(tensor::Tensor(buffer.span_view()));
                else
                    return input;
            }();
            stencil = detail::cache_stencils<Codifferential<Axis, Source>, Axis, Source, Target, 1>(
                    exec,
                    source,
                    detail::CodifferentialGeometry<
                            Axis,
                            Source,
                            Tensor,
                            Metric,
                            Position,
                            Hodge>(exec, metric, position),
                    variation,
                    dual);
        }

        template <class Primal>
        void apply(
                Exec const& exec,
                Tensor const& output,
                Tensor const& input,
                Primal const& primal)
        {
            Cochain const intermediate {tensor::Tensor(buffer.span_view())};
            if constexpr (Upper) {
                deriv<Axis, Form>(exec, intermediate, input, primal);
                detail::apply_stencils(exec, output, intermediate, stencil);
            } else {
                detail::apply_stencils(exec, intermediate, input, stencil);
                deriv<Axis, Intermediate>(exec, output, intermediate, primal);
            }
        }
    };

    static constexpr bool has_upper = Form::rank() < Index::size();
    static constexpr bool has_lower = Form::rank() > 0;
    Exec m_exec;
    std::conditional_t<has_upper, Term<true>, detail::EmptyLaplacianTerm> m_upper;
    std::conditional_t<has_lower, Term<false>, detail::EmptyLaplacianTerm> m_lower;
    std::optional<ddc::Chunk<double, typename Tensor::discrete_domain_type, Allocator>>
            m_contribution;

public:
    template <class Metric, class Position, class Dual = tensor::ZeroExtrapolationRule>
    LaplacianWithStagedCodifferential(
            Exec const& exec,
            Tensor const& input,
            Metric const& metric,
            Position const& position,
            Dual const& dual = {},
            StencilVariation variation = StencilVariation::Spatial)
        : m_exec(exec)
        , m_upper(exec, input, metric, position, dual, variation)
        , m_lower(exec, input, metric, position, dual, variation)
    {
        if constexpr (has_upper && has_lower)
            m_contribution.emplace(input.domain(), Allocator());
    }

    template <class Primal = tensor::ClampExtrapolationRule>
    Tensor operator()(Tensor const& output, Tensor const& input, Primal const& primal = {})
    {
        if (input.non_indices_domain() != output.non_indices_domain())
            throw std::invalid_argument("Laplacian input and output domains must match");
        if constexpr (has_upper)
            m_upper.apply(m_exec, output, input, primal);
        if constexpr (has_lower && has_upper) {
            Tensor const contribution(tensor::Tensor(m_contribution->span_view()));
            m_lower.apply(m_exec, contribution, input, primal);
            ddc::parallel_for_each(
                    "similie_add_laplacian_contributions",
                    m_exec,
                    output.non_indices_domain(),
                    KOKKOS_LAMBDA(typename Domain::discrete_element_type element) {
                        output[element] += contribution[element];
                    });
        } else if constexpr (has_lower)
            m_lower.apply(m_exec, output, input, primal);
        return output;
    }
};
} // namespace sil::exterior
