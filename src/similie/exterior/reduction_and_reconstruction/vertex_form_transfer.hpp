// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <string>
#include <tuple>

#include <similie/exterior/quadrature/quadrature.hpp>
#include <similie/exterior/reduction_and_reconstruction/reduction_and_reconstruction.hpp>
#include <similie/exterior/stencil.hpp>
#include <similie/tensor/extrapolation_rules.hpp>
#include <similie/tensor/periodic_extrapolation_rule.hpp>
#include <similie/tensor/scalar_extrapolation_rules.hpp>

namespace sil::exterior {
namespace detail {

/** A single cell's geometry, retaining both endpoints of each logical edge. */
template <class Position, class Element>
struct FormTransferCell;

template <class Position, class... Grid>
struct FormTransferCell<Position, ddc::DiscreteElement<Grid...>>
{
    using Element = ddc::DiscreteElement<Grid...>;
    using Domain = ddc::DiscreteDomain<Grid...>;
    using PositionIndex
            = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Position::indices_domain_t>>;
    static constexpr std::size_t dimension = Domain::rank();
    static constexpr std::size_t vertices = std::size_t(1) << dimension;
    using GeometryDomain = ddc::DiscreteDomain<Grid..., PositionIndex>;
    using Geometry = tensor::
            Tensor<double, GeometryDomain, Kokkos::layout_right, typename Position::memory_space>;

    std::array<double, vertices * PositionIndex::size()> storage {};
    Geometry geometry;

    KOKKOS_FUNCTION static Element corner(std::size_t vertex)
    {
        Element result;
        for (std::size_t axis = 0; axis < dimension; ++axis)
            ddc::detail::array(result)[axis] = (vertex >> axis) & 1;
        return result;
    }

    KOKKOS_FUNCTION FormTransferCell(Position const& position, Element const& base)
        : geometry(
                  ddc::ChunkSpan<
                          double,
                          GeometryDomain,
                          Kokkos::layout_right,
                          typename Position::memory_space>(
                          storage.data(),
                          GeometryDomain(
                                  Domain(Element(),
                                         ddc::DiscreteVector<Grid...>(
                                                 (static_cast<void>(sizeof(Grid)), 2)...)),
                                  tensor::TensorAccessor<PositionIndex>::domain())))
    {
        static_assert(PositionIndex::size() == dimension);
        for (std::size_t vertex = 0; vertex < vertices; ++vertex) {
            Element node = base;
            for (std::size_t axis = 0; axis < dimension; ++axis)
                ddc::detail::array(node)[axis] += (vertex >> axis) & 1;
            assert(misc::domain_contains(position.non_indices_domain(), node));
            for (std::size_t component = 0; component < dimension; ++component)
                geometry.mem(corner(vertex), ddc::DiscreteElement<PositionIndex>(component))
                        = position.get(position.access_element(
                                node,
                                ddc::DiscreteElement<PositionIndex>(component)));
        }
    }
};

} // namespace detail

/** Project a nodally sampled differential form onto primal cochains.
 * Each k-cell uses tensor-product vertex quadrature of the geometric pullback.
 * Reduction evaluates that pullback in the cell's local geometry at each
 * quadrature vertex, so physical and logical axes may be oblique and cell
 * sizes may vary. The geometry is the multilinear map of the cell vertices.
 * This rule is exact for constant forms on affine cells and second-order for
 * smooth data on a smoothly mapped, refined grid. It is separate from the
 * cell-local Reduction API, whose input is piecewise constant.
 * Position must cover the full forward cell. Input/output must not alias;
 * the extrapolation rule applies to field samples, never to geometry.
 * \important This operator and documentation is fully AI-generated.
 */
template <misc::Specialization<ddc::TypeSeq> Indices>
struct VertexFormProjection
{
    template <
            CochainType Output,
            FormType Input,
            class Position,
            class Element,
            class Extrapolation = tensor::ClampExtrapolationRule>
    KOKKOS_FUNCTION static void operator()(
            Output const& output,
            Input const& input,
            Position const& position,
            Element const& element,
            Extrapolation const& extrapolation = {})
    {
        using Index = reduction_index_t<Indices>;
        if constexpr (Index::rank() == 0) {
            auto const sample = extrapolation(input, element);
            output.mem(output.domain().front()) = sample.get(sample.domain().front());
        } else {
            using Cell = detail::FormTransferCell<Position, Element>;
            using LocalTensor = tensor::Tensor<
                    double,
                    ddc::DiscreteDomain<Index>,
                    Kokkos::layout_right,
                    typename Position::memory_space>;
            Cell cell(position, element);
            std::array<double, Index::mem_size()> storage {};
            LocalTensor const reduced(
                    ddc::ChunkSpan<
                            double,
                            ddc::DiscreteDomain<Index>,
                            Kokkos::layout_right,
                            typename Position::memory_space>(
                            storage.data(),
                            tensor::TensorAccessor<Index>::domain()));
            ddc::device_for_each(output.domain(), [&](auto component) {
                auto const natural = output.accessor().canonical_natural_element(component);
                std::array const axes = detail::flat_natural_elem_ids(natural);
                double value = 0;
                VertexQuadrature<Index::rank()> const rule;
                for (std::size_t sample = 0; sample < rule.size; ++sample) {
                    std::size_t vertex = 0;
                    Element node = element;
                    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
                        std::size_t const offset = (sample >> axis) & 1;
                        vertex |= offset << axes[axis];
                        ddc::detail::array(node)[axes[axis]] += offset;
                    }
                    // Keep the sampled storage alive while Reduction uses its view.
                    auto const sampled = extrapolation(input, node);
                    tensor::Tensor<
                            double,
                            typename Input::indices_domain_t,
                            Kokkos::layout_right,
                            typename Input::memory_space> const& coefficients = sampled;
                    Reduction<Indices, typename Cell::Geometry, Element>::operator()(
                            Cochain(reduced),
                            Form(coefficients),
                            cell.geometry,
                            Cell::corner(vertex));
                    value += rule.weight(sample) * reduced.get(reduced.access_element(natural));
                }
                output.mem(component) = value;
            });
        }
    }
};

/** Reconstruct a primal cochain as a differential form at a mesh vertex.
 * In each incident cell, the cochain on every face through the vertex supplies
 * the corresponding reference-form component. Reconstruction maps that whole
 * form to physical coordinates using that cell's corner geometry. The mean
 * of these traces gives a common physical observation point for all components.
 * This is a vertex observation operator, not the inverse of projection and
 * not a replacement for the local Reconstruction in a DEC/Hodge operator.
 * Geometry must include all incident cells (a one-cell halo for periodic grids).
 * Field extrapolation is independent of geometry; input/output must not alias.
 * \important This operator and documentation is fully AI-generated.
 */
template <misc::Specialization<ddc::TypeSeq> Indices>
struct VertexFormReconstruction
{
    template <
            FormType Output,
            CochainType Input,
            class Position,
            class Element,
            class Extrapolation = tensor::ClampExtrapolationRule>
    KOKKOS_FUNCTION static void operator()(
            Output const& output,
            Input const& input,
            Position const& position,
            Element const& element,
            Extrapolation const& extrapolation = {})
    {
        using Index = reduction_index_t<Indices>;
        if constexpr (Index::rank() == 0) {
            auto const sample = extrapolation(input, element);
            output.mem(output.domain().front()) = sample.get(sample.domain().front());
        } else {
            using Cell = detail::FormTransferCell<Position, Element>;
            using LocalTensor = tensor::Tensor<
                    double,
                    ddc::DiscreteDomain<Index>,
                    Kokkos::layout_right,
                    typename Position::memory_space>;
            std::array<double, Index::mem_size()> cochain_storage {}, coefficient_storage {};
            LocalTensor const cochain(
                    ddc::ChunkSpan<
                            double,
                            ddc::DiscreteDomain<Index>,
                            Kokkos::layout_right,
                            typename Position::memory_space>(
                            cochain_storage.data(),
                            tensor::TensorAccessor<Index>::domain()));
            LocalTensor const coefficients(
                    ddc::ChunkSpan<
                            double,
                            ddc::DiscreteDomain<Index>,
                            Kokkos::layout_right,
                            typename Position::memory_space>(
                            coefficient_storage.data(),
                            tensor::TensorAccessor<Index>::domain()));
            ddc::device_for_each(output.domain(), [&](auto component) {
                output.mem(component) = 0;
            });
            for (std::size_t vertex = 0; vertex < Cell::vertices; ++vertex) {
                Element base = element;
                for (std::size_t axis = 0; axis < Cell::dimension; ++axis)
                    ddc::detail::array(base)[axis] -= (vertex >> axis) & 1;
                Cell cell(position, base);
                ddc::device_for_each(cochain.domain(), [&](auto component) {
                    auto const natural = cochain.accessor().canonical_natural_element(component);
                    std::array const axes = detail::flat_natural_elem_ids(natural);
                    Element node = element;
                    for (std::size_t axis : axes)
                        ddc::detail::array(node)[axis] -= (vertex >> axis) & 1;
                    auto const sample = extrapolation(input, node);
                    cochain.mem(component) = sample.get(sample.access_element(natural));
                });
                Reconstruction<Indices, typename Cell::Geometry, Element>::operator()(
                        Form(coefficients),
                        Cochain(cochain),
                        cell.geometry,
                        Cell::corner(vertex));
                ddc::device_for_each(output.domain(), [&](auto component) {
                    auto const natural = output.accessor().canonical_natural_element(component);
                    output.mem(component) += coefficients.get(coefficients.access_element(natural))
                                             / Cell::vertices;
                });
            }
        }
    }
};

// Apply the geometric vertex transfer to a complete field. The same policy
// can reconstruct/project several form degrees in a representation adapter.
template <class Position, class Extrapolation = tensor::ClampExtrapolationRule>
class VertexFormReconstructionField
{
    Position m_position;
    Extrapolation m_extrapolation;
    std::string m_label;

public:
    VertexFormReconstructionField(
            Position const& position,
            Extrapolation const& extrapolation = {},
            std::string const& label = "similie_vertex_form_transfer")
        : m_position(position)
        , m_extrapolation(extrapolation)
        , m_label(label)
    {
    }

    template <class Exec, FormType Output, CochainType Input>
    void operator()(Exec const& exec, Output const& output, Input const& input) const
    {
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Input::indices_domain_t>>;
        using Indices = std::conditional_t<
                Index::rank() == 0,
                ddc::TypeSeq<>,
                ddc::to_type_seq_t<tensor::natural_domain_t<Index>>>;
        Position const position = m_position;
        Extrapolation const extrapolation = m_extrapolation;
        ddc::parallel_for_each(
                m_label,
                exec,
                output.non_indices_domain(),
                KOKKOS_LAMBDA(
                        typename Output::non_indices_domain_t::discrete_element_type element) {
                    VertexFormReconstruction<Indices>::
                    operator()(output[element], input, position, element, extrapolation);
                });
    }
};

// Apply the geometric vertex transfer to a complete field. The same policy
// can reconstruct/project several form degrees in a representation adapter.
template <class Position, class Extrapolation = tensor::ClampExtrapolationRule>
class VertexFormProjectionField
{
    Position m_position;
    Extrapolation m_extrapolation;
    std::string m_label;

public:
    VertexFormProjectionField(
            Position const& position,
            Extrapolation const& extrapolation = {},
            std::string const& label = "similie_vertex_form_transfer")
        : m_position(position)
        , m_extrapolation(extrapolation)
        , m_label(label)
    {
    }

    template <class Exec, CochainType Output, FormType Input>
    void operator()(Exec const& exec, Output const& output, Input const& input) const
    {
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Output::indices_domain_t>>;
        using Indices = std::conditional_t<
                Index::rank() == 0,
                ddc::TypeSeq<>,
                ddc::to_type_seq_t<tensor::natural_domain_t<Index>>>;
        Position const position = m_position;
        Extrapolation const extrapolation = m_extrapolation;
        ddc::parallel_for_each(
                m_label,
                exec,
                output.non_indices_domain(),
                KOKKOS_LAMBDA(
                        typename Output::non_indices_domain_t::discrete_element_type element) {
                    VertexFormProjection<Indices>::
                    operator()(output[element], input, position, element, extrapolation);
                });
    }
};

namespace detail {
// Each source k-face contributes through its 2^k vertices. Retain those
// coefficients rather than expanding the product of the two spatial supports.
template <class Index, class Domain, class Memory>
struct VertexTransferFactors
{
    static constexpr std::size_t corners = std::size_t(1) << Index::rank();
    using Element = typename Domain::discrete_element_type;
    Domain domain;
    using Local = tensor::Tensor<double, ddc::DiscreteDomain<Index>, Kokkos::layout_right, Memory>;
    Kokkos::View<
            double * [Index::mem_size() * Index::mem_size() * corners],
            Kokkos::LayoutLeft,
            Memory>
            weights;

    KOKKOS_FUNCTION static Element sample(
            Element node,
            std::size_t component,
            std::size_t corner,
            int sign)
    {
        tensor::TensorAccessor<Index> accessor;
        auto const natural
                = accessor.canonical_natural_element(ddc::DiscreteElement<Index>(component));
        auto const axes = flat_natural_elem_ids(natural);
        for (std::size_t axis = 0; axis < axes.size(); ++axis)
            ddc::detail::array(node)[axes[axis]] += sign * int((corner >> axis) & 1);
        return node;
    }

    struct UnitSample
    {
        Element node;
        std::size_t component;
        template <class Field, class Point>
        KOKKOS_FUNCTION auto operator()(Field const&, Point point) const
        {
            return tensor::detail::pointwise_tensor<ddc::DiscreteDomain<Index>, Memory>(
                    [&](auto c) {
                        return point == node && c.template uid<Index>() == component ? 1.0 : 0.0;
                    });
        }
    };

    template <bool Projection, class Exec, class Field, class Position>
    static VertexTransferFactors build(
            Exec const& exec,
            Field const& field,
            Position const& position)
    {
        VertexTransferFactors result;
        Domain const domain = field.non_indices_domain();
        result.domain = domain;
        result.weights = decltype(weights)(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "staged_vertex_transfer_factors"),
                domain.size());
        auto const weights = result.weights;
        using Indices = std::conditional_t<
                Index::rank() == 0,
                ddc::TypeSeq<>,
                ddc::to_type_seq_t<tensor::natural_domain_t<Index>>>;
        Kokkos::parallel_for(
                "similie_cache_vertex_transfer_factors",
                Kokkos::RangePolicy<Exec>(exec, 0, domain.size()),
                KOKKOS_LAMBDA(std::size_t node) {
                    (void)weights;
                    (void)field;
                    (void)position;
                    Element const element = stencil_element(domain, node);
                    std::array<double, Index::mem_size()> buffer {};
                    Local local(
                            ddc::ChunkSpan<
                                    double,
                                    ddc::DiscreteDomain<Index>,
                                    Kokkos::layout_right,
                                    Memory>(
                                    buffer.data(),
                                    tensor::TensorAccessor<Index>::domain()));
                    for (std::size_t source = 0; source < Index::mem_size(); ++source)
                        for (std::size_t corner = 0; corner < corners; ++corner) {
                            // Projection support follows the output face; reconstruction
                            // support follows the source face. Probe the canonical operators.
                            if constexpr (!Projection) {
                                VertexFormReconstruction<Indices>::operator()(
                                        Form(local),
                                        field,
                                        position,
                                        element,
                                        UnitSample {sample(element, source, corner, -1), source});
                                for (std::size_t target = 0; target < Index::mem_size(); ++target)
                                    weights(node,
                                            (target * Index::mem_size() + source) * corners
                                                    + corner)
                                            = local.mem(ddc::DiscreteElement<Index>(target));
                            } else {
                                for (std::size_t target = 0; target < Index::mem_size(); ++target) {
                                    VertexFormProjection<Indices>::operator()(
                                            Cochain(local),
                                            field,
                                            position,
                                            element,
                                            UnitSample {
                                                    sample(element, target, corner, 1),
                                                    source});
                                    weights(node,
                                            (target * Index::mem_size() + source) * corners
                                                    + corner)
                                            = local.mem(ddc::DiscreteElement<Index>(target));
                                }
                            }
                        }
                });
        return result;
    }

    template <bool Projection, class Exec, class Output, class Input, class Extrapolation>
    void apply(
            Exec const& exec,
            Output const& output,
            Input const& input,
            Extrapolation const& extrapolation) const
    {
        if (input.non_indices_domain() != domain || output.non_indices_domain() != domain)
            throw std::invalid_argument("Staged vertex transfer domain changed");
        Domain const mesh = domain;
        auto const factors = weights;
        Kokkos::parallel_for(
                Projection ? "staged vertex projection" : "staged vertex reconstruction",
                Kokkos::RangePolicy<Exec>(exec, 0, mesh.size()),
                KOKKOS_LAMBDA(std::size_t node) {
                    Element const element = stencil_element(mesh, node);
                    for (std::size_t target = 0; target < Index::mem_size(); ++target) {
                        double value = 0.;
                        for (std::size_t source = 0; source < Index::mem_size(); ++source)
                            for (std::size_t corner = 0; corner < corners; ++corner) {
                                Element const point = sample(
                                        element,
                                        Projection ? target : source,
                                        corner,
                                        Projection ? 1 : -1);
                                auto const sampled = extrapolation(input, point);
                                value += factors(node,
                                                 (target * Index::mem_size() + source) * corners
                                                         + corner)
                                         * sampled.mem(ddc::DiscreteElement<Index>(source));
                            }
                        output.mem(element, ddc::DiscreteElement<Index>(target)) = value;
                    }
                });
    }

    template <class Extrapolation>
    static constexpr bool periodic
            = std::is_same_v<Extrapolation, tensor::PeriodicExtrapolationRule>;

    // Projection samples physical components at the vertices of an output
    // face. Reconstruction samples input faces meeting an output vertex.
    // In either case the transpose follows the same face in reverse.
    template <
            bool Projection,
            bool Boundary,
            class Exec,
            class Output,
            class Field,
            class Volume,
            class Extrapolation>
    void transpose_pass(
            Exec const& exec,
            Output const& output,
            Field const& field,
            Volume const& volume,
            double scale,
            Extrapolation const& rule) const
    {
        Domain const mesh = domain;
        auto const factors = weights;
        Kokkos::parallel_for(
                Boundary ? "vertex extrapolation adjoint" : "vertex transfer adjoint",
                Kokkos::RangePolicy<Exec>(exec, 0, mesh.size()),
                KOKKOS_LAMBDA(std::size_t node) {
                    // NVCC requires captures before the constexpr branches.
                    (void)rule;
                    (void)output;
                    (void)scale;
                    (void)volume;
                    Element const base = stencil_element(mesh, node);
                    std::array<double, Index::mem_size()> sums {};
                    for (std::size_t face = 0; face < Index::mem_size(); ++face)
                        for (std::size_t corner = Boundary ? 1 : 0; corner < corners; ++corner) {
                            // Gather from the inverse shift. At the boundary, follow
                            // the forward shift to find the extrapolated sample.
                            constexpr int direction = Projection ? 1 : -1;
                            Element point
                                    = sample(base, face, corner, Boundary ? direction : -direction);
                            if constexpr (periodic<Extrapolation>)
                                point = tensor::periodic_element(mesh, point);
                            else if (misc::domain_contains(mesh, point) == Boundary)
                                continue;
                            Element const row = Boundary ? base : point;
                            std::size_t const j = Boundary ? node : stencil_node(mesh, row);
                            double weight = 1.;
                            if constexpr (!std::is_null_pointer_v<Volume>)
                                weight = volume(j);
                            if constexpr (Boundary)
                                sums = {};
                            for (std::size_t component = 0; component < Index::mem_size();
                                 ++component) {
                                std::size_t const source = Projection ? component : face;
                                std::size_t const target = Projection ? face : component;
                                sums[source]
                                        += weight
                                           * factors(
                                                   j,
                                                   (target * Index::mem_size() + source) * corners
                                                           + corner)
                                           * field.mem(row, ddc::DiscreteElement<Index>(target));
                            }
                            if constexpr (Boundary) {
                                tensor::detail::transpose_extrapolation(
                                        rule,
                                        mesh,
                                        point,
                                        [&](Element donor, double fraction) {
                                            for (std::size_t source = Projection ? 0 : face;
                                                 source
                                                 < (Projection ? Index::mem_size() : face + 1);
                                                 ++source) {
                                                ddc::DiscreteElement<Index> const index(source);
                                                Kokkos::atomic_add(
                                                        &output.mem(donor, index),
                                                        scale * fraction * sums[source]);
                                            }
                                        });
                            }
                        }
                    if constexpr (!Boundary)
                        for (std::size_t source = 0; source < Index::mem_size(); ++source)
                            output.mem(base, ddc::DiscreteElement<Index>(source))
                                    = scale * sums[source];
                });
    }

    template <
            bool Projection,
            class Exec,
            class Output,
            class Field,
            class Volume,
            class Extrapolation>
    void adjoint(
            Exec const& exec,
            Output const& output,
            Field const& field,
            Volume const& volume,
            double scale,
            Extrapolation const& rule) const
    {
        if (field.non_indices_domain() != domain || output.non_indices_domain() != domain)
            throw std::invalid_argument("Incompatible vertex transfer domain");
        if constexpr (!std::is_null_pointer_v<Volume>)
            if (volume.size() != domain.size())
                throw std::invalid_argument("Incompatible vertex transfer weights");
        transpose_pass<Projection, false>(exec, output, field, volume, scale, rule);
        // Periodic shifts are permutations. Other rules require a second
        // pass to distribute exterior samples to potentially shared donors.
        if constexpr (!periodic<Extrapolation>)
            transpose_pass<Projection, true>(exec, output, field, volume, scale, rule);
    }
};
} // namespace detail

/** Cache the geometric reconstruction or projection for each requested
 * form index. The boundary rule acts on complete field samples at application
 * time. Position must include the same halo as the uncached transfers.
 * Inputs and outputs must use distinct storage. Rebuild if geometry changes.
 * \important This operator and documentation is fully AI-generated.
 */
template <bool Projection, class Domain, class Memory, class Extrapolation, class... Indices>
class StagedVertexTransfer
{
    template <class Index>
    using Factors = detail::VertexTransferFactors<Index, Domain, Memory>;
    std::tuple<Factors<Indices>...> m_factors;
    Extrapolation m_extrapolation;

    template <class Field>
    using IndexOf
            = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Field::indices_domain_t>>;

public:
    template <class Exec, class Position, class... Fields>
    StagedVertexTransfer(
            Exec const& exec,
            Position const& position,
            Extrapolation const& rule,
            Fields const&... fields)
        : m_factors {Factors<Indices>::template build<Projection>(exec, fields, position)...}
        , m_extrapolation(rule)
    {
        static_assert((std::is_same_v<Indices, IndexOf<Fields>> && ...));
        static_assert(Projection ? (TensorFormType<Fields> && ...) : (CochainType<Fields> && ...));
    }

    template <class Exec, class Output, class Input>
        requires(
                (Projection && CochainType<Output> && TensorFormType<Input>)
                || (!Projection && TensorFormType<Output> && CochainType<Input>))
    void operator()(Exec const& exec, Output const& output, Input const& input) const
    {
        static_assert(std::is_same_v<IndexOf<Output>, IndexOf<Input>>);
        std::get<Factors<IndexOf<Input>>>(m_factors)
                .template apply<Projection>(exec, output, input, m_extrapolation);
    }

    // With no weights this is the Euclidean transpose A^T. Supplying
    // weights computes scale * A^T diag(volume) without a temporary field.
    template <class Exec, class Output, class Input, class Volume = std::nullptr_t>
        requires(
                tensor::detail::has_local_transpose<Extrapolation>
                && ((Projection && TensorFormType<Output> && CochainType<Input>)
                    || (!Projection && CochainType<Output> && TensorFormType<Input>)))
    void adjoint(
            Exec const& exec,
            Output const& output,
            Input const& input,
            Volume const& volume = nullptr,
            double scale = 1.) const
    {
        static_assert(std::is_same_v<IndexOf<Output>, IndexOf<Input>>);
        std::get<Factors<IndexOf<Input>>>(m_factors)
                .template adjoint<Projection>(exec, output, input, volume, scale, m_extrapolation);
    }
};

} // namespace sil::exterior
