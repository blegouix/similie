// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>

#include <similie/exterior/form.hpp>
#include <similie/exterior/reduction_and_reconstruction/reduction_and_reconstruction.hpp>
#include <similie/tensor/metric.hpp>
#include <similie/tensor/tensor_indices/dummy_index.hpp>
#include <similie/tensor/tensor_indices/full_tensor.hpp>
#include <similie/tensor/tensor_prod.hpp>

namespace sil::exterior {

template <tensor::TensorNatIndex VelocityIndex, tensor::TensorIndex FormIndex>
struct InteriorProduct
{
    // Insert the metric dual of a velocity one-form. The caller supplies the
    // inverse metric, so this definition also applies in nonorthogonal frames.
    template <
            TensorFormType Output,
            TensorFormType Velocity,
            TensorFormType Input,
            misc::Specialization<tensor::Tensor> InverseMetric,
            class Element>
        requires(
                form_degree_v<Velocity> == 1 && form_degree_v<Output> + 1 == FormIndex::rank()
                && std::is_same_v<
                        typename Input::accessor_t::natural_domain_t,
                        tensor::natural_domain_t<FormIndex>>)
    KOKKOS_FUNCTION void operator()(
            Output const& output,
            Velocity const& velocity,
            Input const& input,
            InverseMetric const& inverse_metric,
            Element element) const
    {
        using VelocityStorageIndex = ddc::
                type_seq_element_t<0, ddc::to_type_seq_t<typename Velocity::indices_domain_t>>;
        using Contracted
                = tensor::Covariant<tensor::prime<tensor::uncharacterize_t<VelocityIndex>>>;
        std::array<double, VelocityIndex::mem_size()> storage {};
        tensor::Tensor vector(
                ddc::ChunkSpan<
                        double,
                        ddc::DiscreteDomain<tensor::TensorFullIndex<VelocityIndex>>,
                        Kokkos::layout_right,
                        typename Input::memory_space>(
                        storage.data(),
                        tensor::TensorAccessor<tensor::TensorFullIndex<VelocityIndex>>::domain()));
        tensor::tensor_prod(
                vector,
                tensor::relabelize_metric<VelocityIndex, tensor::upper_t<Contracted>>(
                        inverse_metric[element]),
                tensor::relabelize_index_of<VelocityStorageIndex, Contracted>(
                        velocity.coefficients()));
        operator()(output, vector, input);
    }

    template <
            TensorFormType Output,
            misc::Specialization<tensor::Tensor> Vector,
            TensorFormType Input>
        requires(
                form_degree_v<Output> + 1 == FormIndex::rank()
                && std::is_same_v<
                        typename Input::accessor_t::natural_domain_t,
                        tensor::natural_domain_t<FormIndex>>)
    KOKKOS_FUNCTION void operator()(Output const& output, Vector const& vector, Input const& input)
            const
    {
        static_assert(FormIndex::rank() > 0);
        static_assert(std::is_same_v<
                      typename Input::accessor_t::natural_domain_t,
                      tensor::natural_domain_t<FormIndex>>);
        static_assert([]<class... Index>(ddc::TypeSeq<Index...>) {
            return (Index::rank() + ... + 0) == FormIndex::rank() - 1;
        }(ddc::to_type_seq_t<typename Output::indices_domain_t>()));
        static_assert(Output::non_indices_domain_t::rank() == 0);
        static_assert(Input::non_indices_domain_t::rank() == 0);
        static_assert(Vector::non_indices_domain_t::rank() == 0);
        static_assert(
                std::is_same_v<typename VelocityIndex::character, tensor::ContravariantCharacter>);
        // A one-slot full index selects the characterized contraction overload
        // for one-forms as well as higher-degree forms.
        using VectorStorageIndex
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Vector::indices_domain_t>>;
        tensor::relabelize_index_of_t<
                Vector,
                VectorStorageIndex,
                tensor::TensorFullIndex<VelocityIndex>> const insertion
                = tensor::relabelize_index_of<
                        VectorStorageIndex,
                        tensor::TensorFullIndex<VelocityIndex>>(vector);
        if constexpr (FormIndex::rank() == 1) {
            tensor::Tensor scalar(
                    ddc::ChunkSpan<
                            typename Output::element_type,
                            ddc::DiscreteDomain<>,
                            typename Output::layout_type,
                            typename Output::
                                    memory_space>(output.data_handle(), ddc::DiscreteDomain<>()));
            tensor::tensor_prod(scalar, insertion, input.coefficients());
        } else {
            tensor::tensor_prod(output.coefficients(), insertion, input.coefficients());
        }
    }
};

namespace detail {
template <class Slots>
struct ArrayInsertion;

template <class First, class... Rest>
struct ArrayInsertion<ddc::DiscreteDomain<First, Rest...>>
{
    using Vector = tensor::Contravariant<First>;
    using Input
            = reduction_index_t<ddc::TypeSeq<tensor::Covariant<First>, tensor::Covariant<Rest>...>>;
    using Output = reduction_index_t<ddc::TypeSeq<tensor::Covariant<Rest>...>>;

    template <class Index, class Memory>
    KOKKOS_FUNCTION static auto view(double* data)
    {
        return tensor::Tensor(
                ddc::ChunkSpan<
                        double,
                        ddc::DiscreteDomain<Index>,
                        Kokkos::layout_right,
                        Memory>(data, tensor::TensorAccessor<Index>::domain()));
    }

    template <class Memory>
    KOKKOS_FUNCTION static auto apply(
            std::array<double, Vector::mem_size()> vector,
            std::array<double, Input::mem_size()> coefficients)
    {
        // The array representation of a 3D two-form uses cyclic order
        // (yz,zx,xy). Tensor storage orders the slots as (xy,xz,yz).
        if constexpr (Vector::mem_size() == 3 && Input::rank() == 2)
            coefficients = {coefficients[2], -coefficients[1], coefficients[0]};
        Form<std::array<double, Output::mem_size()>> result {};
        InteriorProduct<Vector, Input> {}(
                Form(view<Output, Memory>(result.data())),
                view<tensor::TensorFullIndex<Vector>, Memory>(vector.data()),
                Form(view<Input, Memory>(coefficients.data())));
        if constexpr (Output::rank() == 0)
            return Form<double>(result[0]);
        else if constexpr (Vector::mem_size() == 3 && Output::rank() == 2)
            return Form<std::array<double, 3>> {result[2], -result[1], result[0]};
        else
            return result;
    }
};
} // namespace detail

/** Insert a contravariant vector into an array-backed k-form. The vector
 * components must already be raised. Specify k explicitly since the number
 * of coefficients alone cannot distinguish complementary degrees.
 * Coefficients follow increasing multi-indices, except for the cyclic
 * (yz,zx,xy) convention used by the physics models for 3D two-forms.
 * \important This operator and documentation is fully AI-generated.
 */
template <std::size_t Degree, std::size_t Dimension, std::size_t Size>
    requires(
            Degree > 0 && Degree <= Dimension
            && Size == misc::binomial_coefficient(Dimension, Degree))
KOKKOS_FUNCTION auto interior_product(
        std::array<double, Dimension> const& vector,
        Form<std::array<double, Size>> const& form)
{
    using Insertion = detail::ArrayInsertion<
            tensor::natural_domain_t<tensor::dummy_index_t<Dimension, Degree>>>;
    KOKKOS_IF_ON_HOST(
            (return Insertion::template apply<Kokkos::HostSpace>(vector, form.coefficients());))
    KOKKOS_IF_ON_DEVICE(
            (return Insertion::template apply<Kokkos::DefaultExecutionSpace::
                                                      memory_space>(vector, form.coefficients());))
}
} // namespace sil::exterior
