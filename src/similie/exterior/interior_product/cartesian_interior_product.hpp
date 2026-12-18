// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once
#include <similie/tensor/tensor_indices/antisymmetric_tensor.hpp>

#include "interior_product.hpp"

namespace sil::exterior {
namespace detail {
struct CartesianInsertion
{
    struct X
    {
    };
    struct Y
    {
    };
    struct Z
    {
    };
    struct First : tensor::TensorNaturalIndex<X, Y, Z>
    {
    };
    struct Second : tensor::TensorNaturalIndex<X, Y, Z>
    {
    };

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
    KOKKOS_FUNCTION static Form<std::array<double, 3>> apply(
            Form<std::array<double, 3>> velocity,
            Form<std::array<double, 3>> const& induction)
    {
        using Vector = tensor::Contravariant<First>;
        using Result = tensor::Covariant<Second>;
        using Two = tensor::TensorAntisymmetricIndex<tensor::Covariant<First>, Result>;
        // Convert cyclic (yz,zx,xy) storage to increasing (xy,xz,yz) indices.
        std::array<double, 3> coefficients {induction[2], -induction[1], induction[0]};
        Form<std::array<double, 3>> result {};
        InteriorProduct<Vector, Two> {}(
                Form(view<Result, Memory>(result.data())),
                view<tensor::TensorFullIndex<Vector>, Memory>(velocity.data()),
                Form(view<Two, Memory>(coefficients.data())));
        return result;
    }
};
} // namespace detail

/** Insert the Euclidean dual of a Cartesian one-form in a two-form
 * stored in cyclic order (yz,zx,xy). In vector notation this is B cross u.
 * \important This operator and documentation is fully AI-generated.
 */
KOKKOS_INLINE_FUNCTION Form<std::array<double, 3>> cartesian_interior_product(
        Form<std::array<double, 3>> const& velocity,
        Form<std::array<double, 3>> const& induction)
{
    KOKKOS_IF_ON_HOST(
            (return detail::CartesianInsertion::apply<Kokkos::HostSpace>(velocity, induction);))
    KOKKOS_IF_ON_DEVICE(
            (return detail::CartesianInsertion::apply<
                            Kokkos::DefaultExecutionSpace::memory_space>(velocity, induction);))
}
} // namespace sil::exterior
