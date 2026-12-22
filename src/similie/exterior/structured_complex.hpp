// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <concepts>
#include <limits>
#include <utility>

#include <similie/tensor/tensor_indices/antisymmetric_tensor.hpp>
#include <similie/tensor/tensor_indices/prime.hpp>

#include <Kokkos_Core.hpp>

namespace sil::exterior {

// The orientation and layout of a control cochain are independent of
// the field allocation and of the choice of basis along each axis.
template <class Space>
concept DiscreteFormSpaceConcept
        = requires(Space const& space, int c, std::array<int, Space::dimension> const& index) {
              { Space::components } -> std::convertible_to<int>;
              { Space::mask(c) } -> std::convertible_to<int>;
              { space.size() } -> std::convertible_to<int>;
              { space.row(c, index) } -> std::convertible_to<int>;
          };

// Use the same canonical ordering as all other antisymmetric tensors.
namespace detail {
template <std::size_t... D, std::size_t... I>
auto form_index(std::index_sequence<D...>, std::index_sequence<I...>)
        -> tensor::TensorAntisymmetricIndex<tensor::prime<
                tensor::TensorNaturalIndex<std::integral_constant<std::size_t, D>...>,
                I>...>;

KOKKOS_FUNCTION inline int periodic_index(int index, int period)
{
    int const remainder = index % period;
    return remainder < 0 ? remainder + period : remainder;
}

// Match the spanned directions across different component orderings.
template <DiscreteFormSpaceConcept Space>
KOKKOS_FUNCTION constexpr int component_for_mask(int mask)
{
    for (int c = 0; c < Space::components; ++c)
        if (Space::mask(c) == mask)
            return c;
    Kokkos::abort("No form component spans the requested directions");
}

// Delete each oriented axis in turn. Its two endpoints have opposite
// signs. The lower space identifies seams and omits collapsed cells.
template <DiscreteFormSpaceConcept Lower, class Action>
KOKKOS_FUNCTION void oriented_boundary(
        Lower const& lower,
        int mask,
        std::array<int, Lower::dimension> index,
        double sign,
        Action const& visit)
{
    for (int d = 0; d < Lower::dimension; ++d) {
        if (!(mask & (1 << d)))
            continue;
        int const component = component_for_mask<Lower>(mask ^ (1 << d));
        int const low = lower.row(component, index);
        if (low >= 0)
            visit(low, -sign);
        ++index[d];
        int const high = lower.row(component, index);
        if (high >= 0)
            visit(high, sign);
        --index[d];
        sign = -sign;
    }
}

} // namespace detail

/** Compact cochain layout on a tensor product of intervals and circles.
 * Each component occupies one block. Its bit mask lists the directions of
 * the oriented cell in ascending order. An interval has one more vertex
 * than edge, while a circle identifies its last vertex with its first.
 * \important This operator and documentation is fully AI-generated.
 */
template <int Dimension>
struct TensorProductComplex
{
    static_assert(Dimension > 0 && Dimension < std::numeric_limits<int>::digits);
    using Index = std::array<int, Dimension>;
    Index cells;
    std::array<bool, Dimension> periodic;

    template <int K>
    struct Space
    {
        static_assert(K >= 0 && K <= Dimension);
        static constexpr int dimension = Dimension;
        using ComponentIndex = decltype(detail::form_index(
                std::make_index_sequence<Dimension> {},
                std::make_index_sequence<K> {}));
        static constexpr int components = ComponentIndex::mem_size();
        Index cells;
        std::array<bool, Dimension> periodic;

        KOKKOS_FUNCTION static constexpr int mask(int component)
        {
            int result = 0;
            for (auto d : ComponentIndex::mem_id_to_canonical_natural_ids(component))
                result |= 1 << d;
            return result;
        }
        KOKKOS_FUNCTION constexpr int extent(int component, int d) const
        {
            return cells[d] + int(!periodic[d] && !(mask(component) & (1 << d)));
        }
        KOKKOS_FUNCTION constexpr int offset(int component) const
        {
            int result = 0;
            for (int c = 0; c < component; ++c) {
                int count = 1;
                for (int d = 0; d < Dimension; ++d)
                    count *= extent(c, d);
                result += count;
            }
            return result;
        }
        KOKKOS_FUNCTION constexpr int size() const
        {
            return offset(components);
        }
        KOKKOS_FUNCTION int row(int component, Index const& index) const
        {
            int row = 0;
            for (int d = Dimension - 1; d >= 0; --d) {
                int const n = extent(component, d);
                int const i = periodic[d] ? detail::periodic_index(index[d], n) : index[d];
                KOKKOS_ASSERT(i >= 0 && i < n);
                row = row * n + i;
            }
            return offset(component) + row;
        }
    };

    template <int K>
    KOKKOS_FUNCTION constexpr Space<K> space() const
    {
        return {cells, periodic};
    }

    // Visit each signed incidence once, for both D and its transpose.
    template <int K, class Action>
    KOKKOS_FUNCTION void boundary(int row, Action const& visit) const
    {
        Space<K + 1> const upper = space<K + 1>();
        Space<K> const lower = space<K>();
        int c = 0;
        while (c + 1 < upper.components && row >= upper.offset(c + 1))
            ++c;
        row -= upper.offset(c);
        Index index {};
        for (int d = 0; d < Dimension; ++d) {
            index[d] = row % upper.extent(c, d);
            row /= upper.extent(c, d);
        }
        detail::oriented_boundary(lower, upper.mask(c), index, 1., visit);
    }
};

enum class GridTopology3D { Open, Cylindrical };

// Edges use their direction as component. Faces use the cyclic normal
// convention (yz,zx,xy). A negative row denotes a collapsed or absent cell.
struct StructuredComplex3D
{
    int nx, ny, nz;
    GridTopology3D topology;
    std::array<bool, 3> periodic_axes {};

    KOKKOS_FUNCTION bool periodic(int axis) const
    {
        return periodic_axes[axis] || (axis == 2 && cylindrical());
    }

    KOKKOS_FUNCTION int canonical_index(int d, int index) const
    {
        if (!periodic(d))
            return index;
        return detail::periodic_index(index, (d == 0 ? nx : d == 1 ? ny : nz) - 1);
    }

    KOKKOS_FUNCTION bool on_axis(int radial_index, int mask) const
    {
        return cylindrical() && radial_index == 0 && !(mask & 1);
    }

    KOKKOS_FUNCTION int size() const
    {
        return 3 * nx * ny * nz;
    }
    KOKKOS_FUNCTION bool cylindrical() const
    {
        return topology == GridTopology3D::Cylindrical;
    }

    template <int Degree>
    struct Space;

    template <int Degree>
    KOKKOS_FUNCTION Space<Degree> space() const
    {
        return {*this};
    }

    template <int K, class Action>
    KOKKOS_FUNCTION void boundary(int index, Action const& visit) const
    {
        if (!active<K + 1>(index))
            return;
        constexpr int count = Space<K + 1>::components;
        int const n = index / count, axis = index % count;
        // The middle cyclic face is zx, opposite to the ordered xz.
        // Its sign enters both the boundary of a face and that of a volume.
        detail::oriented_boundary(
                space<K>(),
                Space<K + 1>::mask(axis),
                {n % nx, n / nx % ny, n / (nx * ny)},
                K + 1 == 2 && axis == 1 ? -1. : 1.,
                [&](int lower, double sign) {
                    visit(lower, K == 2 && lower % Space<K>::components == 1 ? -sign : sign);
                });
    }

    template <int Degree>
    KOKKOS_FUNCTION int row(int axis, int i, int j, int k) const
    {
        i = canonical_index(0, i);
        j = canonical_index(1, j);
        k = canonical_index(2, k);
        int const mask = Space<Degree>::mask(axis);
        if (on_axis(i, mask)) {
            // On the axis an angular span collapses. All angular copies
            // of a vertex or an axial edge represent a single cell.
            if (mask & 4)
                return -1;
            k = 0;
        }
        int const node[] = {i, j, k}, extent[] = {nx, ny, nz};
        for (int d = 0; d < 3; ++d) {
            bool const spans = mask & (1 << d);
            if (node[d] < 0 || node[d] + int(spans) >= extent[d])
                return -1;
        }
        return Space<Degree>::components * (i + nx * (j + ny * k)) + axis;
    }
    template <int Degree>
    KOKKOS_FUNCTION bool active(int index) const
    {
        constexpr int count = Space<Degree>::components;
        int const n = index / count;
        return row<Degree>(index % count, n % nx, n / nx % ny, n / (nx * ny)) == index;
    }
};

// The padded layout interleaves three edge or face components per node.
// Its size includes inactive slots. Only canonical rows carry coefficients.
template <int Degree>
struct StructuredComplex3D::Space
{
    static_assert(Degree >= 0 && Degree <= 3);
    static constexpr int dimension = 3;
    static constexpr int components = Degree == 0 || Degree == dimension ? 1 : 3;
    StructuredComplex3D grid;

    KOKKOS_FUNCTION static constexpr int mask(int axis)
    {
        if constexpr (Degree == 0)
            return 0;
        if constexpr (Degree == dimension)
            return 7;
        return Degree == 1 ? 1 << axis : 7 ^ (1 << axis);
    }
    KOKKOS_FUNCTION int size() const
    {
        return components * grid.nx * grid.ny * grid.nz;
    }
    KOKKOS_FUNCTION int row(int axis, std::array<int, 3> const& index) const
    {
        return grid.row<Degree>(axis, index[0], index[1], index[2]);
    }
};

static_assert(DiscreteFormSpaceConcept<StructuredComplex3D::Space<0>>);
static_assert(DiscreteFormSpaceConcept<StructuredComplex3D::Space<1>>);
static_assert(DiscreteFormSpaceConcept<StructuredComplex3D::Space<2>>);
static_assert(DiscreteFormSpaceConcept<StructuredComplex3D::Space<3>>);
} // namespace sil::exterior
