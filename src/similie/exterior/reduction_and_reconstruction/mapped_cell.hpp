// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/form.hpp>

namespace sil::exterior {

// Tangent columns are derivatives of the physical position with respect
// to the logical coordinates. A one-form transforms by the inverse transpose.
struct MapSample2D
{
    using Vector = std::array<double, 2>;
    std::array<Vector, 2> tangent {};

    KOKKOS_FUNCTION double jacobian_determinant() const
    {
        return tangent[0][0] * tangent[1][1] - tangent[1][0] * tangent[0][1];
    }
    KOKKOS_FUNCTION Vector pushforward(Vector const& logical) const
    {
        double const det = jacobian_determinant();
        return {(logical[0] * tangent[1][1] - logical[1] * tangent[0][1]) / det,
                (logical[1] * tangent[0][0] - logical[0] * tangent[1][0]) / det};
    }
    template <int K, class Value>
    KOKKOS_FUNCTION Value pairing(Value value) const
    {
        static_assert(K >= 0 && K <= 2);
        double const measure = Kokkos::abs(jacobian_determinant());
        if constexpr (K == 1) {
            Vector const physical = pushforward(value);
            value[0] = physical[0] * tangent[1][1] - physical[1] * tangent[1][0];
            value[1] = physical[1] * tangent[0][0] - physical[0] * tangent[0][1];
            if (jacobian_determinant() < 0.) {
                value[0] = -value[0];
                value[1] = -value[1];
            }
        } else if constexpr (K == 0)
            value[0] *= measure;
        else
            value[0] /= measure;
        return value;
    }
};

// Columns of DF and its cofactor matrix. Two-forms use cyclic (yz,zx,xy) order.
struct MapSample3D
{
    using Vector = std::array<double, 3>;
    using Field = Form<Vector>;
    using Scalar = Form<std::array<double, 1>>;
    Vector position {};
    std::array<Vector, 3> tangent {}, cofactor {};
    double determinant = 0.;

    // Corner bits encode upper endpoints. Accumulate either physical
    // positions or displacements added to an affine background map.
    KOKKOS_FUNCTION void add_corner(
            int corner,
            Vector const& u,
            Vector const& widths,
            Vector const& vertex)
    {
        Vector w;
        for (int d = 0; d < 3; ++d)
            w[d] = corner & (1 << d) ? u[d] : 1. - u[d];
        for (int i = 0; i < 3; ++i) {
            position[i] += vertex[i] * w[0] * w[1] * w[2];
            for (int d = 0; d < 3; ++d)
                tangent[d][i] += vertex[i] * (corner & (1 << d) ? 1. : -1.) * w[(d + 1) % 3]
                                 * w[(d + 2) % 3] / widths[d];
        }
    }

    KOKKOS_FUNCTION void finish()
    {
        determinant = 0.;
        for (int a = 0; a < 3; ++a) {
            auto const& b = tangent[(a + 1) % 3];
            auto const& c = tangent[(a + 2) % 3];
            for (int i = 0; i < 3; ++i)
                cofactor[a][i] = b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3];
            determinant += tangent[0][a] * cofactor[0][a];
        }
    }

    KOKKOS_FUNCTION double jacobian_determinant() const
    {
        return determinant;
    }

    // Convert ordered two-forms (xy,xz,yz) to the cyclic convention
    // for the pullback. The change of basis is its own transpose.
    template <int K, class Value>
    KOKKOS_FUNCTION static Value change_order(Value const& value)
    {
        if constexpr (K == 2)
            return Value {value[2], -value[1], value[0]};
        else
            return value;
    }

    template <int K, class Value>
    KOKKOS_FUNCTION Value pairing(Value value, bool inverse = false) const
    {
        static_assert(K >= 0 && K <= 3);
        if constexpr (K == 0 || K == 3)
            value[0] *= (K == 0) != inverse ? Kokkos::abs(determinant)
                                            : 1. / Kokkos::abs(determinant);
        else {
            value = change_order<K>(value);
            // In cyclic coordinates G_2 = G_1^{-1}.
            value = inverse ? pullback<K>(pushforward<3 - K>(value))
                            : pullback<3 - K>(pushforward<K>(value));
            if (determinant < 0.)
                for (double& component : value)
                    component = -component;
            value = change_order<K>(value);
        }
        return value;
    }

    // Transform ordered tensor components to a physical form, or apply
    // the volume-weighted transpose to a physical test load. In cyclic
    // coordinates |det J| (pushforward_k)^T is the complementary pullback
    // for a positively oriented cell.
    template <int K, bool Adjoint>
    KOKKOS_FUNCTION void transform(double const* input, double* output) const
    {
        static_assert(K >= 0 && K <= 3);
        if constexpr (K == 0 || K == 3) {
            output[0] = pushforward<K>(input[0]) * (Adjoint ? Kokkos::abs(determinant) : 1.);
        } else {
            Field value {input[0], input[1], input[2]};
            value = change_order<K>(value);
            if constexpr (Adjoint) {
                value = pullback<3 - K>(value);
                if (determinant < 0.)
                    for (double& v : value)
                        v = -v;
            } else
                value = pushforward<K>(value);
            value = change_order<K>(value);
            for (int i = 0; i < 3; ++i)
                output[i] = value[i];
        }
    }

    // Adapter for interleaved components in tensor storage.
    template <int K>
    KOKKOS_FUNCTION void star(double* data, bool inverse = false) const
    {
        Form<std::array<double, K == 0 || K == 3 ? 1 : 3>> value;
        for (std::size_t i = 0; i < value.size(); ++i)
            value[i] = data[i];
        value = pairing<K>(value, inverse);
        for (std::size_t i = 0; i < value.size(); ++i)
            data[i] = value[i];
    }

    KOKKOS_FUNCTION double inverse_jacobian(int logical, int physical) const
    {
        return cofactor[logical][physical] / determinant;
    }
    KOKKOS_FUNCTION double metric(int a, int b) const
    {
        double g = 0.;
        for (int i = 0; i < 3; ++i)
            g += tangent[a][i] * tangent[b][i];
        return g;
    }

    // One row of the pullback in cyclic coordinates. A dual integral
    // needs just the row corresponding to its oriented cell.
    template <int Degree>
    KOKKOS_FUNCTION auto pullback_row(int component) const
    {
        static_assert(Degree >= 0 && Degree <= 3);
        if constexpr (Degree == 0 || Degree == 3)
            return Scalar {Degree == 0 ? 1. : determinant};
        else
            return Field(Degree == 1 ? tangent[component] : cofactor[component]);
    }

    template <int Degree>
    KOKKOS_FUNCTION Field pullback(Field const& physical) const
    {
        static_assert(Degree == 1 || Degree == 2);
        Field result {};
        for (int a = 0; a < 3; ++a)
            result[a] = coefficient_pairing(pullback_row<Degree>(a), physical);
        return result;
    }

    template <int Degree>
    KOKKOS_FUNCTION Field pushforward(Field const& logical) const
    {
        static_assert(Degree == 1 || Degree == 2);
        Field result {};

        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < 3; ++i)
                result[i] += (Degree == 1 ? inverse_jacobian(a, i) : tangent[a][i] / determinant)
                             * logical[a];
        return result;
    }

    template <int Degree>
    KOKKOS_FUNCTION double pullback(double physical) const
    {
        static_assert(Degree == 0 || Degree == 3);
        return Degree == 0 ? physical : physical * determinant;
    }
    template <int Degree>
    KOKKOS_FUNCTION double pushforward(double logical) const
    {
        static_assert(Degree == 0 || Degree == 3);
        return Degree == 0 ? logical : logical / determinant;
    }
    template <int Degree>
    KOKKOS_FUNCTION Scalar pullback(Scalar const& physical) const
    {
        return {pullback<Degree>(physical[0])};
    }
    template <int Degree>
    KOKKOS_FUNCTION Scalar pushforward(Scalar const& logical) const
    {
        return {pushforward<Degree>(logical[0])};
    }
};

// Corner bits encode the local x, y and z indices. Coincident corners
// are allowed on a collapsed face, never at interior quadrature points.
struct MappedCell3D
{
    std::array<MapSample3D::Vector, 8> vertices;
    KOKKOS_FUNCTION MapSample3D
    operator()(MapSample3D::Vector const& u, MapSample3D::Vector const& widths) const
    {
        MapSample3D sample {};
        for (int n = 0; n < 8; ++n)
            sample.add_corner(n, u, widths, vertices[n]);
        sample.finish();
        return sample;
    }
};

// Finite-volume divergence on extruded cells. The cofactor at a face
// centre is its oriented area vector. Shared faces use the same trace.
template <class ReadTensor>
std::array<double, 3> cylindrical_divergence(
        MappedCell3D const& cell,
        std::array<std::size_t, 3> index,
        std::array<std::size_t, 3> const& shape,
        ReadTensor const& tensor)
{
    std::array<double, 3> result {};
    auto const& local = tensor(index);
    double const volume = cell({.5, .5, .5}, {1., 1., 1.}).determinant;
    for (int d = 0; d < 3; ++d)
        for (int side = 0; side < 2; ++side) {
            std::array<double, 3> u {.5, .5, .5};
            u[d] = side;
            auto const normal = cell(u, {1., 1., 1.}).cofactor[d];
            auto neighbor = index;
            if (d == 2)
                neighbor[d] = (index[d] + shape[d] + 2 * side - 1) % shape[d];
            else if (side ? index[d] + 1 < shape[d] : index[d] > 0)
                neighbor[d] = side ? index[d] + 1 : index[d] - 1;
            auto const& other = tensor(neighbor);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    int const component = i == j ? i : i + j + 2;
                    result[i] += (side ? .5 : -.5) * normal[j]
                                 * (local[component] + other[component]) / volume;
                }
        }
    return result;
}

} // namespace sil::exterior
