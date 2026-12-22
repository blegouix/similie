// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <ddc/ddc.hpp>

#include <similie/exterior/quadrature/quadrature.hpp>

namespace sil::feec {

/** Inverse of a positive definite banded mass along one tensor-product axis.
 * Store M(i,j) at (i,i-j) for j <= i. Each optional column of C represents
 * a homogeneous constraint C^T u = 0 on the coefficients. For M = L L^T,
 * orthonormalize L^-1 C into Q once, then apply L^-T (I - Q Q^T) L^-1
 * independently on each line. No boundary or basis information is needed.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Space>
class BandedMassInverse
{
    Kokkos::View<double**, Space> m_lower, m_columns;

public:
    using Matrix = Kokkos::
            View<double**, typename Kokkos::View<double**, Space>::array_layout, Kokkos::HostSpace>;

    BandedMassInverse() = default;

    // Factor the host assembly buffers in place before transferring them.
    explicit BandedMassInverse(Matrix const& lower, Matrix const& columns = {})
    {
        int const n = lower.extent_int(0), width = lower.extent_int(1) - 1;
        int const count = columns.extent_int(1);
        if (!n || width < 0 || count > n || (count && columns.extent_int(0) != n))
            throw std::invalid_argument("Invalid banded mass dimensions");
        for (int i = 0; i < n; ++i)
            for (int j = std::max(0, i - width); j <= i; ++j) {
                double entry = lower(i, i - j);
                for (int k = std::max(0, i - width); k < j; ++k)
                    entry -= lower(i, i - k) * lower(j, j - k);
                if (i == j && !(entry > 0.))
                    throw std::invalid_argument("Mass matrix is not positive definite");
                lower(i, i - j) = i == j ? std::sqrt(entry) : entry / lower(j, 0);
            }
        for (int c = 0; c < count; ++c) {
            for (int i = 0; i < n; ++i) {
                for (int d = 1; d <= width && d <= i; ++d)
                    columns(i, c) -= lower(i, d) * columns(i - d, c);
                columns(i, c) /= lower(i, 0);
            }
            double initial = 0.;
            for (int i = 0; i < n; ++i)
                initial += columns(i, c) * columns(i, c);
            for (int j = 0; j < c; ++j) {
                double dot = 0.;
                for (int i = 0; i < n; ++i)
                    dot += columns(i, j) * columns(i, c);
                for (int i = 0; i < n; ++i)
                    columns(i, c) -= dot * columns(i, j);
            }
            double norm = 0.;
            for (int i = 0; i < n; ++i)
                norm += columns(i, c) * columns(i, c);
            double const tolerance = n * std::numeric_limits<double>::epsilon();
            if (!(norm > tolerance * tolerance * initial))
                throw std::invalid_argument("Dependent mass constraints");
            for (int i = 0; i < n; ++i)
                columns(i, c) /= std::sqrt(norm);
        }
        m_lower = Kokkos::create_mirror_view_and_copy(Space(), lower);
        if (count)
            m_columns = Kokkos::create_mirror_view_and_copy(Space(), columns);
    }

    template <class Axis, int Width, int Count = 0, class Exec, class Field>
    void solve(Exec const& exec, Field const& field) const
    {
        static_assert(Width >= 0 && Count >= 0);
        auto const lower = m_lower, columns = m_columns;
        int const n = lower.extent_int(0);
        if (!n || field.domain().template extent<Axis>() != n || lower.extent_int(1) != Width + 1
            || columns.extent_int(1) != Count)
            throw std::invalid_argument("Incompatible banded mass solve");
        ddc::DiscreteElement<Axis> const origin(field.domain().front());
        auto const lines = ddc::remove_dims_of<Axis>(field.domain());
        ddc::parallel_for_each(
                "banded mass solve",
                exec,
                lines,
                KOKKOS_LAMBDA(typename decltype(lines)::discrete_element_type line) {
                    auto const at = [&](int i) -> double& {
                        return field(line, origin + ddc::DiscreteVector<Axis>(i));
                    };
                    std::array<double, Count> projection {};
                    for (int i = 0; i < n; ++i) {
                        double value = at(i);
                        for (int d = 1; d <= Width && d <= i; ++d)
                            value -= lower(i, d) * at(i - d);
                        at(i) = value / lower(i, 0);
                        for (int c = 0; c < Count; ++c)
                            projection[c] += at(i) * columns(i, c);
                    }
                    for (int i = n - 1; i >= 0; --i) {
                        double value = at(i);
                        for (int c = 0; c < Count; ++c)
                            value -= projection[c] * columns(i, c);
                        for (int d = 1; d <= Width && i + d < n; ++d)
                            value -= lower(i + d, d) * at(i + d);
                        at(i) = value / lower(i, 0);
                    }
                });
    }
};

/** Assemble the mass and derivative pairings for an open line of unit cells.
 * The evaluator supplies local nodal values and derivatives in cell units.
 * The physical cell measure cancels in the scalar mass solve. Only the two
 * derivatives in the stiffness matrix contribute inverse spacing factors.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Space, int Width, int Constraints = 0>
struct BandedGram
{
    static constexpr int width = Width;
    Kokkos::View<double** [2], Space> bands;
    BandedMassInverse<Space> inverse;
    Kokkos::View<double*, Space> diagonal;

    template <exterior::QuadratureConcept Rule, class Evaluate>
    BandedGram(
            int n,
            int cells,
            double spacing,
            Rule const& rule,
            Evaluate const& evaluate,
            typename BandedMassInverse<Space>::Matrix const& columns = {},
            Kokkos::View<double*, Kokkos::HostSpace> const& lumped = {})
    {
        if (cells < 1 || n < 2 || !(spacing > 0.) || columns.extent_int(1) != Constraints
            || (lumped.size() && (Constraints || lumped.extent_int(0) != n)))
            throw std::invalid_argument("Invalid line Gram parameters");
        bands = decltype(bands)("mass and stiffness", n, 2 * Width + 1);
        auto host = Kokkos::create_mirror_view(bands);
        for (int cell = 0; cell < cells; ++cell)
            for (std::size_t q = 0; q < Rule::size; ++q) {
                auto const line = evaluate(cell, rule.point(q)[0]);
                int const count = line.count(false);
                if (line.first < 0 || line.first + count > n || count < 1 || count > Width + 1)
                    throw std::invalid_argument("Basis support exceeds the Gram bands");
                for (int i = 0; i < count; ++i)
                    for (int j = 0; j < count; ++j) {
                        host(line.first + i, Width + j - i, 0)
                                += rule.weight(q) * line.value(i, false) * line.value(j, false);
                        host(line.first + i, Width + j - i, 1) += rule.weight(q) * line.gradient(i)
                                                                  * line.gradient(j)
                                                                  / (spacing * spacing);
                    }
            }
        if (lumped.size()) {
            for (int i = 0; i < n; ++i)
                if (!(lumped(i) > 0.))
                    throw std::invalid_argument("Nonpositive lumped mass");
            diagonal = Kokkos::create_mirror_view_and_copy(Space(), lumped);
        } else {
            typename BandedMassInverse<Space>::Matrix lower("mass", n, Width + 1);
            for (int i = 0; i < n; ++i)
                for (int d = 0; d <= Width && d <= i; ++d)
                    lower(i, d) = host(i, Width - d, 0);
            inverse = BandedMassInverse<Space>(lower, columns);
        }
        Kokkos::deep_copy(bands, host);
    }

    template <class Axis, class Exec, class Field>
    void solve(Exec const& exec, Field const& field) const
    {
        if (!diagonal.size()) {
            inverse.template solve<Axis, Width, Constraints>(exec, field);
            return;
        }
        if (field.domain().template extent<Axis>() != diagonal.extent_int(0))
            throw std::invalid_argument("Incompatible lumped mass solve");
        auto const weights = diagonal;
        int const first = field.domain().front().template uid<Axis>();
        ddc::parallel_for_each(
                "diagonal mass solve",
                exec,
                field.domain(),
                KOKKOS_LAMBDA(typename Field::discrete_element_type node) {
                    field(node) /= weights(node.template uid<Axis>() - first);
                });
    }
};

/** Apply Kx tensor My + Mx tensor Ky in coefficient coordinates.
 * Both axes own their basis support and boundary closure independently.
 * \important This operator and documentation is fully AI-generated.
 */
template <class XLine, class YLine>
struct TensorProductGradientGram
{
    XLine x;
    YLine y;

    template <class Exec, class X, class Y, class Layout, class Space>
    void solve_mass(
            Exec const& exec,
            ddc::ChunkSpan<double, ddc::DiscreteDomain<X, Y>, Layout, Space> const& field) const
    {
        x.template solve<X>(exec, field);
        y.template solve<Y>(exec, field);
    }

    template <class Exec, class X, class Y, class Layout, class Space, class Output>
    void operator()(
            Exec const& exec,
            ddc::ChunkSpan<double const, ddc::DiscreteDomain<X, Y>, Layout, Space> input,
            Output const& output) const
    {
        auto const mx = x.bands, my = y.bands;
        constexpr int px = XLine::width, py = YLine::width;
        if (input.data_handle() == output.data_handle() || input.domain() != output.domain()
            || input.domain().template extent<X>() != mx.extent_int(0)
            || input.domain().template extent<Y>() != my.extent_int(0))
            throw std::invalid_argument("Incompatible gradient coefficient domain");
        auto const origin = input.domain().front();
        ddc::parallel_for_each(
                exec,
                input.domain(),
                KOKKOS_LAMBDA(ddc::DiscreteElement<X, Y> node) {
                    int const i = node.template uid<X>() - origin.template uid<X>();
                    int const j = node.template uid<Y>() - origin.template uid<Y>();
                    double sum = 0.;
                    for (int a = -px; a <= px; ++a) {
                        if (i + a < 0 || i + a >= mx.extent_int(0))
                            continue;
                        for (int b = -py; b <= py; ++b) {
                            if (j + b < 0 || j + b >= my.extent_int(0))
                                continue;
                            double const entry = mx(i, px + a, 1) * my(j, py + b, 0)
                                                 + mx(i, px + a, 0) * my(j, py + b, 1);
                            sum += entry * input(node + ddc::DiscreteVector<X, Y>(a, b));
                        }
                    }
                    output(node) = sum;
                });
    }
};
} // namespace sil::feec
