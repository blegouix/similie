// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <array>

#include <gtest/gtest.h>
#include <similie/exterior/discrete_hodge_star/periodic_mapping.hpp>
#include <similie/feec/hodge_laplacian.hpp>
#include <similie/feec/mixed_hodge.hpp>

namespace {
// A small exact complex with D0=(1,2)^T, D1=(-2,1) and nonidentity
// Gram matrices. Different weights expose any misplaced transpose.
struct Complex
{
    using Block = Kokkos::View<double*>;
    template <int K>
    void derivative(Block const& x, Block const& y)
    {
        Kokkos::parallel_for(
                "test derivative",
                1,
                KOKKOS_LAMBDA(int) {
                    if (K == 0) {
                        y(0) = x(0);
                        y(1) = 2 * x(0);
                    } else
                        y(0) = x(1) - 2 * x(0);
                });
    }

    template <int K>
    void transpose(Block const& x, Block const& y)
    {
        Kokkos::parallel_for(
                "test transpose",
                1,
                KOKKOS_LAMBDA(int) {
                    if (K == 0)
                        y(0) = x(0) + 2 * x(1);
                    else {
                        y(0) = -2 * x(0);
                        y(1) = x(0);
                    }
                });
    }

    template <int K>
    void mass(Block const& x)
    {
        Kokkos::parallel_for(
                "test Gram",
                x.size(),
                KOKKOS_LAMBDA(int i) { x(i) *= K == 0   ? 2.
                                               : K == 2 ? 7.
                                                        : (i ? 5. : 3.); });
    }
    template <int K>
    void inverse_mass(Block const& x)
    {
        Kokkos::parallel_for(
                "test inverse Gram",
                x.size(),
                KOKKOS_LAMBDA(int i) { x(i) /= K == 0   ? 2.
                                               : K == 2 ? 7.
                                                        : (i ? 5. : 3.); });
    }
};

template <int K, bool Direct = false, std::size_t N>
void check(std::size_t primal, std::size_t lower, std::size_t upper, double const (&matrix)[N][N])
{
    Complex complex;
    using Space = Kokkos::DefaultExecutionSpace::memory_space;
    std::conditional_t<
            Direct,
            sil::feec::HodgeLaplacian<K, 2, Complex, Space>,
            sil::feec::MixedHodgeSystem<K, 2, Complex, Space>>
            op(complex, primal, lower, upper);
    ASSERT_EQ(op.size(), N);
    Kokkos::View<double**> input("trial", N, 1), output("result", N, 1);
    auto host = Kokkos::create_mirror(input);
    for (std::size_t j = 0; j < N; ++j) {
        for (std::size_t i = 0; i < N; ++i)
            host(i, 0) = i == j;
        Kokkos::deep_copy(input, host);
        op.apply(Kokkos::DefaultExecutionSpace(), input, output);
        Kokkos::deep_copy(host, output);
        for (std::size_t i = 0; i < N; ++i)
            EXPECT_DOUBLE_EQ(host(i, 0), matrix[i][j]);
    }
}

TEST(MixedHodge, BothFluxesAndEndpointDegrees)
{
    double const zero[3][3] = {{0, 3, 10}, {3, -3, 0}, {10, 0, -5}};
    double const one[4][4] = {{0, 0, 3, -14}, {0, 0, 10, 7}, {3, 10, -2, 0}, {-14, 7, 0, -7}};
    double const two[3][3] = {{0, -14, 7}, {-14, -3, 0}, {7, 0, -5}};
    check<0>(1, 0, 2, zero);
    check<1>(2, 1, 1, one);
    check<2>(1, 2, 0, two);
}

TEST(MixedHodge, ObliqueMetricAndComplementaryDegrees)
{
    // x = 2 xi + eta, y = eta, z = zeta. det J = 2.
    sil::exterior::PeriodicMapping::Jacobian map {};
    map.tangent[0][0] = 2.;
    map.tangent[1][0] = map.tangent[1][1] = map.tangent[2][2] = 1.;
    map.finish();
    EXPECT_DOUBLE_EQ(map.determinant, 2.);
    double one[] = {1., 2., 3.};
    map.star<1>(one);
    EXPECT_DOUBLE_EQ(one[0], -1.);
    EXPECT_DOUBLE_EQ(one[1], 3.);
    EXPECT_DOUBLE_EQ(one[2], 6.);
    map.star<1>(one, true);
    double two[] = {1., 2., 3.};
    map.star<2>(two);
    EXPECT_DOUBLE_EQ(two[0], .5);
    EXPECT_DOUBLE_EQ(two[1], -1.);
    EXPECT_DOUBLE_EQ(two[2], 4.);
    map.star<2>(two, true);
    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(one[i], i + 1.);
        EXPECT_DOUBLE_EQ(two[i], i + 1.);
    }
    double scalar = 1.;
    map.star<0>(&scalar);
    EXPECT_DOUBLE_EQ(scalar, 2.);
    map.star<3>(&scalar);
    EXPECT_DOUBLE_EQ(scalar, 1.);
}

void check_periodic_seam()
{
    using Map = sil::exterior::PeriodicMapping;
    Map::Vertices displacement("displacement", 64);
    auto host = Kokkos::create_mirror(displacement);
    for (int i = 0; i < 64; ++i) {
        host(i, 0) = host(i, 1) = 0.;
        host(i, 2) = (i / 16) * (i / 4 % 4) / 16.;
    }
    Kokkos::deep_copy(displacement, host);
    Map const map {displacement, 4, .5};
    Kokkos::View<Map::Jacobian*> samples("seam", 2);
    Kokkos::parallel_for(
            "sample periodic seam",
            1,
            KOKKOS_LAMBDA(int) {
                Map::Point const point {.25, .5, .75};
                samples(0) = map({3, 3, 3}, point);
                samples(1) = map.jacobian(63, point);
            });
    auto const result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), samples);
    // Across the seam the interpolated vertical displacement is
    // 9(1-u)(1-v)/16. Only the displacement wraps, not the base cell.
    for (int i = 0; i < 2; ++i) {
        auto const& sample = result(i);
        EXPECT_DOUBLE_EQ(sample.position[0], .625);
        EXPECT_DOUBLE_EQ(sample.position[1], .75);
        EXPECT_DOUBLE_EQ(sample.position[2], .875 + 9. * .75 * .5 / 16.);
        EXPECT_DOUBLE_EQ(sample.tangent[0][2], -9. * .5 / 8.);
        EXPECT_DOUBLE_EQ(sample.tangent[1][2], -9. * .75 / 8.);
        EXPECT_DOUBLE_EQ(sample.determinant, 1.);
    }
}

TEST(MixedHodge, PeriodicDisplacementKeepsUnwrappedCoordinates)
{
    check_periodic_seam();
}

TEST(MixedHodge, WeakLaplacianEliminatesBothFluxes)
{
    double const zero[1][1] = {{23}};
    double const one[2][2] = {{32.5, 1}, {1, 57}};
    double const two[1][1] = {{196. / 3 + 49. / 5}};
    check<0, true>(1, 0, 2, zero);
    check<1, true>(2, 1, 1, one);
    check<2, true>(1, 2, 0, two);
}

TEST(MixedHodge, BlockRieszMaps)
{
    using System = sil::feec::
            MixedHodgeSystem<1, 2, Complex, Kokkos::DefaultExecutionSpace::memory_space>;
    Complex complex;
    System op(complex, 2, 1, 1);
    EXPECT_THROW(System::Preconditioner(op, 0, 1., 12.), std::invalid_argument);
    Kokkos::View<double**> input("trial", 4, 1), output("result", 4, 1);
    auto host = Kokkos::create_mirror(input);
    for (bool lumped : {false, true}) {
        for (int steps : {1, 4, 64}) {
            double const weight = steps == 1 ? 0. : 1.;
            System::Preconditioner pc(op, steps, weight, 12., lumped);
            double result[4][4];
            for (int j = 0; j < 4; ++j) {
                for (int i = 0; i < 4; ++i)
                    host(i, 0) = i == j;
                Kokkos::deep_copy(input, host);
                pc.apply(Kokkos::DefaultExecutionSpace(), input, output);
                Kokkos::deep_copy(host, output);
                for (int i = 0; i < 4; ++i)
                    result[i][j] = host(i, 0);
            }
            // Even short polynomials must be SPD for MINRES.
            for (int i = 0; i < 4; ++i) {
                EXPECT_GT(result[i][i], 0.);
                for (int j = 0; j < i; ++j)
                    EXPECT_NEAR(result[i][j], result[j][i], 1.e-13);
            }
            EXPECT_GT(result[0][0] * result[1][1] - result[0][1] * result[1][0], 0.);
            // Check the limiting inverse against an independent dense graph matrix.
            if (steps == 4)
                continue;
            double const a = lumped ? 1. : 3., b = lumped ? 1. : 5., c = lumped ? 1. : 2.,
                         d = lumped ? 1. : 7.;
            double const t = weight * d;
            double const graph[4][4]
                    = {{a + 4 * t, -2 * t, 0, 0},
                       {-2 * t, b + t, 0, 0},
                       {0, 0, c + weight * (a + 4 * b), 0},
                       {0, 0, 0, d}};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    double value = 0.;
                    for (int k = 0; k < 4; ++k)
                        value += graph[i][k] * result[k][j];
                    EXPECT_NEAR(value, double(i == j), 1.e-12);
                }
        }
    }
}

TEST(MixedHodge, TriangularForwardSubstitution)
{
    using System = sil::feec::
            MixedHodgeSystem<1, 2, Complex, Kokkos::DefaultExecutionSpace::memory_space>;
    Complex complex;
    System op(complex, 2, 1, 1);
    System::Preconditioner pc(op, 64, 1., 12., false, true);
    // The two negative flux blocks are coupled to the potential through
    // D0^T M1 and M2 D1. Check the inverse on every load independently.
    double const matrix[4][4]
            = {{31, -14, 0, 0}, {-14, 12, 0, 0}, {3, 10, -25, 0}, {-14, 7, 0, -7}};
    Kokkos::View<double**> input("trial", 4, 1), output("result", 4, 1);
    auto host = Kokkos::create_mirror(input);
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i)
            host(i, 0) = i == j;
        Kokkos::deep_copy(input, host);
        pc.apply(Kokkos::DefaultExecutionSpace(), input, output);
        Kokkos::deep_copy(host, output);
        for (int i = 0; i < 4; ++i) {
            double value = 0.;
            for (int k = 0; k < 4; ++k)
                value += matrix[i][k] * host(k, 0);
            EXPECT_NEAR(value, double(i == j), 1.e-12);
        }
    }
}

TEST(MixedHodge, TriangularEndpointFluxes)
{
    // Apply A P^{-1} to a potential-only load at both ends of the same
    // complex. The upper flux satisfies its equation exactly, whereas the
    // lower graph block retains a coupling even for a top-degree potential.
    Complex complex;
    Kokkos::View<double**> input("load", 3, 1), correction("correction", 3, 1),
            output("result", 3, 1);
    auto host = Kokkos::create_mirror(input);
    host(0, 0) = 1.;
    host(1, 0) = host(2, 0) = 0.;
    Kokkos::deep_copy(input, host);
    Kokkos::DefaultExecutionSpace exec;
    auto check_endpoint = [&]<int K>(std::array<double, 3> const& expected) {
        using System = sil::feec::
                MixedHodgeSystem<K, 2, Complex, Kokkos::DefaultExecutionSpace::memory_space>;
        System op(complex, 1, K == 0 ? 0 : 2, K == 0 ? 2 : 0);
        typename System::Preconditioner pc(op, 64, 1., 12., false, true);
        pc.apply(exec, input, correction);
        op.apply(exec, correction, output);
        Kokkos::deep_copy(host, output);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(host(i, 0), expected[i], 1.e-12);
    };
    check_endpoint.template operator()<0>({23. / 25., 0., 0.});
    check_endpoint.template operator()<2>({161. / 176., -322. / 176., 161. / 176.});
}
} // namespace
