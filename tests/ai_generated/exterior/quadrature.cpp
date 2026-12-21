// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <gtest/gtest.h>
#include <similie/exterior/quadrature/periodic_trapezoid.hpp>
#include <similie/exterior/quadrature/quadrature.hpp>
#include <similie/exterior/reduction_and_reconstruction/vertex_reconstructed_derivative.hpp>
#include <similie/feec/cartesian_scalar.hpp>

namespace {
struct X
{
};
struct Y
{
};
struct Z
{
};

template <class Cube, class Line>
void check_tensor_product()
{
    static_assert(sil::exterior::QuadratureConcept<Cube>);
    static_assert(Cube::size == Line::size * Line::size * Line::size);
    double total = 0.;
    std::size_t sample = 0;
    for (std::size_t z = 0; z < Line::size; ++z)
        for (std::size_t y = 0; y < Line::size; ++y)
            for (std::size_t x = 0; x < Line::size; ++x, ++sample) {
                std::array<double, 3> const point
                        = {Line::point(x)[0], Line::point(y)[0], Line::point(z)[0]};
                EXPECT_EQ(Cube::point(sample), point);
                EXPECT_DOUBLE_EQ(
                        Cube::weight(sample),
                        Line::weight(x) * Line::weight(y) * Line::weight(z));
                total += Cube::weight(sample);
            }
    EXPECT_NEAR(total, 1., 1.e-14);
}

TEST(Quadrature, TensorProductOrderingAndWeights)
{
    using namespace sil::exterior;
    check_tensor_product<VertexQuadrature<3>, VertexQuadrature<1>>();
    check_tensor_product<SimpsonQuadrature<3>, SimpsonQuadrature<1>>();
    check_tensor_product<GaussLegendreQuadrature<3, 4>, GaussLegendreQuadrature<1, 4>>();
    check_tensor_product<PeriodicTrapezoidQuadrature<3, 3>, PeriodicTrapezoidQuadrature<3>>();
    static_assert(PeriodicTrapezoidQuadrature<3, 2>::point(8)[1] == 2. / 3.);
    static_assert(VertexQuadrature<3>::weight(0) == 1. / 8.);
}

struct QuadratureChecks
{
    Kokkos::View<double*> errors;

    KOKKOS_FUNCTION void operator()(int) const
    {
        auto const unit_measure = [](auto const&, std::size_t) { return 1.0; };
        double const vertex = sil::exterior::quadrature(
                sil::exterior::VertexQuadrature<3>(),
                [](auto const& point, std::size_t) { return point[0] * point[1] * point[2]; },
                unit_measure);
        // A quadratic reconstruction squared needs degree-four integration.
        // The evaluator is independent of the quadrature rule and geometry.
        auto const reconstructed_square = [](auto const& point, std::size_t) {
            double const value = point[0] * point[0] * point[1];
            return value * value;
        };
        double const gauss = sil::exterior::quadrature(
                sil::exterior::GaussLegendreQuadrature<2, 3>(),
                reconstructed_square,
                [](auto const&, std::size_t) { return 6.0; });
        errors(0) = Kokkos::abs(vertex - 0.125) + Kokkos::abs(gauss - 6.0 / 15.0);

        double const midpoint = sil::exterior::quadrature(
                sil::exterior::GaussLegendreQuadrature<2, 1>(),
                [](auto const& point, std::size_t) { return point[0] * point[1]; },
                unit_measure);
        double const cubic = sil::exterior::quadrature(
                sil::exterior::GaussLegendreQuadrature<2, 2>(),
                [](auto const& point, std::size_t) {
                    double const value = point[0] * point[1];
                    return value * value * value;
                },
                unit_measure);
        errors(0) += Kokkos::abs(midpoint - 0.25) + Kokkos::abs(cubic - 1.0 / 16.0);

        double const simpson = sil::exterior::quadrature(
                sil::exterior::SimpsonQuadrature<2>(),
                [](auto const& point, std::size_t) {
                    double const value = point[0] * point[1];
                    return value * value * value;
                },
                unit_measure);
        errors(0) += Kokkos::abs(simpson - 1. / 16.);

        // The middle and left quadratic shape functions overlap between nodes.
        auto const product = [](auto const& point, std::size_t) {
            double const x = point[0];
            return 4. * x * (1. - x) * (1. - 2. * x) * (1. - x);
        };
        double const lumped = sil::exterior::
                quadrature(sil::exterior::SimpsonQuadrature<1>(), product, unit_measure);
        double const consistent = sil::exterior::
                quadrature(sil::exterior::GaussLegendreQuadrature<1, 3>(), product, unit_measure);
        errors(0) += Kokkos::abs(lumped) + Kokkos::abs(consistent - 1. / 15.);

        double const seventh = sil::exterior::quadrature(
                sil::exterior::GaussLegendreQuadrature<3, 4>(),
                [](auto const& point, std::size_t) {
                    double const x = point[0] * point[1] * point[2];
                    double const x2 = x * x;
                    return x2 * x2 * x2 * x;
                },
                unit_measure);
        errors(0) += Kokkos::abs(seventh - 1. / 512.);

        // A scalar fibre in 3D exercises dimension and fibre-rank independence.
        std::array<std::array<double, 3>, 8> positions {};
        std::array<std::array<double, 1>, 8> nodal {};
        for (std::size_t vertex = 0; vertex < 8; ++vertex) {
            double const u = vertex & 1, v = (vertex >> 1) & 1, w = (vertex >> 2) & 1;
            positions[vertex] = {2.0 * u + 0.3 * v, 3.0 * v + 0.2 * w, 4.0 * w};
            nodal[vertex][0] = 2.0 * positions[vertex][0] - 3.0 * positions[vertex][1]
                               + 0.5 * positions[vertex][2] + 7.0;
        }
        sil::exterior::VertexReconstructedDerivative<1, X, Y, Z> const reconstruction(positions);
        std::array<double, 3> const gradient = reconstruction.gradient(nodal);
        errors(1) = Kokkos::abs(gradient[0] - 2.0) + Kokkos::abs(gradient[1] + 3.0)
                    + Kokkos::abs(gradient[2] - 0.5);
        double const volume = sil::exterior::quadrature(
                sil::exterior::VertexQuadrature<3>(),
                [](auto const&, std::size_t) { return 1.0; },
                [&](auto const&, std::size_t sample) { return reconstruction.measures[sample]; });
        errors(1) += Kokkos::abs(volume - 24.0);
    }
};

TEST(Quadrature, IndependentEvaluatorsAndThreeDimensionalReconstruction)
{
    Kokkos::View<double*> errors("quadrature_errors", 2);
    Kokkos::parallel_for("quadrature_checks", 1, QuadratureChecks {errors});
    auto const host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), errors);
    EXPECT_LT(host(0), 1.e-13);
    EXPECT_LT(host(1), 1.e-12);
}
TEST(Quadrature, QuadraticScalarMass)
{
    using Exec = Kokkos::DefaultExecutionSpace;
    // Two quadratic elements along X, one quadratic and one linear along Y.
    ddc::DiscreteDomain<X> const x(ddc::DiscreteElement<X>(2), ddc::DiscreteVector<X>(5));
    ddc::DiscreteDomain<Y> const y(ddc::DiscreteElement<Y>(1), ddc::DiscreteVector<Y>(4));
    ddc::DiscreteDomain<X, Y> const mesh(x, y);
    ddc::Chunk field(mesh, ddc::DeviceAllocator<double>());
    ddc::Chunk host(mesh, ddc::HostAllocator<double>());
    // M times the unit vector at the shared vertex (third column in each axis).
    double const mx[] = {-1. / 15., 2. / 15., 8. / 15., 2. / 15., -1. / 15.};
    double const my[] = {-1. / 15., 2. / 15., 4. / 15. + 1. / 3., 1. / 6.};
    double const lumped[] = {1. / 3., 4. / 3., 1. / 3. + .5, .5};
    for (int j = 0; j < 4; ++j)
        EXPECT_DOUBLE_EQ(sil::feec::nodal_weight(j, 3, true), lumped[j]);
    ddc::host_for_each(mesh, [&](ddc::DiscreteElement<X, Y> node) {
        host(node) = mx[node.uid<X>() - 2] * my[node.uid<Y>() - 1];
    });
    ddc::parallel_deepcopy(field.span_view(), host.span_cview());
    sil::feec::TensorProductGradientGram const
            gram {sil::feec::reference_gram<Exec::memory_space>(
                          sil::basis_function::Lagrange<2> {},
                          x.size() - 1,
                          .5,
                          sil::feec::MassQuadrature::GaussLegendre),
                  sil::feec::reference_gram<Exec::memory_space>(
                          sil::basis_function::Lagrange<2> {},
                          y.size() - 1,
                          2.,
                          sil::feec::MassQuadrature::GaussLegendre)};
    gram.solve_mass(Exec(), field.span_view());
    ddc::parallel_deepcopy(host.span_view(), field.span_cview());
    ddc::host_for_each(mesh, [&](ddc::DiscreteElement<X, Y> node) {
        EXPECT_NEAR(host(node), double(node.uid<X>() == 4 && node.uid<Y>() == 3), 1.e-13);
    });

    // Apply the stiffness to the recovered unit vector. These are the
    // exact third columns on the same unit cells, before metric scaling.
    double const kx[] = {1. / 6., -4. / 3., 7. / 3., -4. / 3., 1. / 6.};
    double const ky[] = {1. / 6., -4. / 3., 7. / 6. + 1., -1.};
    ddc::Chunk load(mesh, ddc::DeviceAllocator<double>());
    gram(Exec(), field.span_cview(), load.span_view());
    ddc::parallel_deepcopy(host.span_view(), load.span_cview());
    ddc::host_for_each(mesh, [&](ddc::DiscreteElement<X, Y> node) {
        int const i = node.uid<X>() - 2, j = node.uid<Y>() - 1;
        EXPECT_NEAR(host(node), 4. * kx[i] * my[j] + .25 * mx[i] * ky[j], 1.e-13);
    });
}

TEST(Quadrature, MixedLineGrams)
{
    using Exec = Kokkos::DefaultExecutionSpace;
    using Space = Exec::memory_space;
    using Rule = sil::feec::MassQuadrature;
    ddc::DiscreteDomain<X, Y> const
            mesh(ddc::DiscreteElement<X, Y>(3, 2), ddc::DiscreteVector<X, Y>(5, 4));
    sil::feec::TensorProductGradientGram const
            gram {sil::feec::reference_gram<
                          Space>(sil::basis_function::Lagrange<2> {}, 4, 1., Rule::GaussLegendre),
                  sil::feec::reference_gram<
                          Space>(sil::basis_function::Constant {}, 3, 1., Rule::GaussLegendre)};
    ddc::Chunk u(mesh, ddc::DeviceAllocator<double>()), load(mesh, ddc::DeviceAllocator<double>());
    ddc::Chunk host(mesh, ddc::HostAllocator<double>());
    // Unit slopes give only boundary fluxes, integrated with the mass
    // of the other axis. The clipped constant supports have half weight.
    double const wx[] = {1. / 3., 4. / 3., 2. / 3., 4. / 3., 1. / 3.};
    double const wy[] = {.5, 1., 1., .5};
    ddc::host_for_each(mesh, [&](auto node) {
        host(node) = node.template uid<X>() + node.template uid<Y>();
    });
    ddc::parallel_deepcopy(u.span_view(), host.span_cview());
    gram(Exec(), u.span_cview(), load.span_view());
    ddc::parallel_deepcopy(host.span_view(), load.span_cview());
    double const column[] = {-1. / 15., 2. / 15., 8. / 15., 2. / 15., -1. / 15.};
    ddc::host_for_each(mesh, [&](ddc::DiscreteElement<X, Y> node) {
        int const i = node.uid<X>() - 3, j = node.uid<Y>() - 2;
        EXPECT_NEAR(
                host(node),
                ((i == 4) - (i == 0)) * wy[j] + ((j == 3) - (j == 0)) * wx[i],
                1.e-13);
        host(node) = column[i] * wy[j];
    });
    ddc::parallel_deepcopy(load.span_view(), host.span_cview());
    gram.solve_mass(Exec(), load.span_view());
    ddc::parallel_deepcopy(host.span_view(), load.span_cview());
    ddc::host_for_each(mesh, [&](ddc::DiscreteElement<X, Y> node) {
        EXPECT_NEAR(host(node), double(node.uid<X>() == 5), 1.e-13);
    });
}

TEST(Quadrature, InvalidBandedMass)
{
    using Inverse = sil::feec::BandedMassInverse<Kokkos::DefaultExecutionSpace::memory_space>;
    Inverse::Matrix lower("mass", 3, 2), columns("constraints", 3, 2);
    EXPECT_THROW((Inverse(lower)), std::invalid_argument);
    for (int i = 0; i < 3; ++i) {
        lower(i, 0) = 2.;
        columns(i, 0) = i + 1.;
        columns(i, 1) = 2. * columns(i, 0);
    }
    EXPECT_THROW((Inverse(lower, columns)), std::invalid_argument);
}

TEST(Quadrature, RejectsFoldedAndDegenerateReconstructionCells)
{
    using Reconstruction = sil::exterior::VertexReconstructedDerivative<1, X, Y>;
    std::array<std::array<double, 2>, 4> positions {
            {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {-1.0, 1.0}}};
    EXPECT_THROW((Reconstruction(positions)), std::runtime_error);
    positions = {{{0.0, 0.0}, {0.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}};
    EXPECT_THROW((Reconstruction(positions)), std::runtime_error);
}

} // namespace
