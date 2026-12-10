// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <gtest/gtest.h>
#include <similie/basis_function/splines.hpp>
#include <similie/exterior/reduction_and_reconstruction/cartesian_reconstruction.hpp>

namespace {
struct X
{
};
struct Y
{
};
struct GridX
{
    using continuous_dimension_type = X;
};
struct GridY
{
    using continuous_dimension_type = Y;
};
struct Direction : sil::tensor::TensorNaturalIndex<X, Y>
{
};
using Scalar = sil::tensor::Covariant<sil::tensor::ScalarIndex>;
using Edge = sil::tensor::Covariant<Direction>;
using Exec = Kokkos::DefaultExecutionSpace;
using Domain = ddc::DiscreteDomain<GridX, GridY>;
using Element = Domain::discrete_element_type;
using Point = std::array<double, 2>;
namespace ext = sil::exterior;
namespace basis = sil::basis_function;
static_assert(std::is_same_v<ddc::splines::SplineBuilderClosure, ddc::SplineBuilderClosure>);
static_assert(std::is_same_v<
              ddc::splines::UniformBSplines<X, 3, false>,
              ddc::UniformBSplines<X, 3, false>>);

KOKKOS_FUNCTION double potential(int x, int y)
{
    return .3 * x * x * x + 2 * y * y + .1 * x * y * y;
}

template <class Basis>
void check_patch(int nx = 6, int ny = 4)
{
    Domain domain(Element(2, 5), ddc::DiscreteVector<GridX, GridY>(nx, ny));
    ddc::DiscreteDomain<GridX, GridY, Scalar>
            scalar_domain(domain, sil::tensor::TensorAccessor<Scalar>::domain());
    ddc::DiscreteDomain<GridX, GridY, Edge>
            edge_domain(domain, sil::tensor::TensorAccessor<Edge>::domain());
    ddc::Chunk scalar_data(scalar_domain, ddc::DeviceAllocator<double>()),
            scalar_storage(scalar_domain, ddc::DeviceAllocator<double>());
    ddc::Chunk edge_data(edge_domain, ddc::DeviceAllocator<double>()),
            edge_storage(edge_domain, ddc::DeviceAllocator<double>());
    ext::Cochain const scalar {sil::tensor::Tensor(scalar_data)},
            scalar_coeff {sil::tensor::Tensor(scalar_storage)};
    ext::Cochain const edge {sil::tensor::Tensor(edge_data)},
            edge_coeff {sil::tensor::Tensor(edge_storage)};
    ddc::parallel_for_each(
            Exec(),
            domain,
            KOKKOS_LAMBDA(Element node) {
                int const x = node.uid<GridX>(), y = node.uid<GridY>();
                scalar.mem(node, ddc::DiscreteElement<Scalar>(0)) = potential(x, y);
                edge.mem(node, ddc::DiscreteElement<Edge>(0))
                        = potential(x + 1, y) - potential(x, y);
                edge.mem(node, ddc::DiscreteElement<Edge>(1))
                        = potential(x, y + 1) - potential(x, y);
            });
    if constexpr (std::is_same_v<Basis, basis::splines::Spline<3>>) {
        basis::splines::CartesianSplineBuilder<3, Scalar, Exec, GridX, GridY>
                scalar_solve(Exec(), domain);
        basis::splines::CartesianSplineBuilder<3, Edge, Exec, GridX, GridY>
                edge_solve(Exec(), domain);
        scalar_solve(scalar_coeff.coefficients(), scalar.coefficients());
        edge_solve(edge_coeff.coefficients(), edge.coefficients());
    } else {
        auto const build = [&] {
            if constexpr (std::is_same_v<Basis, basis::splines::Spline<1>>)
                return basis::splines::
                        CartesianSplineBuilder<1, Scalar, Exec, GridX, GridY>(Exec(), domain);
            else if constexpr (std::is_same_v<Basis, basis::Lagrange<2>>)
                return basis::LagrangeBuilder<2, Exec, GridX, GridY>(Exec(), domain);
            else
                return basis::LagrangeBuilder<1, Exec, GridX, GridY>(Exec(), domain);
        }();
        build(scalar_coeff.coefficients(), scalar.coefficients());
        build(edge_coeff.coefficients(), edge.coefficients());
    }
    Point const spacing {.4, .7};
    ext::CartesianReconstruction<
            Basis,
            std::remove_cv_t<decltype(scalar_coeff)>,
            Scalar,
            GridX,
            GridY>
            phi(scalar_coeff, domain, spacing);
    ext::CartesianReconstruction<Basis, std::remove_cv_t<decltype(edge_coeff)>, Edge, GridX, GridY>
            gradient(edge_coeff, domain, spacing);
    static_assert(ext::ReconstructionConcept<
                  decltype(gradient),
                  Element,
                  Point,
                  ext::Form<std::array<double, 2>>>);
    double const integral_error = ddc::parallel_transform_reduce(
            Exec(),
            domain,
            0.,
            ddc::reducer::max<double>(),
            KOKKOS_LAMBDA(Element node) {
                Element cell = node;
                Point point {};
                if (node.uid<GridX>() == domain.back().uid<GridX>()) {
                    --ddc::detail::array(cell)[0];
                    point[0] = 1.;
                }
                if (node.uid<GridY>() == domain.back().uid<GridY>()) {
                    --ddc::detail::array(cell)[1];
                    point[1] = 1.;
                }
                if constexpr (std::is_same_v<Basis, basis::Constant>) {
                    if (point[0] || point[1])
                        return 0.;
                }
                auto const integrals
                        = ext::reduce_cartesian_form<Edge>(gradient, cell, point, spacing);
                double error = Kokkos::abs(
                        phi(cell, point)[0] - potential(node.uid<GridX>(), node.uid<GridY>()));
                for (int i = 0; i < 2; ++i)
                    if (point[i] == 0.)
                        error = Kokkos::
                                max(error,
                                    Kokkos::abs(
                                            integrals[i]
                                            - edge.mem(node, ddc::DiscreteElement<Edge>(i))));
                return error;
            });
    EXPECT_LT(integral_error, 1.e-11);
    if constexpr (!std::is_same_v<Basis, basis::Constant>) {
        Domain const cells(domain.front(), ddc::DiscreteVector<GridX, GridY>(nx - 1, ny - 1));
        double const derivative_error = ddc::parallel_transform_reduce(
                Exec(),
                cells,
                0.,
                ddc::reducer::max<double>(),
                KOKKOS_LAMBDA(Element cell) {
                    Point const point {.37, .83};
                    auto const form = gradient(cell, point);
                    double error = 0;
                    for (int axis = 0; axis < 2; ++axis) {
                        Point left = point, right = point;
                        left[axis] -= 1.e-4;
                        right[axis] += 1.e-4;
                        double const derivative = (phi(cell, right)[0] - phi(cell, left)[0])
                                                  / (2.e-4 * spacing[axis]);
                        error = Kokkos::max(error, Kokkos::abs(derivative - form[axis]));
                    }
                    return error;
                });
        EXPECT_LT(derivative_error, 2.e-7);
    }
}
// The reflected edge closure has discrete cosine eigenvectors, including
// the two boundary rows. This checks the same flux map used by the solver.
void check_cubic_flux()
{
    constexpr int cells = 16;
    Domain const domain(Element(0, 0), ddc::DiscreteVector<GridX, GridY>(cells + 1, 3));
    ddc::DiscreteDomain<GridX, GridY, Edge>
            edge_domain(domain, sil::tensor::TensorAccessor<Edge>::domain());
    ddc::Chunk data(edge_domain, ddc::DeviceAllocator<double>()),
            storage(edge_domain, ddc::DeviceAllocator<double>()),
            output(edge_domain, ddc::DeviceAllocator<double>());
    ext::Cochain const input {sil::tensor::Tensor(data)}, coeff {sil::tensor::Tensor(storage)},
            flux {sil::tensor::Tensor(output)};
    double const theta = std::acos(-1.) * (cells - 1) / cells;
    ddc::parallel_for_each(
            Exec(),
            domain,
            KOKKOS_LAMBDA(Element node) {
                input.mem(node, ddc::DiscreteElement<Edge>(0))
                        = Kokkos::cos(theta * (node.uid<GridX>() + .5));
                input.mem(node, ddc::DiscreteElement<Edge>(1)) = 0;
            });
    Point const spacing {.3, .7};
    basis::splines::CartesianSplineBuilder<3, Edge, Exec, GridX, GridY> solve(Exec(), domain);
    solve(coeff.coefficients(), input.coefficients());
    ext::SplineReconstruction<3, std::remove_cv_t<decltype(coeff)>, Edge, GridX, GridY>
            evaluator(coeff, domain, spacing);
    ext::sample_cartesian_edge_flux<Edge>(Exec(), flux, evaluator, domain, spacing);
    double const s = std::pow(std::sin(theta / 2), 2);
    double const gain = (1 - s / 2) / (1 - 2 * s / 3);
    double const error = ddc::parallel_transform_reduce(
            Exec(),
            domain,
            0.,
            ddc::reducer::max<double>(),
            KOKKOS_LAMBDA(Element node) {
                ddc::DiscreteElement<Edge> const x(0);
                double const expected = node.uid<GridX>() == cells ? 0. : gain * input.mem(node, x);
                return Kokkos::abs(flux.mem(node, x) - expected);
            });
    EXPECT_LT(error, 1.e-12);
    EXPECT_GT(gain, 1.45);
    EXPECT_LE(gain, ext::midpoint_flux_bound<basis::splines::Spline<3>>);
}
struct SecondDirection : sil::tensor::TensorNaturalIndex<X, Y>
{
};
// A one-form with only a y component has exterior derivative
// (d a_y / dx) dx wedge dy. Its face cochain is the x difference
// of the two y-edge integrals, including along the boundary.
template <class Basis>
void check_curl()
{
    using Area
            = sil::tensor::TensorAntisymmetricIndex<Edge, sil::tensor::Covariant<SecondDirection>>;
    Domain const grid(Element(0, 0), ddc::DiscreteVector<GridX, GridY>(6, 5));
    Domain const cells(grid.front(), ddc::DiscreteVector<GridX, GridY>(5, 4));
    ddc::DiscreteDomain<GridX, GridY, Area>
            faces(grid, sil::tensor::TensorAccessor<Area>::domain());
    ddc::DiscreteDomain<GridX, GridY, Edge>
            edges(grid, sil::tensor::TensorAccessor<Edge>::domain());
    ddc::Chunk face_data(faces, ddc::DeviceAllocator<double>()),
            face_storage(faces, ddc::DeviceAllocator<double>());
    ddc::Chunk edge_data(edges, ddc::DeviceAllocator<double>()),
            edge_storage(edges, ddc::DeviceAllocator<double>());
    ext::Cochain const face {sil::tensor::Tensor(face_data)},
            face_coeff {sil::tensor::Tensor(face_storage)};
    ext::Cochain const edge {sil::tensor::Tensor(edge_data)},
            edge_coeff {sil::tensor::Tensor(edge_storage)};
    ddc::parallel_for_each(
            Exec(),
            grid,
            KOKKOS_LAMBDA(Element node) {
                int const x = node.uid<GridX>(), y = node.uid<GridY>();
                edge.mem(node, ddc::DiscreteElement<Edge>(0)) = 0.;
                edge.mem(node, ddc::DiscreteElement<Edge>(1)) = potential(x, y);
                face.mem(node, ddc::DiscreteElement<Area>(0))
                        = potential(x + 1, y) - potential(x, y);
            });
    if constexpr (std::is_same_v<Basis, basis::splines::Spline<3>>) {
        basis::splines::CartesianSplineBuilder<3, Edge, Exec, GridX, GridY>
                edge_solve(Exec(), grid);
        basis::splines::CartesianSplineBuilder<3, Area, Exec, GridX, GridY>
                face_solve(Exec(), grid);
        edge_solve(edge_coeff.coefficients(), edge.coefficients());
        face_solve(face_coeff.coefficients(), face.coefficients());
    } else {
        ddc::parallel_deepcopy(edge_coeff.coefficients(), edge.coefficients());
        ddc::parallel_deepcopy(face_coeff.coefficients(), face.coefficients());
    }
    Point const spacing {.4, .7};
    ext::CartesianReconstruction<Basis, std::remove_cv_t<decltype(face_coeff)>, Area, GridX, GridY>
            curl(face_coeff, grid, spacing);
    ext::CartesianReconstruction<Basis, std::remove_cv_t<decltype(edge_coeff)>, Edge, GridX, GridY>
            form(edge_coeff, grid, spacing);
    double const error = ddc::parallel_transform_reduce(
            Exec(),
            cells,
            0.,
            ddc::reducer::max<double>(),
            KOKKOS_LAMBDA(Element cell) {
                double const dx = (form(cell, {.4001, .7})[1] - form(cell, {.3999, .7})[1])
                                  / (2.e-4 * spacing[0]);
                double const integral
                        = ext::reduce_cartesian_form<Area>(curl, cell, Point {}, spacing)[0];
                return Kokkos::
                        max(Kokkos::abs(curl(cell, {.4, .7})[0] - dx),
                            Kokkos::abs(integral - face.mem(cell, ddc::DiscreteElement<Area>(0))));
            });
    EXPECT_LT(error, 3.e-7);
}

TEST(CartesianReconstruction, CurlCommutesOnFaces)
{
    check_curl<basis::Lagrange<1>>();
    check_curl<basis::Lagrange<2>>();
    check_curl<basis::splines::Spline<3>>();
}
void check_mapped_reduction()
{
    using Position = sil::tensor::Contravariant<Direction>;
    using Area
            = sil::tensor::TensorAntisymmetricIndex<Edge, sil::tensor::Covariant<SecondDirection>>;
    Domain const grid(Element(0, 0), ddc::DiscreteVector<GridX, GridY>(2, 2));
    Domain const cells(Element(0, 0), ddc::DiscreteVector<GridX, GridY>(1, 1));
    ddc::DiscreteDomain<GridX, GridY, Position>
            pos_domain(grid, sil::tensor::TensorAccessor<Position>::domain());
    ddc::DiscreteDomain<GridX, GridY, Area>
            face_domain(cells, sil::tensor::TensorAccessor<Area>::domain());
    ddc::Chunk vertices(pos_domain, ddc::DeviceAllocator<double>());
    ddc::Chunk faces(face_domain, ddc::DeviceAllocator<double>());
    sil::tensor::Tensor position(vertices);
    ext::Cochain face {sil::tensor::Tensor(faces)};
    ddc::parallel_for_each(
            Exec(),
            grid,
            KOKKOS_LAMBDA(Element e) {
                double const v = e.uid<GridY>();
                position.mem(e, ddc::DiscreteElement<Position>(0))
                        = -static_cast<double>(e.uid<GridX>()) * (2 + .5 * v);
                position.mem(e, ddc::DiscreteElement<Position>(1)) = 3 * v;
            });
    ddc::parallel_for_each(
            Exec(),
            cells,
            KOKKOS_LAMBDA(Element e) {
                ext::reduce_form<Area>(
                        face[e],
                        [](Element, Point const& p) {
                            return ext::Form(std::array<double, 1> {p[1]});
                        },
                        position,
                        e,
                        Point {});
            });
    auto const host = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), faces.span_view());
    // Integral of v dx wedge dy with det J = -3(2+v/2).
    EXPECT_NEAR(host(cells.front(), ddc::DiscreteElement<Area>(0)), -3.5, 1.e-12);
}
TEST(CartesianReconstruction, OrientedMappedCellReduction)
{
    check_mapped_reduction();
}

TEST(CartesianReconstruction, CubicMidpointFluxBound)
{
    check_cubic_flux();
}

TEST(CartesianReconstruction, Constant)
{
    check_patch<basis::Constant>();
}
TEST(CartesianReconstruction, LinearLagrange)
{
    check_patch<basis::Lagrange<1>>();
}
TEST(CartesianReconstruction, QuadraticLagrange)
{
    check_patch<basis::Lagrange<2>>();
}
TEST(CartesianReconstruction, LinearSpline)
{
    check_patch<basis::splines::Spline<1>>();
}
TEST(CartesianReconstruction, CubicSpline)
{
    check_patch<basis::splines::Spline<3>>();
}
TEST(CartesianReconstruction, OneCellNaturalSpline)
{
    check_patch<basis::splines::Spline<3>>(2, 2);
}
} // namespace
