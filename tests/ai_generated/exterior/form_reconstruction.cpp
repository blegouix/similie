// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <gtest/gtest.h>
#include <similie/basis_function/constant.hpp>
#include <similie/basis_function/splines.hpp>
#include <similie/exterior/discrete_hodge_star/cartesian_edge_hodge.hpp>
#include <similie/exterior/reduction_and_reconstruction/form_reconstruction.hpp>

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
    using Coefficients = typename decltype(edge_coeff)::coefficients_type;
    using Evaluator = basis::ReferenceCellEvaluator<Basis, Coefficients, Edge, GridX, GridY>;
    static_assert(basis::BasisFunctionEvaluatorNDConcept<
                  Evaluator,
                  basis::ReferenceCellPoint<GridX, GridY>,
                  Coefficients,
                  std::array<double, 2>>);
    auto const build = [&] {
        if constexpr (std::is_same_v<Basis, basis::Constant>)
            return basis::ConstantBuilderND<Exec, GridX, GridY>(Exec(), domain);
        else {
            constexpr int degree = std::is_same_v<Basis, basis::Lagrange<2>> ? 2 : 1;
            return basis::LagrangeBuilderND<degree, Exec, GridX, GridY>(Exec(), domain);
        }
    }();
    static_assert(
            basis::BasisFunctionBuilderNDConcept<decltype(build), Coefficients, Coefficients>);
    build(scalar_coeff.coefficients(), scalar.coefficients());
    build(edge_coeff.coefficients(), edge.coefficients());
    ext::ReferenceCellReconstruction<
            Basis,
            std::remove_cv_t<decltype(scalar_coeff)>,
            Scalar,
            GridX,
            GridY>
            phi(scalar_coeff, domain);
    ext::ReferenceCellReconstruction<
            Basis,
            std::remove_cv_t<decltype(edge_coeff)>,
            Edge,
            GridX,
            GridY>
            gradient(edge_coeff, domain);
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
                auto const integrals = ext::reduce_reference_form<Edge>(gradient, cell, point);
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
                        double const derivative
                                = (phi(cell, right)[0] - phi(cell, left)[0]) / (2.e-4);
                        error = Kokkos::max(error, Kokkos::abs(derivative - form[axis]));
                    }
                    return error;
                });
        EXPECT_LT(derivative_error, 2.e-7);
    }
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
    constexpr int degree = std::is_same_v<Basis, basis::Lagrange<2>> ? 2 : 1;
    basis::LagrangeBuilderND<degree, Exec, GridX, GridY> const build(Exec(), grid);
    build(face_coeff.coefficients(), face.coefficients());
    build(edge_coeff.coefficients(), edge.coefficients());
    ext::ReferenceCellReconstruction<
            Basis,
            std::remove_cv_t<decltype(face_coeff)>,
            Area,
            GridX,
            GridY>
            curl(face_coeff, grid);
    ext::ReferenceCellReconstruction<
            Basis,
            std::remove_cv_t<decltype(edge_coeff)>,
            Edge,
            GridX,
            GridY>
            form(edge_coeff, grid);
    double const error = ddc::parallel_transform_reduce(
            Exec(),
            cells,
            0.,
            ddc::reducer::max<double>(),
            KOKKOS_LAMBDA(Element cell) {
                double const dx
                        = (form(cell, {.4001, .7})[1] - form(cell, {.3999, .7})[1]) / (2.e-4);
                double const integral = ext::reduce_reference_form<Area>(curl, cell, Point {})[0];
                return Kokkos::
                        max(Kokkos::abs(curl(cell, {.4, .7})[0] - dx),
                            Kokkos::abs(integral - face.mem(cell, ddc::DiscreteElement<Area>(0))));
            });
    EXPECT_LT(error, 3.e-7);
}

TEST(ReferenceCellReconstruction, CurlCommutesOnFaces)
{
    check_curl<basis::Lagrange<1>>();
    check_curl<basis::Lagrange<2>>();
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
TEST(ReferenceCellReconstruction, OrientedMappedCellReduction)
{
    check_mapped_reduction();
}

TEST(ReferenceCellReconstruction, Constant)
{
    check_patch<basis::Constant>();
}
TEST(ReferenceCellReconstruction, LinearLagrange)
{
    check_patch<basis::Lagrange<1>>();
}
TEST(ReferenceCellReconstruction, QuadraticLagrange)
{
    check_patch<basis::Lagrange<2>>();
}

template <int Degree>
void check_dual_flux()
{
    Domain const grid(Element(2, 5), ddc::DiscreteVector<GridX, GridY>(5, 5));
    ddc::DiscreteDomain<GridX, GridY, Edge> const
            edges(grid, sil::tensor::TensorAccessor<Edge>::domain());
    ddc::Chunk data(edges, ddc::HostAllocator<double>());
    sil::tensor::Tensor field(data);
    ddc::host_for_each(grid, [&](Element node) {
        double const x = node.uid<GridX>() - 2;
        double const y = node.uid<GridY>() - 5;
        field.mem(node, ddc::DiscreteElement<Edge>(0)) = y * y;
        field.mem(node, ddc::DiscreteElement<Edge>(1)) = x * x;
    });
    using Evaluator = basis::LagrangeEvaluatorND<Degree, decltype(field), Edge, GridX, GridY>;
    ext::CartesianEdgeHodge<GridX, GridY, Evaluator> const hodge {grid, Evaluator(grid)};
    // The mean of t^2 over [k-1/2,k+1/2] is k^2 + 1/12.
    // Linear interpolation instead integrates the two secants.
    double const offset = Degree == 1 ? .25 : 1. / 12.;
    for (int axis = 0; axis < 2; ++axis) {
        EXPECT_NEAR(hodge(Element(4, 7), axis, field), 4. + offset, 1.e-13);
        EXPECT_NEAR(hodge(grid.front(), axis, field), offset, 1.e-13);
        EXPECT_DOUBLE_EQ(hodge(grid.back(), axis, field), 0.);
    }
    EXPECT_NEAR(hodge(Element(2, 9), 0, field), 14. + offset, 1.e-13);
    EXPECT_NEAR(hodge(Element(6, 5), 1, field), 14. + offset, 1.e-13);
}

TEST(ReferenceCellReconstruction, DualEdgeReduction)
{
    check_dual_flux<1>();
    check_dual_flux<2>();
}
template <bool Local, class... Grids>
void check_reference_adjoint(ddc::DiscreteDomain<Grids...> const& grid)
{
    using Node = ddc::DiscreteElement<Grids...>;
    using Location = basis::ReferenceCellPoint<Grids...>;
    ddc::DiscreteDomain<Grids..., Scalar> const
            domain(grid, sil::tensor::TensorAccessor<Scalar>::domain());
    ddc::Chunk x(domain, ddc::DeviceAllocator<double>()), c(domain, ddc::DeviceAllocator<double>()),
            dual(domain, ddc::DeviceAllocator<double>()),
            result(domain, ddc::DeviceAllocator<double>());
    sil::tensor::Tensor input(x), coefficients(c), output(dual), samples(result);
    using Field = decltype(input);
    using Builder = std::conditional_t<
            Local,
            basis::ConstantBuilderND<Exec, Grids...>,
            basis::LagrangeBuilderND<2, Exec, Grids...>>;
    using Evaluator = std::conditional_t<
            Local,
            basis::ConstantEvaluatorND<Field, Scalar, Grids...>,
            basis::LagrangeEvaluatorND<2, Field, Scalar, Grids...>>;
    if constexpr (sizeof...(Grids) == 1) {
        static_assert(std::is_same_v<
                      Builder,
                      std::conditional_t<
                              Local,
                              basis::ConstantBuilder<Exec, Grids...>,
                              basis::LagrangeBuilder<2, Exec, Grids...>>>);
        static_assert(std::is_same_v<
                      Evaluator,
                      std::conditional_t<
                              Local,
                              basis::ConstantEvaluator<Field, Scalar, Grids...>,
                              basis::LagrangeEvaluator<2, Field, Scalar, Grids...>>>);
        static_assert(basis::BasisFunctionBuilderConcept<Builder, Field, Field>);
        static_assert(basis::BasisFunctionEvaluatorConcept<
                      Evaluator,
                      Location,
                      Field,
                      std::array<double, 1>>);
    } else {
        static_assert(basis::BasisFunctionBuilderNDConcept<Builder, Field, Field>);
        static_assert(basis::BasisFunctionEvaluatorNDConcept<
                      Evaluator,
                      Location,
                      Field,
                      std::array<double, 1>>);
    }
    Builder const builder(Exec(), grid);
    Evaluator const evaluator(grid);
    ddc::DiscreteElement<Scalar> const scalar(0);
    ddc::parallel_for_each(
            Exec(),
            grid,
            KOKKOS_LAMBDA(Node i) {
                input.mem(i, scalar) = Kokkos::cos((double(i.template uid<Grids>()) + ...));
                output.mem(i, scalar) = 0.;
            });
    builder(coefficients, input);
    auto const cells
            = grid.remove_last(ddc::DiscreteVector<Grids...>(ddc::DiscreteVector<Grids>(1)...));
    double const forward = ddc::parallel_transform_reduce(
            Exec(),
            cells,
            0.,
            ddc::reducer::sum<double>(),
            KOKKOS_LAMBDA(Node i) {
                Location point {i, {}};
                point.coordinates.fill(.37);
                double const w = Kokkos::sin((double(i.template uid<Grids>()) + ...));
                evaluator.adjoint(output, point, {w});
                return w * evaluator(point, coefficients)[0];
            });
    builder.adjoint(samples, output);
    double const reverse = ddc::parallel_transform_reduce(
            Exec(),
            grid,
            0.,
            ddc::reducer::sum<double>(),
            KOKKOS_LAMBDA(Node i) { return samples.mem(i, scalar) * input.mem(i, scalar); });
    EXPECT_NEAR(forward, reverse, 1.e-11);
}

TEST(ReferenceCellReconstruction, PeriodicSeam)
{
    Domain const grid(Element(2, 5), ddc::DiscreteVector<GridX, GridY>(4, 3));
    ddc::DiscreteDomain<GridX, GridY, Scalar> const
            domain(grid, sil::tensor::TensorAccessor<Scalar>::domain());
    ddc::Chunk x(domain, ddc::HostAllocator<double>()), y(domain, ddc::HostAllocator<double>());
    sil::tensor::Tensor input(x), output(y);
    ddc::DiscreteElement<Scalar> const scalar(0);
    ddc::host_for_each(grid, [&](Element i) {
        input.mem(i, scalar) = i.uid<GridX>();
        output.mem(i, scalar) = 0.;
    });
    basis::ReferenceCellPoint<GridX, GridY> const point {Element(5, 5), {1., 0.}};
    basis::LagrangeEvaluatorND<2, decltype(input), Scalar, GridX, GridY> const
            lagrange(grid, {true, false});
    basis::ConstantEvaluatorND<decltype(input), Scalar, GridX, GridY> const
            constant(grid, {true, false});
    EXPECT_DOUBLE_EQ(lagrange(point, input)[0], 2.);
    EXPECT_DOUBLE_EQ(constant(point, input)[0], 5.);
    lagrange.adjoint(output, point, {3.});
    EXPECT_DOUBLE_EQ(output.mem(grid.front(), scalar), 3.);
}

TEST(ReferenceCellReconstruction, Adjoints)
{
    Domain const grid(Element(2, 5), ddc::DiscreteVector<GridX, GridY>(6, 5));
    check_reference_adjoint<true>(ddc::DiscreteDomain<GridX>(grid));
    check_reference_adjoint<false>(ddc::DiscreteDomain<GridX>(grid));
    check_reference_adjoint<true>(grid);
    check_reference_adjoint<false>(grid);
}
} // namespace
