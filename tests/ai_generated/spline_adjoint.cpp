// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <cmath>

#include <ddc/ddc.hpp>

#include <gtest/gtest.h>
#include <similie/basis_function/greville.hpp>
#include <similie/feec/cartesian_scalar.hpp>

namespace {
namespace splines = sil::basis_function::splines;
struct X
{
};
struct Batch
{
};
constexpr auto closure = splines::SplineBuilderClosure::GREVILLE;
template <int Degree, int Cells, bool Periodic = false>
struct Basis : ddc::UniformBSplines<X, Degree, Periodic>
{
};
template <class B>
using Greville = ddc::GrevilleInterpolationPoints<
        B,
        B::is_periodic() ? ddc::SplineBuilderClosure::PERIODIC : closure,
        B::is_periodic() ? ddc::SplineBuilderClosure::PERIODIC : closure>;
template <class B>
struct Grid : Greville<B>::interpolation_discrete_dimension_type
{
};
template <class A, class B>
double dot(A const& a, B const& b)
{
    auto const ha = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), a.span_cview());
    auto const hb = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), b.span_cview());
    double result = 0.;
    ddc::host_for_each(a.domain(), [&](auto i) { result += ha(i) * hb(i); });
    return result;
}

template <int Degree, int Cells, bool Periodic = false>
void check_adjoint()
{
    using Exec = Kokkos::DefaultExecutionSpace;
    using Space = Exec::memory_space;
    using B = Basis<Degree, Cells, Periodic>;
    constexpr auto end = Periodic ? ddc::SplineBuilderClosure::PERIODIC : closure;
    using G = Grid<B>;
    using Rule = std::
            conditional_t<Periodic, ddc::PeriodicExtrapolationRule<X>, ddc::NullExtrapolationRule>;
    using Builder = splines::SplineBuilder<Exec, Space, B, G, end, end, ddc::SplineSolver::LAPACK>;
    using Evaluator = splines::SplineEvaluator<Exec, Space, B, G, Rule, Rule>;
    using Domain = ddc::DiscreteDomain<Batch, G>;
    using Alloc = ddc::KokkosAllocator<ddc::Real, Space>;
    ddc::init_discrete_space<
            B>(ddc::Coordinate<X>(0.), ddc::Coordinate<X>(Degree == 1 ? double(Cells) : 1.), Cells);
    ddc::init_discrete_space<G>(Greville<B>::template get_sampling<G>());
    auto const grid = Greville<B>::template get_domain<G>();
    Domain const
            domain(ddc::DiscreteDomain<
                           Batch>(ddc::DiscreteElement<Batch>(2), ddc::DiscreteVector<Batch>(3)),
                   grid);
    Builder const builder(domain);
    Evaluator const evaluator(Rule {}, Rule {});
    auto const basis = builder.batched_spline_domain(domain);
    ddc::Chunk x(domain, Alloc {}), y(domain, Alloc {}), dual(domain, Alloc {});
    ddc::Chunk c(basis, Alloc {}), h(basis, Alloc {}), out(basis, Alloc {});
    static_assert(sil::basis_function::BasisFunctionBuilderConcept<
                  Builder,
                  decltype(c.span_view()),
                  decltype(x.span_cview())>);
    static_assert(sil::basis_function::BasisFunctionEvaluatorConcept<
                  Evaluator,
                  ddc::Coordinate<X>,
                  decltype(c.span_cview()[ddc::DiscreteElement<Batch>(2)]),
                  double>);
    ddc::Chunk points(domain, ddc::KokkosAllocator<ddc::Coordinate<X>, Space>());
    auto const samples = x.span_view(), weights = y.span_view();
    auto const coeff = h.span_view();
    auto const coords = points.span_view();
    ddc::parallel_for_each(
            Exec(),
            domain,
            KOKKOS_LAMBDA(typename Domain::discrete_element_type i) {
                int const k = ddc::DiscreteElement<G>(i).uid(),
                          b = ddc::DiscreteElement<Batch>(i).uid();
                samples(i) = Kokkos::sin(.45 * k + b);
                weights(i) = Kokkos::cos(.61 * k - b);
                coords(i) = ddc::Coordinate<X>((k - 1.) * (Degree == 1 ? double(Cells) : 1.) / 11.);
            });
    ddc::parallel_for_each(
            Exec(),
            basis,
            KOKKOS_LAMBDA(typename decltype(basis)::discrete_element_type i) {
                coeff(i) = Kokkos::cos(
                        .3 * ddc::DiscreteElement<B>(i).uid()
                        + ddc::DiscreteElement<Batch>(i).uid());
            });
    builder(c.span_view(), x.span_cview());
    builder.adjoint(dual.span_view(), h.span_cview());
    EXPECT_NEAR(dot(c, h), dot(x, dual), 1.e-10);
    evaluator(dual.span_view(), points.span_cview(), c.span_cview());
    evaluator.adjoint(out.span_view(), points.span_cview(), y.span_cview());
    double const pairing = dot(dual, y);
    EXPECT_NEAR(pairing, dot(c, out), 1.e-10);
    builder.adjoint(dual.span_view(), out.span_cview());
    EXPECT_NEAR(pairing, dot(x, dual), 1.e-10);
    // Compare with DDC's actual grid evaluation. Roundoff may put a
    // Greville endpoint outside the interval under null extrapolation.
    evaluator(dual.span_view(), c.span_cview());
    double const grid_pairing = dot(dual, y);
    evaluator.adjoint(out.span_view(), y.span_cview());
    EXPECT_NEAR(grid_pairing, dot(c, out), 1.e-10);
    builder.adjoint(dual.span_view(), out.span_cview());
    EXPECT_NEAR(dot(dual, x), grid_pairing, 1.e-10);

    ddc::DiscreteElement<Batch> const line(3);
    ddc::Chunk single(grid, Alloc {});
    evaluator.adjoint(out.span_view()[line], y.span_cview()[line]);
    builder.adjoint(single.span_view(), out.span_cview()[line]);
    auto const result = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), single.span_cview());
    auto const batched = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), dual.span_cview());
    for (auto i : grid)
        EXPECT_NEAR(result(i), batched(line, i), 1.e-11);
}
TEST(SplineAdjoint, Periodic)
{
    check_adjoint<3, 24, true>();
}
TEST(SplineAdjoint, Linear)
{
    check_adjoint<1, 16>();
}
TEST(SplineAdjoint, LinearOddCellCount)
{
    check_adjoint<1, 13>();
}
TEST(SplineAdjoint, ShortCubic)
{
    check_adjoint<3, 6>();
}
TEST(SplineAdjoint, Cubic)
{
    check_adjoint<3, 13>();
}
struct Y
{
};
struct BX : ddc::UniformBSplines<X, 3, false>
{
};
struct BY : ddc::UniformBSplines<Y, 3, false>
{
};
using PX = ddc::GrevilleInterpolationPoints<BX, closure, closure>;
using PY = ddc::GrevilleInterpolationPoints<BY, closure, closure>;
struct GX : PX::interpolation_discrete_dimension_type
{
};
struct GY : PY::interpolation_discrete_dimension_type
{
};
struct MeshX : ddc::UniformPointSampling<X>
{
};
struct MeshY : ddc::UniformPointSampling<Y>
{
};

void check_tensor_product()
{
    using Exec = Kokkos::DefaultExecutionSpace;
    using Space = Exec::memory_space;
    using Alloc = ddc::KokkosAllocator<double, Space>;
    using Bases = ddc::TypeSeq<BX, BY>;
    using Grids = ddc::TypeSeq<GX, GY>;
    using Rule = ddc::NullExtrapolationRule;
    using Evaluator = splines::
            SplineEvaluatorND<Exec, Space, Bases, Grids, ddc::TypeSeq<Rule, Rule, Rule, Rule>>;
    using Builder = splines::SplineBuilderND<Exec, Space, Bases, Grids>;
    using Domain = ddc::DiscreteDomain<GX, GY>;
    using Mesh = ddc::DiscreteDomain<MeshX, MeshY>;
    using Point = ddc::Coordinate<X, Y>;
    ddc::init_discrete_space<BX>(ddc::Coordinate<X>(0.), ddc::Coordinate<X>(8.), 8);
    ddc::init_discrete_space<BY>(ddc::Coordinate<Y>(0.), ddc::Coordinate<Y>(6.), 6);
    ddc::init_discrete_space<GX>(PX::get_sampling<GX>());
    ddc::init_discrete_space<GY>(PY::get_sampling<GY>());
    Domain const domain(PX::get_domain<GX>(), PY::get_domain<GY>());
    Builder builder(domain);
    Evaluator const evaluator(Rule {}, Rule {}, Rule {}, Rule {});
    auto const basis = builder.batched_spline_domain(domain);
    ddc::Chunk x(domain, Alloc {}), y(domain, Alloc {}), dual(domain, Alloc {});
    ddc::Chunk c(basis, Alloc {}), out(basis, Alloc {});
    ddc::Chunk coords(domain, ddc::KokkosAllocator<Point, Space>());
    namespace bf = sil::basis_function;
    static_assert(bf::BasisFunctionBuilderNDConcept<
                  Builder,
                  decltype(c.span_view()),
                  decltype(x.span_cview())>);
    static_assert(bf::BasisFunctionEvaluatorNDConcept<
                  Evaluator,
                  Point,
                  decltype(c.span_cview()),
                  double>);
    static_assert(!bf::BasisFunctionBuilderConcept<
                  Builder,
                  decltype(c.span_view()),
                  decltype(x.span_cview())>);
    auto const samples = x.span_view(), weights = y.span_view();
    auto const points = coords.span_view();
    ddc::parallel_for_each(
            Exec(),
            domain,
            KOKKOS_LAMBDA(Domain::discrete_element_type i) {
                double const u = i.uid<GX>(), v = i.uid<GY>();
                samples(i) = Kokkos::sin(.45 * u + v);
                weights(i) = Kokkos::cos(.61 * v - u);
                points(i) = Point(.1 + .75 * u, .2 + .3 * v);
            });
    builder(c.span_view(), x.span_cview());
    evaluator(dual.span_view(), coords.span_cview(), c.span_cview());
    evaluator.adjoint(out.span_view(), coords.span_cview(), y.span_cview());
    double const pairing = dot(dual, y);
    EXPECT_NEAR(pairing, dot(c, out), 1.e-10);
    builder.adjoint(dual.span_view(), out.span_cview());
    EXPECT_NEAR(pairing, dot(x, dual), 1.e-10);
    evaluator.adjoint(out.span_view(), y.span_cview());
    builder.adjoint(dual.span_view(), out.span_cview());
    EXPECT_NEAR(dot(x, y), dot(x, dual), 1.e-10);

    auto const mx = ddc::init_discrete_space<MeshX>(MeshX::init<MeshX>(
            ddc::Coordinate<X>(0.),
            ddc::Coordinate<X>(8.),
            ddc::DiscreteVector<MeshX>(9)));
    auto const my = ddc::init_discrete_space<MeshY>(MeshY::init<MeshY>(
            ddc::Coordinate<Y>(0.),
            ddc::Coordinate<Y>(3.),
            ddc::DiscreteVector<MeshY>(7)));
    Mesh const mesh(mx, my);
    ddc::Chunk physical(mesh, Alloc {}), reverse(mesh, Alloc {});
    auto const data = physical.span_view();
    ddc::parallel_for_each(
            Exec(),
            mesh,
            KOKKOS_LAMBDA(Mesh::discrete_element_type i) {
                data(i) = Kokkos::sin(.3 * i.uid<MeshX>() + .7 * i.uid<MeshY>());
            });
    bf::GrevilleBuilder2D prepare(Exec(), std::move(builder), domain);
    prepare(c.span_view(), physical.span_cview());
    sil::exterior::SplineReferenceGradient<MeshX, MeshY, Evaluator, 3> const
            gradient {evaluator, mesh.front()};
    auto const coeff = c.span_cview();
    auto const destination = out.span_view();
    ddc::parallel_fill(Exec(), destination, 0.);
    double const work = ddc::parallel_transform_reduce(
            Exec(),
            mesh.remove_last(ddc::DiscreteVector<MeshX, MeshY>(1, 1)),
            0.,
            ddc::reducer::sum<double>(),
            KOKKOS_LAMBDA(Mesh::discrete_element_type i) {
                bf::ReferenceCellPoint<MeshX, MeshY> const point {i, {.28, .61}};
                auto const g = gradient(point, coeff);
                gradient.adjoint(destination, point, {.2, -.7});
                return .2 * g[0] - .7 * g[1];
            });
    EXPECT_NEAR(work, dot(c, out), 1.e-10);
    prepare.adjoint(reverse.span_view(), out.span_cview());
    EXPECT_NEAR(work, dot(physical, reverse), 1.e-10);

    // Check the cached Cartesian operator against direct DDC evaluation
    // and its adjoint, including the end knots and anisotropic spacing.
    std::array<double, 2> const spacing {.4, .7};
    ddc::parallel_fill(Exec(), destination, 0.);
    sil::feec::gradient_gram<sil::exterior::GaussLegendreQuadrature<
            2,
            4>>(Exec(), mesh, spacing, gradient, coeff, destination);
    ddc::Chunk cached(c.domain(), Alloc {});
    auto const gram = sil::feec::spline_gradient_gram<Space>(c.domain(), spacing);
    gram(Exec(), coeff, cached.span_view());
    auto const reference = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), out.span_cview());
    auto const result = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), cached.span_cview());
    ddc::host_for_each(c.domain(), [&](auto i) { EXPECT_NEAR(reference(i), result(i), 1.e-11); });

    // Independently integrate M c with the DDC evaluator and its adjoint.
    // The Greville builder placed c in the admissible coefficient space.
    ddc::parallel_fill(Exec(), destination, 0.);
    ddc::parallel_for_each(
            Exec(),
            mesh.remove_last(ddc::DiscreteVector<MeshX, MeshY>(1, 1)),
            KOKKOS_LAMBDA(Mesh::discrete_element_type cell) {
                using Gauss = sil::exterior::GaussLegendreQuadrature<2, 4>;
                for (std::size_t q = 0; q < Gauss::size; ++q) {
                    Point const
                            point(cell.uid<MeshX>() + Gauss::point(q)[0],
                                  cell.uid<MeshY>() + Gauss::point(q)[1]);
                    evaluator.adjoint(
                            destination,
                            point,
                            Gauss::weight(q) * evaluator(point, coeff));
                }
            });
    // A force normal to the admissible space must not change the solution.
    // Use the left cubic trace at x=1/3, interpolated from x=0,1,2,3.
    Kokkos::parallel_for(
            "Greville constraint force",
            1,
            KOKKOS_LAMBDA(int) {
                evaluator.adjoint(destination, Point(1. / 3., 2.5), 1.);
                for (int i = 0; i < 4; ++i)
                    evaluator.adjoint(
                            destination,
                            Point(double(i), 2.5),
                            -bf::OpenBoundary::weight(i, 3, 1. / 3.));
            });
    gram.solve_mass(Exec(), destination);
    auto const expected = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), coeff);
    auto const recovered = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), out.span_cview());
    ddc::host_for_each(c.domain(), [&](auto i) { EXPECT_NEAR(recovered(i), expected(i), 1.e-10); });
}

TEST(SplineAdjoint, TensorProduct)
{
    check_tensor_product();
}
struct Z
{
};
template <class Axis, int Degree, bool Periodic = false>
struct TensorBasis : ddc::UniformBSplines<Axis, Degree, Periodic>
{
};

template <class B>
auto initialize_grid(int cells)
{
    using Axis = typename B::continuous_dimension_type;
    ddc::init_discrete_space<B>(ddc::Coordinate<Axis>(0.), ddc::Coordinate<Axis>(cells), cells);
    ddc::init_discrete_space<Grid<B>>(Greville<B>::template get_sampling<Grid<B>>());
    return Greville<B>::template get_domain<Grid<B>>();
}

template <bool Periodic>
void check_volume()
{
    using Exec = Kokkos::DefaultExecutionSpace;
    using Space = Exec::memory_space;
    using Alloc = ddc::KokkosAllocator<double, Space>;
    using A = TensorBasis<X, 1, Periodic>;
    using B = TensorBasis<Y, 3, Periodic>;
    using C = TensorBasis<Z, Periodic ? 3 : 1>;
    using Bases = ddc::TypeSeq<A, B, C>;
    using Grids = ddc::TypeSeq<Grid<A>, Grid<B>, Grid<C>>;
    using Rule = ddc::NullExtrapolationRule;
    using XRule = std::conditional_t<Periodic, ddc::PeriodicExtrapolationRule<X>, Rule>;
    using YRule = std::conditional_t<Periodic, ddc::PeriodicExtrapolationRule<Y>, Rule>;
    using Rules = ddc::TypeSeq<XRule, XRule, YRule, YRule, Rule, Rule>;
    using Domain = ddc::DiscreteDomain<Batch, Grid<A>, Grid<B>, Grid<C>>;
    Domain const
            domain(ddc::DiscreteDomain<
                           Batch>(ddc::DiscreteElement<Batch>(2), ddc::DiscreteVector<Batch>(2)),
                   initialize_grid<A>(5),
                   initialize_grid<B>(8),
                   initialize_grid<C>(4));
    splines::SplineBuilderND<Exec, Space, Bases, Grids> const builder(domain);
    splines::SplineEvaluatorND<Exec, Space, Bases, Grids, Rules> const
            evaluator(XRule {}, XRule {}, YRule {}, YRule {}, Rule {}, Rule {});
    auto const basis = builder.batched_spline_domain(domain);
    ddc::Chunk x(domain, Alloc {}), y(domain, Alloc {}), dual(domain, Alloc {});
    ddc::Chunk c(basis, Alloc {}), out(basis, Alloc {});
    auto const samples = x.span_view(), weights = y.span_view();
    ddc::parallel_for_each(
            Exec(),
            domain,
            KOKKOS_LAMBDA(typename Domain::discrete_element_type i) {
                samples(i) = Kokkos::sin(
                        .4 * i.template uid<Grid<A>>() + .7 * i.template uid<Grid<B>>()
                        + i.template uid<Batch>());
                weights(i) = Kokkos::cos(
                        .6 * i.template uid<Grid<C>>() + .5 * i.template uid<Grid<B>>());
            });
    builder(c.span_view(), x.span_cview());
    evaluator(dual.span_view(), c.span_cview());
    evaluator.adjoint(out.span_view(), y.span_cview());
    double const pairing = dot(dual, y);
    EXPECT_NEAR(pairing, dot(c, out), 1.e-10);
    builder.adjoint(dual.span_view(), out.span_cview());
    EXPECT_NEAR(pairing, dot(x, dual), 1.e-10);
}
TEST(SplineAdjoint, BatchedVolume)
{
    check_volume<false>();
}
TEST(SplineAdjoint, MixedPeriodicVolume)
{
    check_volume<true>();
}
} // namespace
