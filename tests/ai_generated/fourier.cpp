// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <gtest/gtest.h>
#include <similie/exterior/discrete_hodge_star/periodic_strong_hodge.hpp>
#include <similie/exterior/laplacian/fourier_scalar_laplacian.hpp>
#include <similie/feec/periodic_hodge.hpp>
#include <similie/tensor/metric.hpp>
#include <similie/tensor/tensor_indices/character.hpp>

namespace {
using namespace sil::basis_function;
using Exec = Kokkos::DefaultExecutionSpace;
using Complex = Kokkos::complex<double>;
template <int Id>
struct Axis
{
};
template <int Id>
struct Grid : ddc::UniformPointSampling<Axis<Id>>
{
};

template <int Id>
ddc::DiscreteDomain<Grid<Id>> domain(int count, double step)
{
    using G = Grid<Id>;
    return ddc::init_discrete_space<G>(G::template init<G>(
            ddc::Coordinate<Axis<Id>>(-1.25),
            ddc::Coordinate<Axis<Id>>(-1.25 + step * (count - 1)),
            ddc::DiscreteVector<G>(count)));
}

template <class A, class B>
double dot(A const& a, B const& b)
{
    auto const x = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), a.span_cview());
    auto const y = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), b.span_cview());
    double result = 0.;
    ddc::host_for_each(a.domain(), [&](auto i) {
        result += (Kokkos::conj(Complex(x(i))) * Complex(y(i))).real();
    });
    return result;
}

template <int N>
void check_line()
{
    using G = Grid<N>;
    using Basis = FourierBasis<G>;
    using Builder = FourierBuilder<Exec, G>;
    using Evaluator = FourierEvaluator<G>;
    double const h = .25;
    auto const mesh = domain<N>(N, h);
    Basis const basis(mesh, {true});
    Builder const build(Exec(), basis);
    Evaluator const point(basis);
    FourierGridEvaluator<Exec, G> const evaluate(Exec(), basis, {.37});
    ddc::Chunk edges(mesh, ddc::DeviceAllocator<double>()),
            result(mesh, ddc::DeviceAllocator<double>()),
            weights(mesh, ddc::DeviceAllocator<double>()),
            sample_dual(mesh, ddc::DeviceAllocator<double>());
    ddc::Chunk c(basis.spectrum, ddc::DeviceAllocator<Complex>()),
            dual(basis.spectrum, ddc::DeviceAllocator<Complex>()),
            probe(basis.spectrum, ddc::DeviceAllocator<Complex>());
    static_assert(BasisFunctionBuilderConcept<
                  Builder,
                  decltype(c.span_view()),
                  decltype(edges.span_cview())>);
    static_assert(BasisFunctionEvaluatorConcept<
                  Evaluator,
                  typename Basis::Point,
                  decltype(c.span_cview()),
                  double>);
    auto const a = edges.span_view(), w = weights.span_view();
    auto const p = probe.span_view();
    double const theta = 2. * std::numbers::pi * (N / 2) / N;
    // Edge cochain of a periodic coboundary plus a harmonic one-form.
    ddc::parallel_for_each(
            Exec(),
            mesh,
            KOKKOS_LAMBDA(ddc::DiscreteElement<G> i) {
                double const j = i.uid();
                a(i) = Kokkos::cos(theta * (j + 1)) - Kokkos::cos(theta * j) + .3 * h;
                w(i) = Kokkos::cos(.42 * j) - .2 * j;
            });
    ddc::parallel_for_each(
            Exec(),
            basis.spectrum,
            KOKKOS_LAMBDA(typename Basis::Mode i) {
                p(i) = Complex(.1 + i.uid(), .2 - .3 * i.uid());
            });
    build(c.span_view(), edges.span_cview());
    evaluate(result.span_view(), c.span_cview());
    auto const values = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), result.span_cview());
    for (int j = 0; j < N; ++j)
        EXPECT_NEAR(
                values(ddc::DiscreteElement<G>(j)),
                .3 - theta / h * std::sin(theta * (j + .37)),
                1.e-12);
    build.adjoint(sample_dual.span_view(), probe.span_cview());
    EXPECT_NEAR(dot(c, probe), dot(edges, sample_dual), 1.e-11);
    ddc::parallel_fill(Exec(), dual.span_view(), Complex(0., 0.));
    evaluate.adjoint(dual.span_view(), weights.span_cview());
    evaluate.adjoint(dual.span_view(), weights.span_cview());
    EXPECT_NEAR(dot(c, dual), 2. * dot(result, weights), 1.e-11);
    ddc::parallel_fill(Exec(), dual.span_view(), Complex(0., 0.));
    auto const out = result.span_view();
    auto const coeff = c.span_cview();
    auto const back = dual.span_view();
    ddc::parallel_for_each(
            Exec(),
            mesh,
            KOKKOS_LAMBDA(ddc::DiscreteElement<G> i) {
                typename Basis::Point const x(-1.25 + h * (i.uid() + .37 + N));
                out(i) = point(x, coeff);
                point.adjoint(back, x, w(i));
            });
    EXPECT_NEAR(dot(c, dual), dot(result, weights), 1.e-11);
    auto const direct = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), result.span_cview());
    for (int j = 0; j < N; ++j)
        EXPECT_NEAR(
                direct(ddc::DiscreteElement<G>(j)),
                .3 - theta / h * std::sin(theta * (j + .37)),
                1.e-12);
}

// Closed-form unit-cell Gram entries provide an independent reference
// for the assembled spectrum, including wrapped supports and Nyquist.
void check_periodic_traces(int n, Reconstruction method)
{
    using namespace sil::exterior;
    int const count = n * n * n;
    double const h = 2. * std::numbers::pi / n;
    PeriodicFormTransfer const transfer(n, method);
    PeriodicVertexDerivative const derivative(n, h, method);
    Kokkos::View<double*> data("nodal", count), values("samples", count);
    auto host = Kokkos::create_mirror(data), result = Kokkos::create_mirror(values);
    for (int axis = 0; axis < 3; ++axis) {
        int const step = axis == 0 ? n * n : axis == 1 ? n : 1;
        for (int k = 1; k <= n / 2; ++k) {
            double const a = k * h;
            for (int i = 0; i < count; ++i)
                host(i) = std::cos(a * (i / step % n));
            Kokkos::deep_copy(data, host);
            auto const symbol = PeriodicFormSymbol::evaluate(method, a);
            double const scale = std::cos(.5 * a) * symbol.vertex_observation;
            for (bool forward : {true, false}) {
                transfer.shift(data.data(), values.data(), axis, forward);
                Kokkos::deep_copy(result, values);
                for (int j = 0; j < n; ++j)
                    EXPECT_NEAR(
                            result(j * step),
                            scale * std::cos(a * (j + (forward ? .5 : -.5))),
                            1.e-12);
            }
            Kokkos::parallel_for(
                    "vertex flux derivative",
                    count,
                    KOKKOS_LAMBDA(int i) {
                        double sum = 0.;
                        derivative.pairs(i, axis, [&](int left, int right, double w) {
                            sum += .5 * w * (data(right) - data(left));
                        });
                        values(i) = sum;
                    });
            Kokkos::deep_copy(result, values);
            for (int j = 0; j < n; ++j)
                EXPECT_NEAR(
                        result(j * step),
                        -std::sin(a * j) * std::sin(a) * symbol.vertex_observation
                                / (h * symbol.mean),
                        1.e-11);
        }
    }
}

TEST(PeriodicStencil, HalfCellTracesAndSkewVertexDerivative)
{
    for (int n : {7, 8})
        for (Reconstruction method :
             {Reconstruction::Constant,
              Reconstruction::Lagrange1,
              Reconstruction::Lagrange2,
              Reconstruction::Spline1,
              Reconstruction::Spline3,
              Reconstruction::Fourier}) {
            SCOPED_TRACE(n);
            SCOPED_TRACE(int(method));
            check_periodic_traces(n, method);
        }
}

TEST(PeriodicStencil, PolynomialHodgeAndTransfers)
{
    for (int n : {7, 8, 64}) {
        int const cells = n * n * n;
        Kokkos::View<double*> data("input", cells), output("laplacian", cells);
        auto input = Kokkos::create_mirror(data);
        auto actual = Kokkos::create_mirror(output);
        double const angle = 2. * std::numbers::pi * (n / 2) / n;
        for (int i = 0; i < cells; ++i)
            input(i) = std::cos(angle * (i / (n * n) + i / n % n + i % n));
        auto check = [&](auto const& field, double expected) {
            Kokkos::deep_copy(actual, field);
            double error = 0.;
            for (int i = 0; i < cells; ++i)
                error = std::max(error, std::abs(actual(i) - expected * input(i)));
            EXPECT_LT(error, 2.e-11);
        };
        for (Reconstruction method :
             {Reconstruction::Lagrange1,
              Reconstruction::Lagrange2,
              Reconstruction::Spline1,
              Reconstruction::Spline3}) {
            SCOPED_TRACE(n);
            SCOPED_TRACE(int(method));
            sil::exterior::PeriodicFormTransfer const transfer(n, method);
            auto const symbol = sil::exterior::PeriodicFormSymbol::evaluate(method, angle);
            for (bool vertices : {false, true}) {
                Kokkos::deep_copy(data, input);
                transfer.apply(data.data(), cells, 1, 0, {true, true, false}, true, vertices);
                double const factor = vertices ? symbol.vertex_projection : symbol.mean;
                check(data, factor * factor);
                transfer.apply(data.data(), cells, 1, 0, {true, true, false}, false, vertices);
                check(data,
                      vertices ? std::pow(factor * symbol.vertex_observation / symbol.mean, 2)
                               : 1.);
            }
            for (bool weak : {false, true}) {
                SCOPED_TRACE(weak);
                auto const hodge = weak ? sil::feec::periodic_feec_hodge(1., n, method)
                                        : sil::exterior::periodic_strong_hodge(1., n, method);
                auto const mass = hodge.symbol(n / 2);
                Kokkos::deep_copy(data, input);
                hodge.positive_laplacian(data.data(), output.data());
                check(output, 6. * (1. - std::cos(angle)) * mass.edge / mass.nodal);
                hodge.mass<sil::tensor::Covariant<sil::tensor::ScalarIndex>>(data.data());
                check(data, std::pow(mass.nodal, 3));
                hodge.mass<sil::tensor::Covariant<sil::tensor::ScalarIndex>>(data.data(), true);
                check(data, 1.);
            }
        }
    }
}

TEST(PeriodicStrong, DualCellAndMidpointSpectra)
{
    using sil::exterior::periodic_strong_spectrum;
    EXPECT_THROW(periodic_strong_spectrum(1, Reconstruction::Constant), std::invalid_argument);
    for (int n : {7, 8, 32}) {
        auto const constant = periodic_strong_spectrum(n, Reconstruction::Constant);
        auto const linear = periodic_strong_spectrum(n, Reconstruction::Lagrange1);
        auto const spline = periodic_strong_spectrum(n, Reconstruction::Spline1);
        auto const quadratic = periodic_strong_spectrum(n, Reconstruction::Lagrange2);
        auto const cubic = periodic_strong_spectrum(n, Reconstruction::Spline3);
        auto const fourier = periodic_strong_spectrum(n, Reconstruction::Fourier);
        auto const mass = sil::feec::periodic_mass_spectrum(n, Reconstruction::Fourier);
        for (int k = 0; k < n; ++k) {
            SCOPED_TRACE(n);
            SCOPED_TRACE(k);
            double const a = 2. * std::numbers::pi * std::min(k, n - k) / n;
            double const c = std::cos(a);
            EXPECT_EQ(constant[k].edge, 1.);
            EXPECT_EQ(constant[k].nodal, 1.);
            for (auto const& line : {linear[k], spline[k]}) {
                EXPECT_NEAR(line.nodal, (3. + c) / 4., 1.e-12);
                EXPECT_NEAR(line.edge, 1., 1.e-12);
            }
            EXPECT_NEAR(quadratic[k].nodal, (10. + 3. * c - c * c) / 12., 1.e-12);
            EXPECT_NEAR(quadratic[k].edge, 1., 1.e-12);
            EXPECT_NEAR(
                    cubic[k].nodal,
                    (230. + 152. * c + 2. * std::cos(2. * a)) / (128. * (2. + c)),
                    1.e-12);
            EXPECT_NEAR(cubic[k].edge, .75 * (3. + c) / (2. + c), 1.e-12);
            double const mean = k ? 2. * std::sin(.5 * a) / a : 1.;
            EXPECT_NEAR(fourier[k].nodal, mean, 1.e-12);
            EXPECT_NEAR(fourier[k].edge, 1. / mean, 1.e-12);
            double const ratio = fourier[k].edge / fourier[k].nodal;
            EXPECT_NEAR(ratio, mass[k].edge / mass[k].nodal, 1.e-12);
            EXPECT_NEAR(4. * std::pow(std::sin(.5 * a), 2) * ratio, a * a, 1.e-12);
        }
    }
}

TEST(PeriodicFEEC, NodalAndEdgeSpectra)
{
    for (int n : {7, 8, 32}) {
        auto const check = [n](Reconstruction basis, auto const& reference) {
            SCOPED_TRACE(int(basis));
            std::vector<sil::feec::PeriodicMass> const mass
                    = sil::feec::periodic_mass_spectrum(n, basis);
            ASSERT_EQ(mass.size(), n);
            for (int k = 0; k < n; ++k) {
                SCOPED_TRACE(k);
                double const angle = 2. * std::numbers::pi * std::min(k, n - k) / n;
                sil::feec::PeriodicMass const expected = reference(angle);
                EXPECT_NEAR(mass[k].nodal, expected.nodal, 1.e-12);
                EXPECT_NEAR(mass[k].edge, expected.edge, 1.e-12);
            }
        };
        check(Reconstruction::Constant, [](double) { return sil::feec::PeriodicMass {1., 1.}; });
        for (Reconstruction method : {Reconstruction::Lagrange1, Reconstruction::Spline1})
            check(method,
                  [](double a) { return sil::feec::PeriodicMass {(2. + std::cos(a)) / 3., 1.}; });
        check(Reconstruction::Lagrange2, [](double a) {
            return sil::feec::PeriodicMass {
                    (12. + 4. * std::cos(a) - std::cos(2. * a)) / 15.,
                    (7. - std::cos(a)) / 6.};
        });
        check(Reconstruction::Spline3, [](double a) {
            double const c = std::cos(a), collocation = std::pow((2. + c) / 3., 2);
            return sil::feec::PeriodicMass {
                    (2416. + 2382. * c + 240. * std::cos(2. * a) + 2. * std::cos(3. * a))
                            / (5040. * collocation),
                    (66. + 52. * c + 2. * std::cos(2. * a)) / (120. * collocation)};
        });
        check(Reconstruction::Fourier, [](double a) {
            double const scale = a == std::numbers::pi ? .5 : 1.;
            double const mean = a == 0. ? 1. : std::sin(a / 2.) / (a / 2.);
            return sil::feec::PeriodicMass {scale, scale / (mean * mean)};
        });
    }
}

TEST(CompatibleFourier, OddAndEvenCoboundariesAndAdjoints)
{
    check_line<7>();
    check_line<8>();
}

void check_plane()
{
    using Basis = FourierBasis<Grid<0>, Grid<1>>;
    using Builder = FourierBuilderND<Exec, Grid<0>, Grid<1>>;
    using Evaluator = FourierEvaluatorND<Grid<0>, Grid<1>>;
    Basis::Mesh const mesh(domain<0>(8, .25), domain<1>(5, .5));
    Basis const nodes(mesh), faces(mesh, {true, true});
    ddc::Chunk f(mesh, ddc::DeviceAllocator<double>()), out(mesh, ddc::DeviceAllocator<double>());
    ddc::Chunk c(nodes.spectrum, ddc::DeviceAllocator<Complex>());
    static_assert(BasisFunctionBuilderNDConcept<
                  Builder,
                  decltype(c.span_view()),
                  decltype(f.span_cview())>);
    static_assert(BasisFunctionEvaluatorNDConcept<
                  Evaluator,
                  Basis::Point,
                  decltype(c.span_cview()),
                  double>);
    auto const field = f.span_view();
    auto const result = out.span_view();
    double const pi = std::numbers::pi;
    using Node = ddc::DiscreteElement<Grid<0>, Grid<1>>;
    ddc::parallel_for_each(
            Exec(),
            mesh,
            KOKKOS_LAMBDA(Node i) {
                double const x = i.uid<Grid<0>>(), y = i.uid<Grid<1>>();
                field(i) = Kokkos::cos(pi * x) * Kokkos::sin(2 * pi * y / 5.);
            });
    Builder const build(Exec(), nodes);
    build(c.span_view(), f.span_cview());
    FourierGridEvaluator<Exec, Grid<0>, Grid<1>> const bulk(Exec(), nodes);
    bulk(out.span_view(), c.span_cview());
    EXPECT_NEAR(dot(f, out), dot(f, f), 1.e-12);
    Evaluator const nodal(nodes);
    auto const values = c.span_cview();
    ddc::parallel_for_each(
            Exec(),
            mesh,
            KOKKOS_LAMBDA(Node i) {
                Basis::Point const
                        x(-1.25 + .25 * (i.uid<Grid<0>>() + .25),
                          -1.25 + .5 * (i.uid<Grid<1>>() + .3));
                result(i) = nodal(x, values);
            });
    auto const view = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), out.span_cview());
    ddc::host_for_each(mesh, [&](Node i) {
        EXPECT_NEAR(
                view(i),
                std::cos(pi * (i.uid<Grid<0>>() + .25))
                        * std::sin(2 * pi * (i.uid<Grid<1>>() + .3) / 5.),
                1.e-12);
    });
    // Exact face integrals of the mixed derivative of the same mode.
    ddc::parallel_for_each(
            Exec(),
            mesh,
            KOKKOS_LAMBDA(Node i) {
                double const x = i.uid<Grid<0>>(), y = i.uid<Grid<1>>();
                field(i) = -2. * Kokkos::cos(pi * x)
                           * (Kokkos::sin(2 * pi * (y + 1.) / 5.) - Kokkos::sin(2 * pi * y / 5.));
            });
    Builder const face_builder(Exec(), faces);
    face_builder(c.span_view(), f.span_cview());
    FourierGridEvaluator<Exec, Grid<0>, Grid<1>> const shifted(Exec(), faces, {.5, .25});
    shifted(out.span_view(), c.span_cview());
    auto const mixed = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), out.span_cview());
    ddc::host_for_each(mesh, [&](Node i) {
        EXPECT_NEAR(
                mixed(i),
                -4 * pi * std::sin(pi * (i.uid<Grid<0>>() + .5)) * .8 * pi
                        * std::cos(2 * pi * (i.uid<Grid<1>>() + .25) / 5.),
                1.e-11);
    });
    using namespace sil::exterior;
    ddc::host_for_each(nodes.spectrum, [&](Basis::Mode k) {
        double const kx = nodes.angle(k, 0) / .25, ky = nodes.angle(k, 1) / .5;
        for (auto formulation : {Formulation::StrongFormulation, Formulation::FEEC})
            EXPECT_NEAR(fourier_laplacian_symbol(nodes, k, formulation), kx * kx + ky * ky, 1.e-11);
    });
}

TEST(CompatibleFourier, TensorProductFormsAndBothHodges)
{
    check_plane();
}
void check_volume()
{
    using Basis = FourierBasis<Grid<2>, Grid<3>, Grid<4>>;
    using Node = ddc::DiscreteElement<Grid<2>, Grid<3>, Grid<4>>;
    Basis::Mesh const mesh(domain<2>(4, .25), domain<3>(5, .5), domain<4>(6, .125));
    Basis const basis(mesh, {true, false, true});
    FourierBuilderND<Exec, Grid<2>, Grid<3>, Grid<4>> const build(Exec(), basis);
    FourierGridEvaluator<Exec, Grid<2>, Grid<3>, Grid<4>> const
            evaluate(Exec(), basis, {.5, .25, .5});
    FourierEvaluatorND<Grid<2>, Grid<3>, Grid<4>> const point(basis);
    ddc::Chunk f(mesh, ddc::DeviceAllocator<double>()),
            result(mesh, ddc::DeviceAllocator<double>()),
            direct(mesh, ddc::DeviceAllocator<double>()),
            gradient(mesh, ddc::DeviceAllocator<double>());
    ddc::Chunk c(basis.spectrum, ddc::DeviceAllocator<Complex>()),
            dual(basis.spectrum, ddc::DeviceAllocator<Complex>()),
            point_dual(basis.spectrum, ddc::DeviceAllocator<Complex>());
    auto const samples = f.span_view();
    double const pi = std::numbers::pi;
    // xz face integrals, alternating along both even axes.
    ddc::parallel_for_each(
            Exec(),
            mesh,
            KOKKOS_LAMBDA(Node i) {
                samples(i) = 4. * Kokkos::cos(pi * (i.uid<Grid<2>>() + i.uid<Grid<4>>()))
                             * Kokkos::sin(2 * pi * i.uid<Grid<3>>() / 5.);
            });
    build(c.span_view(), f.span_cview());
    evaluate(result.span_view(), c.span_cview());
    auto const out = direct.span_view();
    auto const coefficients = c.span_cview();
    ddc::parallel_fill(Exec(), point_dual.span_view(), Complex(0., 0.));
    auto const reverse = point_dual.span_view();
    ddc::parallel_for_each(
            Exec(),
            mesh,
            KOKKOS_LAMBDA(Node i) {
                Basis::Point const
                        x(-1.25 + .25 * (i.uid<Grid<2>>() + .5),
                          -1.25 + .5 * (i.uid<Grid<3>>() + .25),
                          -1.25 + .125 * (i.uid<Grid<4>>() + .5));
                out(i) = point(x, coefficients);
                point.adjoint(reverse, x, samples(i));
            });
    auto const h = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), result.span_cview());
    auto const hd = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), direct.span_cview());
    ddc::host_for_each(mesh, [&](Node i) {
        double const expected = 32. * pi * pi * std::cos(pi * (i.uid<Grid<2>>() + i.uid<Grid<4>>()))
                                * std::sin(2 * pi * (i.uid<Grid<3>>() + .25) / 5.);
        EXPECT_NEAR(h(i), expected, 1.e-11);
        EXPECT_NEAR(hd(i), expected, 1.e-11);
    });
    ddc::parallel_fill(Exec(), dual.span_view(), Complex(0., 0.));
    evaluate.adjoint(dual.span_view(), f.span_cview());
    auto const a = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), dual.span_cview());
    auto const b = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), point_dual.span_cview());
    ddc::host_for_each(basis.spectrum, [&](Basis::Mode k) {
        EXPECT_NEAR(Kokkos::abs(a(k) - b(k)), 0., 1.e-11);
    });
    build.adjoint(gradient.span_view(), dual.span_cview());
    EXPECT_NEAR(dot(f, gradient), dot(result, f), 1.e-9);
}

TEST(CompatibleFourier, MixedThreeDimensionalFaceAndAdjoints)
{
    check_volume();
}
} // namespace
