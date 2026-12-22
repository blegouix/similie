// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <gtest/gtest.h>
#include <similie/basis_function/periodic_filter.hpp>
#include <similie/exterior/discrete_hodge_star/periodic_hodge.hpp>
#include <similie/exterior/laplacian/fourier_scalar_laplacian.hpp>
#include <similie/exterior/reduction_and_reconstruction/mapped_vertex_derivative.hpp>
#include <similie/exterior/reduction_and_reconstruction/periodic_form_transfer.hpp>
#include <similie/feec/mapped_periodic_hodge.hpp>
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

void check_periodic_filter(int n)
{
    sil::basis_function::detail::PeriodicFilter filter(n);
    Exec const exec;
    ddc::Chunk direct(filter.mesh, ddc::DeviceAllocator<double>());
    ddc::Chunk modes(filter.spectrum, ddc::DeviceAllocator<Complex>());
    Kokkos::View<double*> field("interleaved field", 2 * filter.mesh.size());
    Kokkos::deep_copy(field, -3.);
    auto const samples = direct.span_view();
    for (int pass = 1; pass <= 2; ++pass) {
        Kokkos::parallel_for(
                "filter input",
                filter.mesh.size(),
                KOKKOS_LAMBDA(int i) {
                    samples.data_handle()[i] = field(2 * i) = Kokkos::sin(.13 * pass * i);
                });
        ddc::fft(exec, modes.span_view(), samples, {ddc::FFT_Normalization::FORWARD});
        ddc::ifft(exec, samples, modes.span_view(), {ddc::FFT_Normalization::OFF});
        filter.apply(
                field.data(),
                field.data(),
                2,
                KOKKOS_LAMBDA(std::array<int, 3> const&) { return 1.; });
        auto const expected
                = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), direct.span_cview());
        auto const result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), field);
        for (std::size_t i = 0; i < filter.mesh.size(); ++i) {
            EXPECT_NEAR(result(2 * i), expected.data_handle()[i], 1.e-12);
            EXPECT_DOUBLE_EQ(result(2 * i + 1), -3.);
        }
    }
}

TEST(CompatibleFourier, ReusedFilterPlansMatchDDC)
{
    check_periodic_filter(7);
    check_periodic_filter(8);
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

// Closed-form integrals on unit cells independently check the generated
// transfer rows. The half-step average is applied by the caller.
TEST(PeriodicStencil, PolynomialTransferSymbols)
{
    using sil::exterior::PeriodicFormSymbol;
    for (int n : {7, 8, 64})
        for (int k = 0; k <= n / 2; ++k) {
            double const angle = 2. * std::numbers::pi * k / n;
            double const c = std::cos(angle);
            auto const check =
                    [&](Reconstruction method, double mean, double projection, double observation) {
                        SCOPED_TRACE(
                                ::testing::Message()
                                << "basis " << int(method) << " mode " << k << " of " << n);
                        auto const symbol = PeriodicFormSymbol::evaluate(method, angle);
                        EXPECT_NEAR(symbol.mean, mean, 1.e-12);
                        EXPECT_NEAR(symbol.vertex_projection, projection, 1.e-12);
                        EXPECT_NEAR(symbol.vertex_observation, observation, 1.e-12);
                    };
            check(Reconstruction::Constant, 1., 1., 1.);
            check(Reconstruction::Lagrange1, (3. + c) / 4., 1., 1.);
            check(Reconstruction::Spline1, (3. + c) / 4., 1., 1.);
            check(Reconstruction::Lagrange2, (11. + c) / 12., (7. - c) / 6., (5. - c) / 4.);
            check(Reconstruction::Spline3,
                  (230. + 152. * c + 2. * std::cos(2. * angle)) / (128. * (2. + c)),
                  (5. + c) / (2. * (2. + c)),
                  (11. + c) / (4. * (2. + c)));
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

TEST(PeriodicFEEC, FourierPairingMatchesQuadrature)
{
    EXPECT_THROW(
            sil::feec::periodic_mass_spectrum(1, Reconstruction::Fourier),
            std::invalid_argument);
    for (int n : {2, 7, 8, 32}) {
        // Integrate trial and test forms independently with the mapped
        // path's two samples per cell, including the real Nyquist modes.
        auto const integrated
                = sil::feec::periodic_mass_rows(n, Reconstruction::Fourier).spectrum(n);
        auto const exact = sil::feec::periodic_mass_spectrum(n, Reconstruction::Fourier);
        for (int k = 0; k < n; ++k) {
            SCOPED_TRACE(::testing::Message() << "n=" << n << ", k=" << k);
            EXPECT_NEAR(exact[k].nodal, integrated[k].nodal, 1.e-12);
            EXPECT_NEAR(exact[k].edge, integrated[k].edge, 1.e-12);
            double const angle = 2. * std::numbers::pi * std::min(k, n - k) / n;
            EXPECT_NEAR(exact[k].laplacian(angle, .5), 4. * angle * angle, 1.e-12);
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
        // Check the physical factors before taking the Laplacian ratio.
        // A common normalization error would cancel in that ratio.
        for (int mask = 0; mask < 4; ++mask) {
            auto component = nodes;
            double dual = 1., measure = 1.;
            for (int d = 0; d < 2; ++d) {
                component.integrated[d] = mask & (1 << d);
                double const factor = Kokkos::abs(component.edge_factor(k, d));
                dual *= component.integrated[d] ? factor : 1. / factor;
                measure *= component.spacing[d] * (component.nyquist(k, d) ? .5 : 1.);
            }
            EXPECT_NEAR(fourier_hodge(component, k), dual, 1.e-12);
            EXPECT_NEAR(
                    sil::feec::fourier_mass(component, k),
                    measure * Kokkos::norm(component.correction(k)),
                    1.e-11);
        }
        double gram = 0.;
        for (int d = 0; d < nodes.dimension; ++d) {
            auto edge = nodes;
            edge.integrated[d] = true;
            double const diff = 2. * std::sin(.5 * nodes.angle(k, d));
            gram += diff * diff * sil::feec::fourier_mass(edge, k);
        }
        EXPECT_NEAR(
                fourier_laplacian_symbol(nodes, k, Formulation::FEEC),
                gram / sil::feec::fourier_mass(nodes, k),
                1.e-11);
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

double integrated_derivative(
        sil::exterior::MappedVertexDerivative const& derivative,
        Kokkos::View<double*> const& volume,
        int axis)
{
    double sum = 0.;
    Kokkos::parallel_reduce(
            "integrated derivative",
            volume.extent_int(0),
            KOKKOS_LAMBDA(int p, double& total) {
                double value = 0.;
                derivative.pairs(p, axis, [&](int left, int right, double weight) {
                    value += .5 * weight * (Kokkos::sin(.37 * right) - Kokkos::sin(.37 * left));
                });
                total += volume(p) * value;
            },
            sum);
    return sum;
}

TEST(PeriodicHodge, MappedFluxConservation)
{
    constexpr int n = 8, cells = n * n * n;
    sil::exterior::PeriodicMapping::Vertices delta("warp", cells);
    Kokkos::View<double*> volume("volume", cells);
    auto warp = Kokkos::create_mirror(delta);
    auto weights = Kokkos::create_mirror(volume);
    for (int p = 0; p < cells; ++p) {
        weights(p) = 1. + .1 * std::cos(.29 * p);
        for (int i = 0; i < 3; ++i)
            warp(p, i) = .03 * std::sin((.12 + .07 * i) * p);
    }
    Kokkos::deep_copy(delta, warp);
    Kokkos::deep_copy(volume, weights);
    for (auto method :
         {Reconstruction::Constant,
          Reconstruction::Lagrange2,
          Reconstruction::Spline3,
          Reconstruction::Fourier}) {
        SCOPED_TRACE(int(method));
        sil::exterior::MappedVertexDerivative const
                derivative({n, 1., method}, {delta, n, 1.}, volume);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(integrated_derivative(derivative, volume, axis), 0., 1.e-11);
    }
}

struct FaceDirection : sil::tensor::TensorNaturalIndex<Axis<0>, Axis<1>, Axis<2>>
{
};
struct OtherFaceDirection : sil::tensor::TensorNaturalIndex<Axis<0>, Axis<1>, Axis<2>>
{
};

TEST(PeriodicHodge, MappedPhysicalProjection)
{
    using Map = sil::exterior::PeriodicMapping;
    using Face = sil::tensor::TensorAntisymmetricIndex<
            sil::tensor::Covariant<FaceDirection>,
            sil::tensor::Covariant<OtherFaceDirection>>;
    using Mesh = ddc::DiscreteDomain<Grid<0>, Grid<1>, Grid<2>>;
    constexpr int n = 4;
    constexpr double h = .35;
    Mesh const mesh(Mesh::discrete_element_type(0, 0, 0), Mesh::discrete_vector_type(n, n, n));
    ddc::DiscreteDomain<Grid<0>, Grid<1>, Grid<2>, Face> const
            faces(mesh, sil::tensor::TensorAccessor<Face>::domain());
    ddc::Chunk u(faces, ddc::DeviceAllocator<double>()),
            result(faces, ddc::DeviceAllocator<double>()),
            scratch(faces, ddc::DeviceAllocator<double>());
    ddc::Chunk host(faces, ddc::HostAllocator<double>());
    int index = 0;
    ddc::host_for_each(faces, [&](auto i) { host(i) = std::sin(.19 * ++index); });
    ddc::parallel_deepcopy(u.span_view(), host.span_cview());
    Map::Vertices delta("displacement", mesh.size());
    auto warp = Kokkos::create_mirror(delta);
    for (int i = 0; i < mesh.size(); ++i)
        for (int d = 0; d < 3; ++d)
            warp(i, d) = .02 * h * std::sin(.35 * i + d);
    Kokkos::deep_copy(delta, warp);
    sil::exterior::Cochain const input {sil::tensor::Tensor(u)},
            output {sil::tensor::Tensor(result)};
    sil::exterior::Form const physical {sil::tensor::Tensor(scratch)};
    Exec const exec;
    // Projection of the physical reconstruction is the identity on the
    // represented space, even with non-unit spacing and a varying metric.
    for (auto method :
         {Reconstruction::Lagrange1, Reconstruction::Spline3, Reconstruction::Fourier}) {
        SCOPED_TRACE(int(method));
        auto const reference = sil::feec::periodic_feec_hodge(h, n, method);
        sil::feec::MappedPeriodicHodge const gram({delta, n, h}, reference, method);
        auto const prepared = gram.prepare(exec, 0, input);
        gram(exec, output, [&](auto const& point) {
            gram(exec, physical, prepared, point);
            return physical;
        });
        auto const actual
                = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), result.span_cview());
        ddc::host_for_each(faces, [&](auto i) { EXPECT_NEAR(actual(i), host(i), 1.e-10); });
    }
}

TEST(PeriodicHodge, MappedGramAndInverse)
{
    using Map = sil::exterior::PeriodicMapping;
    using One = sil::tensor::Covariant<sil::tensor::TensorNaturalIndex<Axis<0>, Axis<1>, Axis<2>>>;
    constexpr int n = 6, cells = n * n * n;
    Map::Vertices delta("warp", cells);
    auto warp = Kokkos::create_mirror(delta);
    Kokkos::View<double*> data("one-form", 3 * cells), reference("reference", 3 * cells);
    auto input = Kokkos::create_mirror(data);
    for (int i = 0; i < 3 * cells; ++i)
        input(i) = std::sin(0.37 * i) + std::cos(.55 * i);
    for (auto method :
         {Reconstruction::Constant,
          Reconstruction::Lagrange2,
          Reconstruction::Spline3,
          Reconstruction::Fourier}) {
        SCOPED_TRACE(int(method));
        auto const hodge = sil::feec::periodic_feec_hodge(1., n, method);
        Kokkos::deep_copy(reference, input);
        hodge.mass<One>(reference.data());
        auto const expected = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), reference);
        for (bool mapped : {false, true}) {
            for (int i = 0; i < cells; ++i)
                for (int a = 0; a < 3; ++a)
                    warp(i, a) = mapped ? .015 * std::sin(.2 * i + a) : 0.;
            Kokkos::deep_copy(delta, warp);
            sil::feec::MappedPeriodicHodge const gram({delta, n, 1.}, hodge, method);
            Kokkos::deep_copy(data, input);
            gram.mass<One>(data.data());
            auto values = Kokkos::create_mirror(data);
            Kokkos::deep_copy(values, data);
            double diff = 0.;
            for (int i = 0; i < 3 * cells; ++i)
                diff = std::max(diff, std::abs(values(i) - expected(i)));
            if (mapped)
                EXPECT_GT(diff, 1.e-4);
            else
                EXPECT_LT(diff, 1.e-11);
            gram.mass<One>(data.data(), true);
            Kokkos::deep_copy(values, data);
            double error = 0.;
            for (int i = 0; i < 3 * cells; ++i)
                error = std::max(error, std::abs(values(i) - input(i)));
            EXPECT_LT(error, 1.e-10);
        }
    }
}
} // namespace
