// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <numbers>

#include <gtest/gtest.h>
#include <similie/exterior/concepts.hpp>
#include <similie/exterior/discrete_hodge_star/periodic_hodge.hpp>
#include <similie/exterior/quadrature/periodic_trapezoid.hpp>
#include <similie/exterior/reduction_and_reconstruction/structured_form.hpp>
#include <similie/feec/galerkin.hpp>
#include <similie/feec/hodge_laplacian.hpp>
#include <similie/feec/mixed_hodge.hpp>
#include <similie/feec/periodic_hodge.hpp>

namespace {
using namespace sil::exterior;
using Exec = Kokkos::DefaultExecutionSpace;
using Block = Kokkos::View<double*>;
using Method = sil::basis_function::Reconstruction;
using Rule = FormQuadrature<2, Exec::memory_space>;

Block axis(int n, double length)
{
    Block line("coordinates", n + 1);
    auto h = Kokkos::create_mirror(line);
    for (int i = 0; i <= n; ++i)
        h(i) = length * i / n;
    Kokkos::deep_copy(line, h);
    return line;
}

// F(x,y) = (a x + b sin(y), y), including a periodic, non-affine shear.
struct Shear
{
    double a, b, step;
    KOKKOS_FUNCTION MapSample2D
    operator()(std::array<int, 2> const& cell, std::array<double, 2> const& p) const
    {
        return {{{{a, 0.}, {b * Kokkos::cos(step * (cell[1] + p[1])), 1.}}}};
    }
};

// Cyclic yz, zx, xy corresponds to ordered yz, -xz, xy.
template <int K, class Space, class Visit>
void for_each_layout_row(StructuredComplex3D const& grid, Space const& space, Visit const& visit)
{
    for (int row = 0; row < grid.space<K>().size(); ++row) {
        if (!grid.active<K>(row))
            continue;
        int const node = row / space.components, axis = row % space.components;
        int const col = space
                                .row(K == 2 ? 2 - axis : axis,
                                     {node % grid.nx,
                                      node / grid.nx % grid.ny,
                                      node / (grid.nx * grid.ny)});
        visit(row, col, K == 2 && axis == 1 ? -1. : 1.);
    }
}

template <int Degree>
void compare_form_layouts()
{
    using Host = Kokkos::HostSpace;
    using Field = typename StructuredFormWeights<Degree>::Field;
    Kokkos::View<double*, Host> x("coordinates", 5);
    for (int i = 0; i <= 4; ++i)
        x(i) = .5 * i;
    sil::basis_function::TensorProductBasis<3> const basis(
            {Method::Lagrange2, Method::Spline3, Method::Fourier});
    FormQuadrature3D<Host> const
            rule(basis, x, x, x, {}, {}, GridTopology3D::Open, 2, {false, false, true});
    auto const grid = rule.grid();
    TensorProductComplex<3> const complex {{4, 4, 4}, {false, false, true}};
    auto const space = complex.space<Degree>();
    TensorProductReconstruction const compact(space);
    StructuredFormReconstruction<Degree> const padded;
    auto const interleaved = grid.space<Degree>();
    static_assert(sil::basis_function::BasisFunctionEvaluatorNDConcept<
                  StructuredFormReconstruction<Degree>,
                  FormQuadrature3D<Host>::Point,
                  Kokkos::View<double**, Host>,
                  Field>);
    Kokkos::View<double*, Host> u("compact", space.size()), dual("compact load", space.size());
    Kokkos::View<double**, Host> v("interleaved", interleaved.size(), 1),
            load("interleaved load", interleaved.size(), 1);
    for_each_layout_row<Degree>(grid, space, [&](int row, int col, double sign) {
        u(col) = std::sin(.37 * col);
        v(row, 0) = sign * u(col);
    });
    for (int q = 0; q < rule.size(); ++q) {
        auto const point = rule.point(q);
        Field const expected = MapSample3D::change_order<Degree>(compact(point, u));
        Field const actual = padded(point, v);
        for (int d = 0; d < space.components; ++d)
            EXPECT_NEAR(actual[d], expected[d], 1.e-12);
        Field test {};
        for (int d = 0; d < space.components; ++d)
            test[d] = std::cos(.17 * q + d);
        compact.adjoint(dual, point, MapSample3D::change_order<Degree>(test));
        padded.adjoint(load, point, test);
    }
    for_each_layout_row<Degree>(grid, space, [&](int row, int col, double sign) {
        EXPECT_NEAR(load(row, 0), sign * dual(col), 1.e-11);
    });
}

TEST(FormSpace, StructuredAndCompactReconstruction)
{
    compare_form_layouts<0>();
    compare_form_layouts<1>();
    compare_form_layouts<2>();
    compare_form_layouts<3>();
}

TEST(FormSpace, MixedMappedLaplacian)
{
    double const pi = std::numbers::pi;
    for (int n : {7, 8}) {
        auto const coords = std::array {axis(4, 1.), axis(n, 2 * pi)};
        for (Method method : {Method::Lagrange1, Method::Lagrange2, Method::Spline3}) {
            sil::basis_function::TensorProductBasis<2> const basis({method, Method::Fourier});
            Rule const
                    rule(basis,
                         coords,
                         {false, true},
                         GaussLegendreQuadrature<1, 4> {},
                         PeriodicTrapezoidQuadrature<2> {});
            using Evaluator = TensorProductReconstruction<TensorProductComplex<2>::Space<1>>;
            static_assert(sil::basis_function::BasisFunctionEvaluatorNDConcept<
                          Evaluator,
                          Rule::Point,
                          Block,
                          Form<std::array<double, 2>>>);
            EXPECT_THROW(
                    (sil::feec::GalerkinComplex(Exec(), rule, Shear {0., 0., 1.})),
                    std::invalid_argument);
            for (double shear : {0., .35}) {
                Exec const exec;
                sil::feec::GalerkinComplex complex(exec, rule, Shear {1.5, shear, 2 * pi / n});
                auto const nodes = complex.space<0>();
                int const size = nodes.size();
                EXPECT_EQ(size, 5 * n);
                EXPECT_EQ(complex.space<1>().size(), 9 * n);
                EXPECT_EQ(complex.space<2>().size(), 4 * n);
                sil::feec::HodgeLaplacian<0, 2, decltype(complex), Exec::memory_space> lap(complex);
                Kokkos::View<double**> input("potential", size, 1), output("balance", size, 1);
                auto values = Kokkos::create_mirror(input);
                // The exact energy of sin(2 y) is 4 pi a, independent of shear.
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i <= 4; ++i)
                        values(nodes.row(0, {i, j}), 0) = std::sin(4 * pi * j / n);
                Kokkos::deep_copy(input, values);
                lap.apply(exec, input, output);
                auto result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), output);
                double energy = 0., balance = 0.;
                for (int i = 0; i < size; ++i) {
                    energy += values(i, 0) * result(i, 0);
                    balance += result(i, 0);
                }
                EXPECT_NEAR(energy, 6 * pi, 1.e-10);
                EXPECT_NEAR(balance, 0., 1.e-11);
                // Setting the upper flux to Du eliminates the mixed constraint.
                sil::feec::MixedHodgeSystem<0, 2, decltype(complex), Exec::memory_space> mixed(
                        complex);
                Kokkos::View<double**, Kokkos::LayoutLeft> state("mixed", mixed.size(), 1),
                        residual("residual", mixed.size(), 1);
                Block const potential = Kokkos::subview(state, std::pair {0, size}, 0);
                Block const flux = Kokkos::subview(state, std::pair {size, int(mixed.size())}, 0);
                Kokkos::deep_copy(potential, Kokkos::subview(input, Kokkos::ALL, 0));
                complex.derivative<0>(potential, flux);
                mixed.apply(exec, state, residual);
                auto const rows
                        = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), residual);
                for (int i = 0; i < mixed.size(); ++i)
                    EXPECT_NEAR(rows(i, 0), i < size ? result(i, 0) : 0., 1.e-11);
                Kokkos::deep_copy(input, 1.);
                lap.apply(exec, input, output);
                Kokkos::deep_copy(result, output);
                for (int i = 0; i < size; ++i)
                    EXPECT_NEAR(result(i, 0), 0., 1.e-12);
                if (method == Method::Spline3)
                    continue;
                // The logical x-coordinate has physical gradient (1,-b cos y)/a.
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i <= 4; ++i)
                        values(nodes.row(0, {i, j}), 0) = .25 * i;
                Kokkos::deep_copy(input, values);
                lap.apply(exec, input, output);
                Kokkos::deep_copy(result, output);
                energy = 0.;
                for (int i = 0; i < size; ++i)
                    energy += values(i, 0) * result(i, 0);
                EXPECT_NEAR(energy, pi * (2 + shear * shear) / 1.5, 1.e-10);
            }
        }
    }
}

// With a cell-local constant basis and an orthogonal map each mass is diagonal.
// Row sums include the clipped supports at the two open ends.
struct DiagonalInverse
{
    std::array<Block, 2> diagonal;

    template <int K>
    void operator()(Exec const& exec, Block const& data) const
    {
        Block const weights = diagonal[K];
        Kokkos::parallel_for(
                "diagonal mass solve",
                Kokkos::RangePolicy<Exec>(exec, 0, data.size()),
                KOKKOS_LAMBDA(int i) { data(i) /= weights(i); });
    }
};

void accumulate(Block const& target, Block const& term)
{
    Kokkos::parallel_for(
            "sum fluxes",
            target.size(),
            KOKKOS_LAMBDA(int i) { target(i) += term(i); });
}

TEST(FormSpace, OneFormFluxElimination)
{
    Exec const exec;
    GaussLegendreQuadrature<1, 1> const line;
    sil::basis_function::TensorProductBasis<2> const basis({Method::Constant, Method::Constant});
    Rule const rule(basis, std::array {axis(4, 1.), axis(4, 2.)}, {false, true}, line, line);
    Shear const map {1.5, 0., .5};
    sil::feec::GalerkinComplex pairing(exec, rule, map);
    int const n = pairing.block_size<1>(), lower = pairing.block_size<0>();
    DiagonalInverse inverse {{Block("node weights", lower), Block("edge weights", n)}};
    Kokkos::deep_copy(inverse.diagonal[0], 1.);
    Kokkos::deep_copy(inverse.diagonal[1], 1.);
    pairing.mass<0>(inverse.diagonal[0]);
    pairing.mass<1>(inverse.diagonal[1]);
    sil::feec::GalerkinComplex complex(exec, rule, map, inverse);
    sil::feec::HodgeLaplacian<1, 2, decltype(complex), Exec::memory_space> lap(complex);
    // The mixed operator only needs the forward pairings.
    sil::feec::MixedHodgeSystem<1, 2, decltype(pairing), Exec::memory_space> mixed(pairing);
    Kokkos::View<double**, Kokkos::LayoutLeft> state("state", mixed.size(), 1),
            residual("residual", mixed.size(), 1), weak("load", n, 1);
    Block const u = Kokkos::subview(state, std::pair {0, n}, 0);
    Block const sigma = Kokkos::subview(state, std::pair {n, n + lower}, 0);
    Block const tau = Kokkos::subview(state, std::pair {n + lower, int(mixed.size())}, 0);
    EXPECT_THROW(complex.inverse_mass<0>(u), std::invalid_argument);
    auto values = Kokkos::create_mirror(u);
    for (int i = 0; i < n; ++i)
        values(i) = std::sin(.37 * i);
    Kokkos::deep_copy(u, values);
    Block work("work", n), result("laplacian", n);
    Kokkos::deep_copy(work, u);
    complex.derivative<1>(u, tau);
    complex.codifferential<1>(work, sigma);
    mixed.apply(exec, state, residual);
    lap.apply(exec, state, weak);
    Kokkos::deep_copy(work, u);
    composed_laplacian<1, 2>(complex, work, result, sigma, tau, accumulate);
    complex.mass<1>(result);
    auto const rows = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), residual);
    auto const direct = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), weak);
    auto const load = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
    for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(load(i), direct(i, 0), 1.e-11);
        EXPECT_NEAR(rows(i, 0), direct(i, 0), 1.e-11);
    }
    for (int i = n; i < mixed.size(); ++i)
        EXPECT_NEAR(rows(i, 0), 0., 1.e-11);
}

TEST(FormSpace, DualCellsOnMappedStrip)
{
    Exec const exec;
    double const step = std::numbers::pi / 4., b = .35;
    auto const coords = std::array {axis(4, 1.), axis(8, 8. * step)};
    sil::basis_function::TensorProductBasis<2> const basis({Method::Lagrange2, Method::Fourier});
    TensorProductComplex<2> const grid {{4, 8}, {false, true}};
    auto const nodes = grid.space<0>();
    auto const edges = grid.space<1>();
    Block u("x", nodes.size()), du("dx", edges.size()), flux("dual", edges.size());
    auto h = Kokkos::create_mirror(u);
    for (int j = 0; j < 8; ++j)
        for (int i = 0; i <= 4; ++i)
            h(nodes.row(0, {i, j})) = .25 * i;
    Kokkos::deep_copy(u, h);
    Incidence<0, TensorProductComplex<2>> {grid}(exec, du, u);
    DualCellHodge<1, 2, Exec, Shear> const
            star(exec,
                 Shear {1.5, b, step},
                 basis,
                 coords,
                 grid.periodic,
                 GaussLegendreQuadrature<1, 4> {});
    EXPECT_THROW(star(exec, du, du), std::invalid_argument);
    star(exec, flux, du);
    auto result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), flux);
    for (int j = 0; j < 8; ++j) {
        double const y = j * step;
        // |J| J^{-1} J^{-T} dx = ((1+b² cos²(y))/a, -b cos(y)).
        double const integral = step + .5 * b * b * (step + std::cos(2 * y) * std::sin(step));
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(result(edges.row(0, {i, j})), integral / 1.5, 1.e-10);
        for (int i = 0; i <= 4; ++i)
            EXPECT_NEAR(
                    result(edges.row(1, {i, j})),
                    -b * std::cos(y + .5 * step) * (i == 0 || i == 4 ? .125 : .25),
                    1.e-11);
    }
}

struct Oblique
{
    KOKKOS_FUNCTION MapSample3D
    operator()(std::array<int, 3> const&, std::array<double, 3> const&) const
    {
        MapSample3D sample {};
        sample.tangent = {{{2., 0., 0.}, {.5, 3., 0.}, {0., 0., 4.}}};
        sample.finish();
        return sample;
    }
};

template <int K>
void check_form_transform(MapSample3D const& map)
{
    constexpr int count = K == 0 || K == 3 ? 1 : 3;
    std::array<double, 3> const u {2., -3., 5.}, v {-.5, 1.5, 2.};
    auto physical = u, load = v;
    map.transform<K, false>(physical.data(), physical.data());
    map.transform<K, true>(v.data(), load.data());
    double left = 0., right = 0.;
    for (int i = 0; i < count; ++i) {
        left += physical[i] * v[i];
        right += u[i] * load[i];
    }
    EXPECT_NEAR(std::abs(map.determinant) * left, right, 1.e-12);
    auto mass = u;
    map.star<K>(mass.data());
    map.transform<K, true>(physical.data(), physical.data());
    for (int i = 0; i < count; ++i)
        EXPECT_NEAR(physical[i], mass[i], 1.e-12);
}

// Compare each staged derivative with incidence followed by direct
// reconstruction. Vary the tangent by point to detect index shifts.
template <int Degree, bool DiagonalOnly>
void check_stencil_response(FormQuadrature3D<Exec::memory_space> const& rule)
{
    using Stencil = QuadratureStencil<Exec::memory_space, StructuredFormWeights<Degree>>;
    constexpr int n = Stencil::components;
    Exec const exec;
    auto const grid = rule.grid();
    Block input("input", grid.space<Degree - 1>().size()),
            derivative("derivative", grid.space<Degree>().size()),
            actual("staged", n * rule.size()), expected("direct", n * rule.size());
    Kokkos::parallel_for(
            "input",
            Kokkos::RangePolicy<Exec>(exec, 0, input.size()),
            KOKKOS_LAMBDA(int row) { input(row) = Kokkos::sin(.43 * row); });
    Incidence<Degree - 1, StructuredComplex3D> {grid}(exec, derivative, input);
    Kokkos::parallel_for(
            "direct derivative",
            Kokkos::RangePolicy<Exec>(exec, 0, rule.size()),
            KOKKOS_LAMBDA(int q) {
                auto const value
                        = StructuredFormReconstruction<Degree> {}(rule.point(q), derivative);
                for (int d = 0; d < n; ++d)
                    expected(n * q + d) = (1. + .01 * q + d) * value[d];
            });
    // Leave a partial final batch for both the scalar and vector cases.
    for_each_stencil_response<DiagonalOnly>(
            exec,
            rule,
            sil::exterior::detail::BoundaryRows<Degree - 1, StructuredComplex3D> {grid},
            Stencil {},
            KOKKOS_LAMBDA(int q) {
                std::array<double, n * n> matrix {};
                for (int d = 0; d < n; ++d)
                    matrix[d * n + d] = 1. + .01 * q + d;
                return matrix;
            },
            KOKKOS_LAMBDA(
                    Stencil const&,
                    int q,
                    typename Stencil::Entry const& trial,
                    typename Stencil::Field const& response) {
                for (int d = 0; d < n; ++d)
                    Kokkos::atomic_add(&actual(n * q + d), input(trial.row) * response[d]);
            },
            7
                    * (sizeof(int)
                       + rule.column_capacity<Degree - 1>()
                                 * (sizeof(typename Stencil::Entry) + sizeof(int))
                       + (DiagonalOnly ? 0 : n * n * sizeof(double))));
    auto const a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), actual);
    auto const b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), expected);
    for (int i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(a(i), b(i), 1.e-11) << i;
}

TEST(FormSpace, BatchedFormResponses)
{
    static_assert(StructuredFormWeights<1>::max_columns == 64);
    static_assert(StructuredFormWeights<2>::max_columns == 144);
    static_assert(StructuredFormWeights<3>::max_columns == 108);
    for (bool periodic : {false, true}) {
        sil::basis_function::TensorProductBasis<3> const basis(
                {periodic ? Method::Fourier : Method::Lagrange2,
                 Method::Lagrange1,
                 Method::Spline3});
        FormQuadrature3D<Exec::memory_space> const
                rule(basis,
                     axis(5, 2.),
                     axis(2, 1.),
                     axis(3, 3.),
                     {},
                     {},
                     GridTopology3D::Open,
                     2,
                     {periodic, false, false});
        EXPECT_EQ(rule.column_capacity<0>(), periodic ? 40 : 24);
        EXPECT_EQ(rule.column_capacity<1>(), periodic ? 90 : 46);
        EXPECT_EQ(rule.column_capacity<2>(), periodic ? 65 : 29);
        QuadratureStencil<Exec::memory_space, StructuredFormWeights<1>> stencil;
        sil::exterior::detail::BoundaryRows<0, StructuredComplex3D> const rows {rule.grid()};
        EXPECT_THROW(
                stencil.build_batch(rule, rows, 0, 1, rule.column_capacity<0>() - 1),
                std::invalid_argument);
        EXPECT_THROW(
                stencil.build_batch(rule, rows, rule.size(), 1, rule.column_capacity<0>()),
                std::invalid_argument);
        check_stencil_response<1, false>(rule);
        check_stencil_response<1, true>(rule);
        check_stencil_response<2, false>(rule);
        check_stencil_response<2, true>(rule);
        check_stencil_response<3, false>(rule);
        check_stencil_response<3, true>(rule);
    }
}

template <int K>
void check_derivative_hodge(FormQuadrature3D<Exec::memory_space> const& rule)
{
    using Stencil = QuadratureStencil<Exec::memory_space, StructuredFormWeights<K>>;
    Exec const exec;
    auto const grid = rule.grid();
    int const size = grid.space<K - 1>().size();
    Block x("input", size), dx("derivative", grid.space<K>().size()), direct("direct", size),
            assembled("assembled", size);
    Kokkos::View<double**> load("load", dx.size(), 1);
    Kokkos::parallel_for(
            "input",
            Kokkos::RangePolicy<Exec>(exec, 0, size),
            KOKKOS_LAMBDA(int row) { x(row) = Kokkos::sin(.39 * row); });
    Incidence<K - 1, StructuredComplex3D> const incidence {grid};
    incidence(exec, dx, x);
    for (bool galerkin : {false, true}) {
        Kokkos::deep_copy(exec, load, 0.);
        Kokkos::deep_copy(exec, assembled, 0.);
        Kokkos::parallel_for(
                "direct reduction",
                Kokkos::RangePolicy<Exec>(exec, 0, rule.size()),
                KOKKOS_LAMBDA(int q) {
                    auto const point = rule.point(q);
                    StructuredFormReconstruction<K> const reconstruction;
                    auto const value = reconstruction(point, dx);
                    if (galerkin)
                        sil::feec::integrate_test_form(reconstruction, load, point, value);
                    else
                        reduce_dual_form<K>(load, point, value);
                });
        incidence.adjoint(exec, direct, Kokkos::subview(load, Kokkos::ALL, 0));
        assemble_derivative_hodge<false>(
                exec,
                rule,
                sil::exterior::detail::BoundaryRows<K - 1, StructuredComplex3D> {grid},
                Stencil {},
                KOKKOS_LAMBDA(int) {
                    constexpr int n = Stencil::components;
                    std::array<double, n * n> identity {};
                    for (int d = 0; d < n; ++d)
                        identity[d * n + d] = 1.;
                    return identity;
                },
                galerkin,
                false,
                KOKKOS_LAMBDA(int row, int col, double value) {
                    Kokkos::atomic_add(&assembled(row), value * x(col));
                });
        auto const a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), assembled);
        auto const b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), direct);
        for (int row = 0; row < size; ++row)
            EXPECT_NEAR(a(row), b(row), 1.e-10) << row;
    }
}

TEST(FormSpace, AssembledDerivativeHodge)
{
    auto const x = axis(2, 1.);
    FormQuadrature3D<Exec::memory_space> const rule(2, x, x, x);
    check_derivative_hodge<1>(rule);
    check_derivative_hodge<3>(rule);
}

TEST(FormSpace, PointwiseResponseUsesTrialColumns)
{
    Form<std::array<double, 2>> const trial {2., -1.}, test {3., 4.};
    auto const response = apply_form_matrix({1., 5., 2., 3.}, trial);
    EXPECT_DOUBLE_EQ(response[0], -3.);
    EXPECT_DOUBLE_EQ(response[1], 1.);
    EXPECT_DOUBLE_EQ(coefficient_pairing(test, response), -5.);
}

TEST(FormSpace, PhysicalTransformAndWeightedTranspose)
{
    MapSample3D map = Oblique {}({}, {});
    for (double z : {4., -4.}) {
        map.tangent[2][2] = z;
        map.finish();
        check_form_transform<0>(map);
        check_form_transform<1>(map);
        check_form_transform<2>(map);
        check_form_transform<3>(map);
    }
}


template <int K>
void compare_gram_layouts(FormQuadrature3D<Exec::memory_space> const& mapped)
{
    Exec const exec;
    GaussLegendreQuadrature<1, 2> const line;
    FormQuadrature<3, Exec::memory_space> const
            rule(1, std::array {axis(2, 2.), axis(2, 2.), axis(2, 2.)}, {}, line, line, line);
    sil::feec::GalerkinComplex compact(exec, rule, Oblique {});
    sil::feec::GalerkinComplex padded(exec, mapped);
    auto const space = compact.space<K>();
    auto const grid = mapped.grid();
    Block u("compact", space.size()), v("padded", padded.space<K>().size());
    auto x = Kokkos::create_mirror(u), y = Kokkos::create_mirror(v);
    for_each_layout_row<K>(grid, space, [&](int row, int col, double sign) {
        x(col) = std::cos(.29 * col);
        y(row) = sign * x(col);
    });
    Kokkos::deep_copy(u, x);
    Kokkos::deep_copy(v, y);
    compact.mass<K>(u);
    padded.mass<K>(v);
    Kokkos::deep_copy(x, u);
    Kokkos::deep_copy(y, v);
    for_each_layout_row<K>(grid, space, [&](int row, int col, double sign) {
        EXPECT_NEAR(y(row), sign * x(col), 1.e-11);
    });
    for (int row = 0; row < v.size(); ++row)
        if (!grid.active<K>(row))
            EXPECT_EQ(y(row), 0.);
}

TEST(FormSpace, TabulatedAndAnalyticGram)
{
    std::vector<MappedCell3D> cells(8);
    for (int i = 0; i < 8; ++i)
        for (int n = 0; n < 8; ++n) {
            double const x = (i & 1) + (n & 1);
            double const y = ((i >> 1) & 1) + ((n >> 1) & 1);
            double const z = (i >> 2) + (n >> 2);
            cells[i].vertices[n] = {2 * x + .5 * y, 3 * y, 4 * z};
        }
    auto const coords = axis(2, 2.);
    FormQuadrature3D<Exec::memory_space> const
            mapped(sil::basis_function::TensorProductBasis<3>(1),
                   coords,
                   coords,
                   coords,
                   {},
                   cells);
    compare_gram_layouts<0>(mapped);
    compare_gram_layouts<1>(mapped);
    compare_gram_layouts<2>(mapped);
    compare_gram_layouts<3>(mapped);
}

TEST(FormSpace, OrderedFacePairing)
{
    Exec const exec;
    GaussLegendreQuadrature<1, 2> const line;
    FormQuadrature<3, Exec::memory_space> const
            rule(1, std::array {axis(2, 2.), axis(2, 2.), axis(2, 2.)}, {}, line, line, line);
    sil::feec::GalerkinComplex complex(exec, rule, Oblique {});
    auto const faces = complex.space<2>();
    Block u("face", faces.size()), m("load", faces.size());
    auto h = Kokkos::create_mirror(u);
    for (int c = 0; c < 3; ++c)
        for (int i = faces.offset(c); i < faces.offset(c + 1); ++i)
            h(i) = c + 1.;
    Kokkos::deep_copy(u, h);
    complex.mass<2>(u, m);
    auto gram = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m);
    double energy = 0.;
    for (int i = 0; i < faces.size(); ++i)
        energy += h(i) * gram(i);
    // F maps cyclic (3,-2,1) to (5,-6,4)/24. The volume is 8*24.
    EXPECT_NEAR(energy, 8. * (25. + 36. + 16.) / 24., 1.e-11);
}

TEST(FormSpace, PeriodicCellLocalMassAndTopology)
{
    Exec const exec;
    auto const coords = std::array {axis(4, 1.), axis(4, 2.)};
    GaussLegendreQuadrature<1, 1> const line;
    sil::basis_function::TensorProductBasis<2> const basis({Method::Constant, Method::Constant});
    EXPECT_FALSE(basis.commuting());
    Rule const rule(basis, coords, {true, true}, line, line);
    sil::feec::GalerkinComplex complex(exec, rule, Shear {1., 0., .5});
    Block u("samples", 16), output("integrals", 16);
    Kokkos::deep_copy(u, 2.);
    complex.mass<0>(u, output);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), output);
    for (int i = 0; i < 16; ++i)
        EXPECT_DOUBLE_EQ(h(i), .25);
    Rule const strip(basis, coords, {false, true}, line, line);
    sil::feec::GalerkinComplex open(exec, strip, Shear {1., 0., .5});
    Block v("open", 20), m("load", 20);
    Kokkos::deep_copy(v, 2.);
    open.mass<0>(v, m);
    auto result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m);
    for (int i = 0; i < 20; ++i)
        EXPECT_DOUBLE_EQ(result(i), i % 5 == 0 || i % 5 == 4 ? .125 : .25);
    sil::basis_function::TensorProductBasis<2> const spectral({Method::Fourier, Method::Lagrange1});
    EXPECT_THROW((Rule(spectral, coords, {false, true}, line, line)), std::invalid_argument);
}

template <int K>
void compare_periodic_symbols()
{
    Exec const exec;
    auto const coords = std::array {axis(8, 8.), axis(2, 2.)};
    Shear const identity {1., 0., 1.};
    GaussLegendreQuadrature<1, 4> const line;
    for (auto method :
         {Method::Constant,
          Method::Lagrange1,
          Method::Lagrange2,
          Method::Spline1,
          Method::Spline3,
          Method::Fourier}) {
        SCOPED_TRACE(::testing::Message() << "basis " << int(method) << " degree " << K);
        sil::basis_function::TensorProductBasis<2> const basis({method, Method::Constant});
        Rule const rule(basis, coords, {true, true}, line, line);
        sil::feec::GalerkinComplex complex(exec, rule, identity);
        auto const space = complex.template space<K>();
        DualCellHodge<K, 2, Exec, Shear> const
                star(exec, identity, basis, coords, {true, true}, line);
        Block u("controls", space.size()), dual("dual integrals", space.size()),
                load("test loads", space.size());
        auto h = Kokkos::create_mirror(u);
        int const k = method == Method::Constant ? 4 : 1;
        double const angle = k * std::numbers::pi / 4.;
        // The separable quadratic operator averages both element origins.
        // Shift the input by one cell, then undo the shift on the loads.
        int const origins = method == Method::Lagrange2 ? 2 : 1;
        std::array<double, 8> a {}, b {};
        for (int shift = 0; shift < origins; ++shift) {
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 8; ++i)
                    h(space.row(0, {i, j})) = std::cos(angle * (i + shift));
            Kokkos::deep_copy(u, h);
            star(exec, dual, u);
            complex.template mass<K>(u, load);
            auto const strong = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dual);
            auto const weak = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), load);
            for (int i = 0; i < 8; ++i) {
                int const row = space.row(0, {i - shift, 0});
                a[i] += strong(row) / origins;
                b[i] += weak(row) / origins;
            }
        }
        // The separable operators take samples. Convert both arguments
        // of the weak pairing from controls to samples.
        double const trace = method == Method::Spline3 ? (2. + std::cos(angle)) / 3. : 1.;
        auto const strong = periodic_strong_spectrum(8, method)[k];
        auto const weak = sil::feec::periodic_mass_spectrum(8, method)[k];
        for (int i = 0; i < 8; ++i) {
            double const sample = trace * std::cos(angle * i);
            EXPECT_NEAR(a[i], sample * (K ? strong.edge : strong.nodal), 1.e-10);
            EXPECT_NEAR(b[i], trace * sample * (K ? weak.edge : weak.nodal), 1.e-10);
        }
    }
}

TEST(FormSpace, PeriodicHodgeMatchesSeparableSymbols)
{
    compare_periodic_symbols<0>();
    compare_periodic_symbols<1>();
}

// Differentiate the interpolant independently of the tabulated edge
// functions, including the wrap at the end of the periodic coordinate.
TEST(FormSpace, ReconstructionCommutesWithIncidence)
{
    using Host = Kokkos::HostSpace;
    using Values = Kokkos::View<double*, Host>;
    double constexpr epsilon = 1.e-5;
    std::array<double, 3> const offsets {.37 - epsilon, .37, .37 + epsilon};
    for (bool periodic : {false, true}) {
        for (auto method :
             {Method::Lagrange1,
              Method::Lagrange2,
              Method::Spline1,
              Method::Spline3,
              Method::Fourier}) {
            if (!periodic && method == Method::Fourier)
                continue;
            sil::basis_function::TensorProductBasis<1> const basis(std::array {method});
            ASSERT_TRUE(basis.commuting());
            sil::basis_function::FormBasisTable<Host> const
                    table(method, axis(8, 2.), periodic, offsets);
            TensorProductComplex<1> const grid {{8}, {periodic}};
            TensorProductReconstruction const nodal(grid.space<0>());
            TensorProductReconstruction const edge(grid.space<1>());
            Values u("control", grid.space<0>().size()), du("difference", grid.space<1>().size());
            for (int i = 0; i < u.size(); ++i)
                u(i) = std::sin(.74 * i) + .1 * (i % 2);
            Incidence<0, TensorProductComplex<1>> {
                    grid}(Kokkos::DefaultHostExecutionSpace(), du, u);
            Kokkos::DefaultHostExecutionSpace().fence();
            for (int i = 0; i < 8; ++i) {
                SCOPED_TRACE(
                        ::testing::Message()
                        << "basis " << int(method) << " periodic " << periodic << " cell " << i);
                auto const point = [&](int q) {
                    return FormQuadrature<1, Host>::Point {{i}, {offsets[q]}, {&table(i, q)}};
                };
                double const derivative
                        = (nodal(point(2), u)[0] - nodal(point(0), u)[0]) / (.5 * epsilon);
                EXPECT_NEAR(edge(point(1), du)[0], derivative, 1.e-8);
            }
        }
    }
}

template <class Complex>
void check_incidence(Complex const& grid)
{
    Exec const exec;
    Block u("vertex", grid.template space<0>().size()), du("edge", grid.template space<1>().size()),
            w("test", du.size()), t("transpose", u.size()),
            f("face", grid.template space<2>().size()),
            v("volume", grid.template space<3>().size());
    auto a = Kokkos::create_mirror(u), b = Kokkos::create_mirror(w);
    for (int i = 0; i < u.size(); ++i)
        a(i) = std::cos(.4 * i);
    for (int i = 0; i < w.size(); ++i)
        b(i) = std::sin(.1 * i);
    Kokkos::deep_copy(u, a);
    Kokkos::deep_copy(w, b);
    Incidence<0, Complex> const grad {grid};
    Incidence<1, Complex> const curl {grid};
    Incidence<2, Complex> const div {grid};
    static_assert(LinearFieldOperatorConcept<decltype(grad), Exec, Block>);
    static_assert(DiscreteFormSpaceConcept<decltype(grid.template space<2>())>);
    grad(exec, du, u);
    grad.adjoint(exec, t, w);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), du);
    auto r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), t);
    double diff = 0.;
    for (int i = 0; i < u.size(); ++i)
        diff += a(i) * r(i);
    for (int i = 0; i < w.size(); ++i)
        diff -= b(i) * h(i);
    EXPECT_NEAR(diff, 0., 1.e-12);
    curl(exec, f, du);
    auto face = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f);
    for (int i = 0; i < f.size(); ++i)
        EXPECT_NEAR(face(i), 0., 1.e-13);
    curl(exec, f, w);
    div(exec, v, f);
    auto volume = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
    for (int i = 0; i < v.size(); ++i)
        EXPECT_NEAR(volume(i), 0., 1.e-13);
}

TEST(FormSpace, IncidenceAndTranspose)
{
    check_incidence(TensorProductComplex<3> {{2, 3, 4}, {false, true, false}});
}

TEST(FormSpace, StructuredIncidenceAndTranspose)
{
    check_incidence(StructuredComplex3D {4, 3, 6, GridTopology3D::Open});
    check_incidence(StructuredComplex3D {4, 3, 6, GridTopology3D::Open, {true, false, true}});
    StructuredComplex3D const cylinder {4, 3, 6, GridTopology3D::Cylindrical};
    check_incidence(cylinder);
    EXPECT_EQ(cylinder.row<0>(0, 0, 1, 3), cylinder.row<0>(0, 0, 1, 0));
    EXPECT_NE(cylinder.row<3>(0, 0, 1, 3), cylinder.row<3>(0, 0, 1, 0));
    int faces = 0;
    cylinder.boundary<2>(0, [&](int, double) { ++faces; });
    EXPECT_EQ(faces, 5);
}
} // namespace
