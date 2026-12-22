// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <type_traits>

#include <similie/exterior/reduction_and_reconstruction/structured_form.hpp>
#include <similie/exterior/staged_operator/quadrature_stencil.hpp>

#include <Kokkos_Core.hpp>

namespace sil::exterior {

// A primal K-cell indexes its complementary (3-K)-cell. Average over
// shifted dual grids, projecting Fourier axes onto the staggered grid.
// Pull back the physical form before integrating the logical intervals.
template <int K, class Point, class Action>
KOKKOS_FUNCTION void for_each_dual_cell(Point const& point, Action const& action)
{
    auto const space = point.grid.template space<K>();
    for (int c = 0; c < space.components; ++c) {
        typename StructuredFormWeights<K>::Field direction {};
        if (point.map)
            direction = point.map->template pullback_row<3 - K>(c);
        else
            direction[c] = 1.;
        basis_function::for_each_dual_weight<3>(
                point.line,
                space.mask(c),
                {point.i, point.j, point.k},
                point.lower,
                [&](auto const& index, auto const&, double weight) {
                    int const row = space.row(c, index);
                    if (row < 0)
                        return;
                    auto oriented = direction;
                    for (double& value : oriented)
                        value *= point.reference_weight * weight;
                    action(row, oriented);
                });
    }
}

template <class Point, class Action>
KOKKOS_FUNCTION void for_each_dual_edge(Point const& point, Action const& action)
{
    for_each_dual_cell<2>(point, action);
}

// Compose dual integration with the transpose incidence. Each
// signed contribution is visited separately, including shared edges.
template <int K = 2, class Point, class Incidence, class Action>
KOKKOS_FUNCTION void for_each_dual_boundary(
        Point const& point,
        Incidence const& incidence,
        Action const& action)
{
    for_each_dual_cell<K>(point, [&](int cell, auto const& weight) {
        incidence.for_each(cell, [&](int row, double sign) {
            auto oriented = weight;
            for (double& value : oriented)
                value *= sign;
            action(row, oriented);
        });
    });
}

// A Galerkin test uses the same weighted basis. A strong test instead
// integrates along the dual boundary of the trial space.
template <
        bool DiagonalOnly,
        class Exec,
        class Rule,
        class Incidence,
        class Stencil,
        class Tangent,
        class Add>
void assemble_derivative_hodge(
        Exec const& exec,
        Rule const& rule,
        Incidence const& incidence,
        Stencil const& stencil,
        Tangent const& tangent,
        bool galerkin,
        bool upper_triangle,
        Add const& add,
        std::size_t budget = 128u << 20)
{
    for_each_stencil_response<DiagonalOnly>(
            exec,
            rule,
            incidence,
            stencil,
            tangent,
            KOKKOS_LAMBDA(
                    Stencil const& batch,
                    int q,
                    typename Stencil::Entry const& trial,
                    typename Stencil::Field const& response) {
                auto const point = rule.point(q);
                if (!galerkin) {
                    for_each_dual_boundary<
                            Stencil::source_degree
                            + 1>(point, incidence, [&](int row, auto const& test) {
                        if ((!DiagonalOnly || row == trial.row)
                            && (!upper_triangle || row <= trial.row))
                            add(row, trial.row, coefficient_pairing(test, response));
                    });
                } else if constexpr (DiagonalOnly) {
                    add(trial.row,
                        trial.row,
                        point.weight() * coefficient_pairing(trial.weight, response));
                } else {
                    for (int i = 0; i < batch.count(q); ++i) {
                        auto const& test = batch.entry(q, i);
                        if (!upper_triangle || test.row <= trial.row)
                            add(test.row,
                                trial.row,
                                point.weight() * coefficient_pairing(test.weight, response));
                    }
                }
            },
            budget);
}

template <bool DiagonalOnly, class... Args>
void assemble_face_hodge(Args const&... args)
{
    assemble_derivative_hodge<DiagonalOnly>(args...);
}

template <int K, class Output, class Point, class Field>
KOKKOS_FUNCTION void reduce_dual_form(Output const& output, Point const& point, Field const& value)
{
    for_each_dual_cell<K>(point, [&](int row, auto const& weight) {
        Kokkos::atomic_add(&output(row, 0), coefficient_pairing(weight, value));
    });
}

template <class Output, class Point, class Field>
KOKKOS_FUNCTION void reduce_dual_edges(Output const& output, Point const& point, Field const& value)
{
    reduce_dual_form<2>(output, point, value);
}

// Single-cell shortcut for a constant Cartesian flux.
template <class Output, class Point, class Field>
void reduce_dual_faces(Output const& output, Point point, Field const& current)
{
    point.lower = {.5, .5, .5};
    point.reference_weight = 1.;
    reduce_dual_form<1>(output, point, current);
}

// A cellwise constant physical source needs only one sample when the
// pullback is constant and each dual interval splits into two halves.
template <class Output, class Rule, class Field>
void reduce_cell_flux(Output const& output, Rule const& rule, int cell, Field const& value)
{
    int const begin = cell * rule.points_per_cell();
    auto const point = rule.point(begin);
    if (!point.map && !rule.global_capacity()) {
        reduce_dual_faces(output, point, value);
    } else {
        for (int q = begin; q < begin + rule.points_per_cell(); ++q)
            reduce_dual_form<1>(output, rule.point(q), value);
    }
}

// CUDA extended lambdas require an addressable enclosing function.
template <class Exec, class Quadrature, class Mapping>
void validate_mapping(Exec const& exec, Quadrature const& quadrature, Mapping const& mapping)
{
    int invalid = 0;
    Kokkos::parallel_reduce(
            "validate quadrature mapping",
            Kokkos::RangePolicy<Exec>(exec, 0, quadrature.size()),
            KOKKOS_LAMBDA(int q, int& bad) {
                auto const point = quadrature.point(q);
                double const det = mapping(point.cell, point.coordinates).jacobian_determinant();
                if (!Kokkos::isfinite(det) || !(det > 0.))
                    ++bad;
            },
            invalid);
    if (invalid)
        throw std::invalid_argument("Singular or inverted quadrature mapping");
}

template <
        class Exec,
        class Quadrature,
        class Evaluator,
        class Input,
        class Law,
        class Reduce,
        class Output>
void quadrature_hodge(
        Exec const& exec,
        Quadrature const& quadrature,
        Evaluator const& evaluator,
        Input const& input,
        Law const& law,
        Reduce const& reduce,
        Output const& dual)
{
    Kokkos::parallel_for(
            "discrete Hodge",
            Kokkos::RangePolicy<Exec>(exec, 0, quadrature.size()),
            KOKKOS_LAMBDA(int q) {
                auto const point = quadrature.point(q);
                auto const value = evaluator(point, input);
                reduce(evaluator, dual, point, law(q, point, value));
            });
}

template <int K, class Mapping>
struct MetricPairing
{
    Mapping mapping;
    template <class Point, class Value>
    KOKKOS_FUNCTION Value operator()(int, Point const& point, Value const& value) const
    {
        if constexpr (std::is_null_pointer_v<Mapping>)
            return value; // Both forms are already in the physical frame.
        else
            return mapping(point.cell, point.coordinates).template pairing<K>(value);
    }
};

// Reconstruct, apply the metric in logical coordinates, then reduce.
// A dual integral and a test-form pairing differ only in the sampling
// domain and reduction. The orientation of each dual cell is chosen
// so primal followed by dual has positive orientation.
template <
        int K,
        class Exec,
        class Quadrature,
        class Mapping,
        class Input,
        class Output,
        class Reduce>
void apply_mapped_hodge(
        Exec const& exec,
        Quadrature const& quadrature,
        Mapping const& mapping,
        Input const& input,
        Output const& output,
        Reduce const& reduce,
        bool accumulate = false)
{
    auto const space = quadrature.grid().template space<K>();
    if (input.size() != space.size() || output.size() != input.size()
        || input.data() == output.data())
        throw std::invalid_argument("Expected distinct Hodge input and output of the space size");
    // With precomputed geometry, reconstruction and its transpose apply
    // the map, and the quadrature weight already includes the volume.
    auto const evaluator = [&]() {
        if constexpr (std::is_null_pointer_v<Mapping>)
            return StructuredFormReconstruction<K> {};
        else
            return TensorProductReconstruction(space);
    }();
    if (!accumulate)
        Kokkos::deep_copy(exec, output, 0.);
    quadrature_hodge(
            exec,
            quadrature,
            evaluator,
            input,
            MetricPairing<K, Mapping> {mapping},
            reduce,
            output);
}

template <class Space>
struct DualCellReduction
{
    Space space;
    int component;
    template <class Evaluator, class Output, class Point, class Field>
    KOKKOS_FUNCTION void operator()(
            Evaluator const&,
            Output const& output,
            Point const& point,
            Field const& value) const
    {
        auto index = point.cell;
        for (int d = 0; d < Space::dimension; ++d)
            index[d] += (point.upper_half >> d) & 1;
        Kokkos::atomic_add(&output(space.row(component, index)), point.weight() * value[component]);
    }
};

/** Integrate the metric dual over median dual cells. Each primal
 * direction fixes a midpoint. Each transverse direction contributes
 * two half intervals, clipped at open boundaries. Output entries are
 * dual integrals indexed by the corresponding primal oriented cells.
 * \important This operator and documentation is fully AI-generated.
 */
template <int K, int Dimension, class Exec, class Mapping>
class DualCellHodge
{
    using Space = typename TensorProductComplex<Dimension>::template Space<K>;
    using Rule = FormQuadrature<Dimension, typename Exec::memory_space>;
    Mapping m_mapping;
    std::array<Rule, Space::components> m_rules;

    template <class Coordinates, QuadratureConcept LineRule, std::size_t... C>
    static std::array<Rule, Space::components> rules(
            basis_function::TensorProductBasis<Dimension> const& basis,
            std::array<Coordinates, Dimension> const& coordinates,
            std::array<bool, Dimension> const& periodic,
            LineRule const& line,
            std::index_sequence<C...>)
    {
        return {Rule::dual(basis, coordinates, periodic, Space::mask(C), line)...};
    }

public:
    template <class Coordinates, QuadratureConcept LineRule>
    DualCellHodge(
            Exec const& exec,
            Mapping const& mapping,
            basis_function::TensorProductBasis<Dimension> const& basis,
            std::array<Coordinates, Dimension> const& coordinates,
            std::array<bool, Dimension> const& periodic,
            LineRule const& line)
        : m_mapping(mapping)
        , m_rules(
                  rules(basis,
                        coordinates,
                        periodic,
                        line,
                        std::make_index_sequence<Space::components> {}))
    {
        for (auto const& rule : m_rules)
            validate_mapping(exec, rule, mapping);
    }
    template <class Output, class Input>
    void operator()(Exec const& exec, Output const& output, Input const& input) const
    {
        for (int c = 0; c < Space::components; ++c)
            apply_mapped_hodge<K>(
                    exec,
                    m_rules[c],
                    m_mapping,
                    input,
                    output,
                    DualCellReduction<Space> {m_rules[c].grid().template space<K>(), c},
                    c != 0);
    }
};

namespace detail {
template <class Law>
struct IndexedLaw
{
    Law law;
    template <class Point, class Value>
    KOKKOS_FUNCTION auto operator()(int q, Point const&, Value const& value) const
    {
        return law(q, value);
    }
};
} // namespace detail

// Quadrature discrete Hodge. The pointwise law can be a continuous
// Hodge star, a nonlinear material response, or its linearization.
template <class Exec, class Quadrature, class Evaluator, class Input, class Law, class Reduce>
Kokkos::View<double**, typename Input::memory_space> quadrature_hodge(
        Exec const& exec,
        Quadrature const& quadrature,
        Evaluator const& evaluator,
        Input const& input,
        Law const& law,
        Reduce const& reduce)
{
    Kokkos::View<double**, typename Input::memory_space>
            dual(Kokkos::view_alloc(exec, "dual cochain"), input.extent(0), 1);
    quadrature_hodge(
            exec,
            quadrature,
            evaluator,
            input,
            detail::IndexedLaw<Law> {law},
            reduce,
            dual);
    return dual;
}

namespace detail {
// Sum factorization for face cochains. Expand the last axis first, so
// the global Fourier sum is shared by all transverse quadrature points.
// The reverse sweep contracts either test forms or staggered dual edges.
template <int D, bool Transpose, class Exec, class Rule, class Coarse, class Fine>
void contract_faces(
        Exec const& exec,
        Rule const& rule,
        Coarse const& coarse,
        Fine const& fine,
        bool galerkin)
{
    auto const grid = rule.grid();
    int const p = rule.points_per_axis();
    int const nx = D == 0 ? (grid.nx - 1) * p : grid.nx;
    int const ny = D <= 1 ? (grid.ny - 1) * p : grid.ny;
    Kokkos::parallel_for(
            "face basis contraction",
            Kokkos::RangePolicy<Exec>(exec, 0, fine.extent(0)),
            KOKKOS_LAMBDA(int n) {
                int const x = n % nx, y = n / nx % ny, z = n / (nx * ny);
                int const cell = (D == 0 ? x / p : 0)
                                 + (grid.nx - 1) * ((D <= 1 ? y / p : 0) + (grid.ny - 1) * (z / p));
                int const q = (D == 0 ? x % p : 0)
                              + p * ((D <= 1 ? y % p : 0) + p * (z % p + p * cell));
                auto const point = rule.point(q);
                auto const& line = *point.line[D];
                int const i = D == 0 ? point.i : D == 1 ? point.j : point.k;
                bool const dual = Transpose && !galerkin;
                // A fourth channel carries the angular derivative of the
                // theta-normal face on the collapsed first radial cell.
                for (int a = 0; a < (grid.cylindrical() && !dual ? 4 : 3); ++a) {
                    int const axis = a == 3 ? 2 : a;
                    bool const spans = axis != D;
                    int const count = dual ? line.dual_count(spans) : line.count(spans);
                    double sum = 0.;
                    for (int l = 0; l < count; ++l) {
                        int index = (dual ? i : line.first) + l;
                        if constexpr (D != 2)
                            index = grid.canonical_index(D, index);
                        int row;
                        int column;
                        if constexpr (D == 2) {
                            row = grid.template row<2>(axis, x, y, index);
                            if (row < 0)
                                continue;
                            column = 0;
                        } else {
                            row = D == 1 ? x + grid.nx * (index + grid.ny * z)
                                         : index + grid.nx * (y + ny * z);
                            column = a;
                        }
                        double w;
                        if (dual)
                            w = line.dual_value(l, spans, point.lower[D]);
                        else if (a == 3 && D == 2)
                            w = line.gradient(l);
                        else if (a == 3 && D == 0)
                            w = i == 0 ? 1. : 0.;
                        else
                            w = line.value(l, spans);
                        if (Transpose)
                            Kokkos::atomic_add(&coarse(row, column), w * fine(n, a));
                        else
                            sum += w * coarse(row, column);
                    }
                    if (!Transpose)
                        fine(n, a) = sum;
                }
            });
}

template <class Exec, class Rule, class Input>
auto expand_faces(Exec const& exec, Rule const& rule, Input const& input)
{
    auto const g = rule.grid();
    int const p = rule.points_per_axis();
    using Buffer = Kokkos::View<double* [4], typename Input::memory_space>;
    auto const alloc = Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "face samples");
    Buffer z(alloc, g.nx * g.ny * (g.nz - 1) * p),
            yz(alloc, g.nx * (g.ny - 1) * (g.nz - 1) * p * p), xyz(alloc, rule.size());
    contract_faces<2, false>(exec, rule, input, z, true);
    contract_faces<1, false>(exec, rule, z, yz, true);
    contract_faces<0, false>(exec, rule, yz, xyz, true);
    return xyz;
}

template <class Point, class Samples>
KOKKOS_FUNCTION MapSample3D::Field face_value(Point const& point, Samples const& samples, int n)
{
    MapSample3D::Field b {};
    if (point.grid.cylindrical() && point.i == 0) {
        basis_function::for_each_face_trace(
                point.line[0]->nodal[1],
                [&](int component, int channel, double factor) {
                    b[component] += factor * samples(n, channel);
                });
    } else {
        for (int a = 0; a < 3; ++a)
            b[a] = samples(n, a);
    }
    return point.map ? point.map->template pushforward<2>(b) : b;
}
} // namespace detail

template <class Exec, class Rule, class Input, class Law>
Kokkos::View<double**, typename Input::memory_space> factored_face_hodge(
        Exec const& exec,
        Rule const& rule,
        Input const& input,
        Input const& base,
        Law const& law,
        bool galerkin)
{
    auto const g = rule.grid();
    int const p = rule.points_per_axis();
    auto const samples = detail::expand_faces(exec, rule, input);
    using Buffer = Kokkos::View<double* [4], typename Input::memory_space>;
    Buffer const state = base.extent(0) ? detail::expand_faces(exec, rule, base) : Buffer();
    Kokkos::parallel_for(
            "face material response",
            Kokkos::RangePolicy<Exec>(exec, 0, rule.size()),
            KOKKOS_LAMBDA(int q) {
                auto const point = rule.point(q);
                int const x = p * point.i + q % p, y = p * point.j + q / p % p,
                          z = p * point.k + q / (p * p) % p;
                int const n = x + p * (g.nx - 1) * (y + p * (g.ny - 1) * z);
                auto const b0 = state.extent(0) ? detail::face_value(point, state, n)
                                                : MapSample3D::Field {};
                auto const h = law(q, b0, detail::face_value(point, samples, n));
                auto const logical = point.map ? point.map->template pullback<1>(h) : h;
                double const scale
                        = galerkin ? point.weight() / (point.map ? point.map->determinant : 1.)
                                   : point.reference_weight;
                if (galerkin && g.cylindrical() && point.i == 0) {
                    basis_function::for_each_face_trace(
                            point.line[0]->nodal[1],
                            [&](int component, int channel, double factor) {
                                samples(n, channel) = factor * scale * logical[component];
                            });
                } else {
                    for (int a = 0; a < 3; ++a)
                        samples(n, a) = scale * logical[a];
                    samples(n, 3) = 0.;
                }
            });
    auto const alloc = Kokkos::view_alloc(exec, "dual face samples");
    Buffer z(alloc, g.nx * g.ny * (g.nz - 1) * p),
            yz(alloc, g.nx * (g.ny - 1) * (g.nz - 1) * p * p);
    Kokkos::View<double**, typename Input::memory_space> dual(alloc, input.extent(0), 1);
    detail::contract_faces<0, true>(exec, rule, yz, samples, galerkin);
    detail::contract_faces<1, true>(exec, rule, z, yz, galerkin);
    detail::contract_faces<2, true>(exec, rule, dual, z, galerkin);
    return dual;
}
} // namespace sil::exterior
