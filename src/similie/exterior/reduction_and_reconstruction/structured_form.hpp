// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/concepts.hpp>
#include <similie/exterior/quadrature/form_quadrature.hpp>

namespace sil::exterior {

namespace detail {
// A tensor product contributes to one logical component. The collapsed
// radial cell also couples angular and radial components through its traces.
template <class Space, class Point, class Local, class Action>
KOKKOS_FUNCTION void visit_logical_weight(
        Space const&,
        Point const&,
        int row,
        int component,
        Local const&,
        double weight,
        Action const& visit)
{
    visit(row, component, std::array<double, 1> {weight});
}

template <int Degree, class Point, class Action>
KOKKOS_FUNCTION void visit_logical_weight(
        StructuredComplex3D::Space<Degree> const& space,
        Point const& point,
        int row,
        int axis,
        std::array<int, 3> const& local,
        double weight,
        Action const& visit)
{
    int radial_cell;
    if constexpr (requires { point.cell; })
        radial_cell = point.cell[0];
    else
        radial_cell = point.i;
    bool const prism = radial_cell == 0 && space.grid.cylindrical();
    Form<std::array<double, StructuredComplex3D::Space<Degree>::components>> const logical(
            basis_function::form_weight<Degree>(axis, point.line, local, weight, prism));
    visit(row, 0, logical);
}

// The space determines both the oriented axes of each component and the
// canonical row, including seam identifications and collapsed cells.
template <DiscreteFormSpaceConcept Space, class Point, class Action>
KOKKOS_FUNCTION void for_each_form_row(Space const& space, Point const& point, Action const& visit)
{
    for (int c = 0; c < Space::components; ++c)
        basis_function::for_each_form_weight<Space::dimension>(
                point.line,
                Space::mask(c),
                [&](auto const& index, auto const& local, double weight) {
                    int const row = space.row(c, index);
                    if (row >= 0)
                        visit_logical_weight(space, point, row, c, local, weight, visit);
                });
}
} // namespace detail

/** Logical reconstruction on control cochains. Every component uses edge
 * functions along its oriented axes and nodal functions transversely.
 * The unweighted transpose scatters through the very same coefficients.
 * \important This operator and documentation is fully AI-generated.
 */
template <DiscreteFormSpaceConcept Space>
class TensorProductReconstruction
{
    Space m_space;
    using Value = Form<std::array<double, Space::components>>;

public:
    static constexpr int dimension = Space::dimension;
    KOKKOS_FUNCTION explicit TensorProductReconstruction(Space const& space) : m_space(space) {}
    template <class Point, class View>
    KOKKOS_FUNCTION Value operator()(Point const& point, View const& input) const
    {
        Value result {};
        detail::for_each_form_row(m_space, point, [&](int row, int first, auto const& weights) {
            double const coefficient = input(row);
            for (std::size_t d = 0; d < weights.size(); ++d)
                result[first + d] += weights[d] * coefficient;
        });
        return result;
    }
    template <class View, class Point>
    KOKKOS_FUNCTION void adjoint(View const& output, Point const& point, Value const& value) const
    {
        detail::for_each_form_row(m_space, point, [&](int row, int first, auto const& weights) {
            double work = 0.;
            for (std::size_t d = 0; d < weights.size(); ++d)
                work += weights[d] * value[first + d];
            Kokkos::atomic_add(&output(row), work);
        });
    }
};

template <int Degree>
struct StructuredFormWeights
{
    using Field = Form<std::array<double, StructuredComplex3D::Space<Degree>::components>>;
    static constexpr int dimension = 3;
    static constexpr int source_degree = Degree - 1;
    // A polynomial patch needs at most one entry per boundary-space cell.
    static constexpr int max_columns = [] {
        constexpr int p = basis_function::FormBasisLine {}.nodal.size() - 1;
        if constexpr (Degree == 0)
            return 0;
        else
            return TensorProductComplex<3> {{p, p, p}, {}}.space<source_degree>().size();
    }();

    // Columns belong to the boundary space of the reconstructed form.
    // Global lines use the canonical periodic index.
    template <class Point>
    KOKKOS_FUNCTION static int column_slot(Point const& point, int col)
    {
        using Lower = StructuredComplex3D::Space<Degree - 1>;
        int const node = col / Lower::components;
        int const component = col % Lower::components;
        int const coords[]
                = {node % point.grid.nx,
                   node / point.grid.nx % point.grid.ny,
                   node / (point.grid.nx * point.grid.ny)};
        TensorProductComplex<3> support {};
        std::array<int, 3> index {};
        int const mask = Lower::mask(component);
        for (int d = 0; d < 3; ++d) {
            auto const& line = *point.line[d];
            support.cells[d] = line.count(true);
            support.periodic[d] = line.period != 0;
            // All angular copies on the axis share one local slot.
            if (d == 2 && point.grid.on_axis(coords[0], mask))
                continue;
            index[d] = line.period ? coords[d]
                                   : point.grid.canonical_index(d, coords[d] - line.first);
        }
        auto const space = support.space<Degree - 1>();
        return space.row(detail::component_for_mask<decltype(space)>(mask), index);
    }
    template <class Point, class Action>
    KOKKOS_FUNCTION static void for_each_weight(Point const& point, Action const& action)
    {
        detail::for_each_form_row(
                point.grid.template space<Degree>(),
                point,
                [&](int row, int, Field const& logical) {
                    action(row,
                           point.map ? point.map->template pushforward<Degree>(logical) : logical);
                });
    }
};

// The input is a cochain in the control basis. The Euclidean adjoint
// accumulates into its dual. Quadrature weights belong to the caller.
template <int Degree>
class StructuredFormReconstruction
{
    using Field = typename StructuredFormWeights<Degree>::Field;

    // Incidence uses flat cochains. Block solvers pass a single column.
    template <class View>
    KOKKOS_FUNCTION static decltype(auto) coefficient(View const& view, int row)
    {
        if constexpr (requires { view(row); })
            return view(row);
        else
            return view(row, 0);
    }

public:
    static constexpr int dimension = StructuredFormWeights<Degree>::dimension;

    template <class Point, class View>
    KOKKOS_FUNCTION Field operator()(Point const& point, View const& input) const
    {
        TensorProductReconstruction const evaluator(point.grid.template space<Degree>());
        Field const logical = evaluator(point, [&](int row) { return coefficient(input, row); });
        return point.map ? point.map->template pushforward<Degree>(logical) : logical;
    }

    template <class View, class Point>
    KOKKOS_FUNCTION void adjoint(View const& output, Point const& point, Field const& value) const
    {
        // In cyclic coordinates the transpose of the pushforward is
        // the complementary pullback divided by the signed determinant.
        Field logical = value;
        if (point.map) {
            logical = point.map->template pullback<3 - Degree>(value);
            for (double& component : logical)
                component /= point.map->determinant;
        }
        TensorProductReconstruction const evaluator(point.grid.template space<Degree>());
        evaluator.adjoint(
                [&](int row) -> decltype(auto) { return coefficient(output, row); },
                point,
                logical);
    }
};
static_assert(basis_function::BasisFunctionEvaluatorNDConcept<
              StructuredFormReconstruction<1>,
              FormQuadrature3D<Kokkos::HostSpace>::Point,
              Kokkos::View<double**, Kokkos::HostSpace>,
              MapSample3D::Field>);
static_assert(basis_function::BasisFunctionEvaluatorNDConcept<
              StructuredFormReconstruction<2>,
              FormQuadrature3D<Kokkos::HostSpace>::Point,
              Kokkos::View<double**, Kokkos::HostSpace>,
              MapSample3D::Field>);
} // namespace sil::exterior
