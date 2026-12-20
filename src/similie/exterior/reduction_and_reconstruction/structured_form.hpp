// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/concepts.hpp>
#include <similie/exterior/quadrature/form_quadrature.hpp>

namespace sil::exterior {

/** Logical reconstruction on control cochains. Every component uses edge
 * functions along its oriented axes and nodal functions transversely.
 * The unweighted transpose scatters through the very same coefficients.
 * \important This operator and documentation is fully AI-generated.
 */
template <DiscreteFormSpaceConcept Space>
class TensorProductReconstruction
{
    static constexpr int Dimension = Space::dimension;
    Space m_space;
    template <class Point, class Action>
    KOKKOS_FUNCTION void weights(Point const& point, Action const& visit) const
    {
        for (int c = 0; c < Space::components; ++c) {
            basis_function::for_each_form_weight<Dimension>(
                    point.line,
                    Space::mask(c),
                    [&](auto const& index, auto const&, double weight) {
                        visit(m_space.row(c, index), c, weight);
                    });
        }
    }

    using Value = Form<std::array<double, Space::components>>;

public:
    static constexpr int dimension = Dimension;
    KOKKOS_FUNCTION explicit TensorProductReconstruction(Space const& space) : m_space(space) {}
    template <class Point, class View>
    KOKKOS_FUNCTION Value operator()(Point const& point, View const& input) const
    {
        Value result {};
        weights(point, [&](int row, int component, double weight) {
            result[component] += weight * input(row);
        });
        return result;
    }
    template <class View, class Point>
    KOKKOS_FUNCTION void adjoint(View const& output, Point const& point, Value const& value) const
    {
        weights(point, [&](int row, int component, double weight) {
            Kokkos::atomic_add(&output(row), weight * value[component]);
        });
    }
};

template <int Degree>
struct StructuredFormWeights
{
    using Field = MapSample3D::Field;
    static constexpr int dimension = 3;

    // Index the edges in the boundary of the supported faces. A global
    // line uses the canonical periodic index, including collapsed edges.
    template <class Point>
    KOKKOS_FUNCTION static int column_slot(Point const& point, int col)
    {
        int const node = col / 3;
        int const coords[]
                = {node % point.grid.nx,
                   node / point.grid.nx % point.grid.ny,
                   node / (point.grid.nx * point.grid.ny)};
        int slot = 0;
        for (int d = 2; d >= 0; --d) {
            auto const& line = *point.line[d];
            int offset = coords[d] - (line.period ? 0 : line.first);
            if (!line.period && point.grid.periodic(d)) {
                int const period = (d == 0   ? point.grid.nx
                                    : d == 1 ? point.grid.ny
                                             : point.grid.nz)
                                   - 1;
                offset = (offset + period) % period;
            }
            slot = slot * line.count(false) + offset;
        }
        return 3 * slot + col % 3;
    }
    template <class Point, class Action>
    KOKKOS_FUNCTION static void for_each_weight(Point const& point, Action const& action)
    {
        for (int axis = 0; axis < 3; ++axis) {
            int const mask = Degree == 1 ? 1 << axis : 7 ^ (1 << axis);
            basis_function::for_each_form_weight<
                    3>(point.line, mask, [&](auto const& index, auto const& local, double weight) {
                int const row = point.grid.template row<Degree>(axis, index[0], index[1], index[2]);
                if (row < 0)
                    return;
                Field const logical(
                        basis_function::form_weight<Degree>(
                                axis,
                                point.line,
                                local,
                                weight,
                                point.i == 0 && point.grid.cylindrical()));
                action(row, point.map ? point.map->template pushforward<Degree>(logical) : logical);
            });
        }
    }
};

// The input is a cochain in the control basis. The Euclidean adjoint
// accumulates into its dual. Quadrature weights belong to the caller.
template <int Degree>
class StructuredFormReconstruction
{
    using Field = MapSample3D::Field;

public:
    static constexpr int dimension = StructuredFormWeights<Degree>::dimension;

    template <class Point, class View>
    KOKKOS_FUNCTION Field operator()(Point const& point, View const& input) const
    {
        Field result {};
        StructuredFormWeights<Degree>::for_each_weight(point, [&](int row, Field const& weight) {
            for (int d = 0; d < 3; ++d)
                result[d] += weight[d] * input(row, 0);
        });
        return result;
    }

    template <class View, class Point>
    KOKKOS_FUNCTION void adjoint(View const& output, Point const& point, Field const& value) const
    {
        StructuredFormWeights<Degree>::for_each_weight(point, [&](int row, Field const& weight) {
            double work = 0.;
            for (int d = 0; d < 3; ++d)
                work += weight[d] * value[d];
            Kokkos::atomic_add(&output(row, 0), work);
        });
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
