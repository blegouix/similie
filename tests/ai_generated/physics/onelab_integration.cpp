// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <algorithm>
#include <array>

#include <gtest/gtest.h>

#include "magnetostatics_onelab.hpp"
#include "minimize_strong_formulation_residual_onelab.hpp"

namespace magnetostatics = similie::onelab_interface::magnetostatics_onelab;

namespace {

template <class Grid>
void check_diagnostics(Grid const& grid, double depth, std::size_t face_count)
{
    magnetostatics::Inputs inputs;
    inputs.length_z = depth;
    inputs.positive_electrical_conductor_tags = {1};
    inputs.diagnostic_region_tags = {1};
    std::vector<magnetostatics::detail::CellInputFields> cell_inputs(grid.ordered_cells.size());
    std::vector<magnetostatics::detail::CellPostProcessFields> cell_outputs(
            grid.ordered_cells.size());
    for (magnetostatics::detail::CellInputFields& input : cell_inputs)
        input.current_density = {0.0, 0.0, 9.0};
    for (magnetostatics::detail::CellPostProcessFields& output : cell_outputs) {
        output.magnetic_induction = {2.0, 3.0, 4.0};
        output.magnetic_field = {5.0, 7.0, 11.0};
    }
    magnetostatics::Result result;
    magnetostatics::detail::integrate_diagnostics(grid, inputs, cell_inputs, cell_outputs, result);
    EXPECT_EQ(result.num_current_cells, 4);
    EXPECT_EQ(result.num_diagnostic_faces, face_count);
    EXPECT_DOUBLE_EQ(result.diagnostic_current_integral, 270.0);
    EXPECT_DOUBLE_EQ(result.diagnostic_surface_measure, 6.0 * depth);
    EXPECT_DOUBLE_EQ(result.diagnostic_flux_integral, 18.0 * depth);
    EXPECT_DOUBLE_EQ(result.diagnostic_traction_integral[0], 84.0 * depth);
    EXPECT_DOUBLE_EQ(result.diagnostic_traction_integral[1], -99.0 * depth);
    EXPECT_DOUBLE_EQ(result.diagnostic_traction_integral[2], 168.0 * depth);
    EXPECT_NEAR(
            result.diagnostic_traction_magnitude_integral,
            6.0 * depth * std::sqrt(14.0 * 14.0 + 16.5 * 16.5 + 28.0 * 28.0),
            1e-11);

    inputs.positive_electrical_conductor_tags.clear();
    inputs.diagnostic_region_tags.clear();
    magnetostatics::detail::integrate_diagnostics(grid, inputs, cell_inputs, cell_outputs, result);
    EXPECT_EQ(result.num_current_cells, 0);
    EXPECT_EQ(result.num_diagnostic_faces, 0);
    EXPECT_DOUBLE_EQ(result.diagnostic_current_integral, 0.0);
    EXPECT_DOUBLE_EQ(result.diagnostic_surface_measure, 0.0);
    EXPECT_DOUBLE_EQ(result.diagnostic_flux_integral, 0.0);
    EXPECT_DOUBLE_EQ(result.diagnostic_traction_integral[0], 0.0);
    EXPECT_DOUBLE_EQ(result.diagnostic_traction_integral[1], 0.0);
    EXPECT_DOUBLE_EQ(result.diagnostic_traction_integral[2], 0.0);
}

TEST(OnelabIntegration, PlanarExtrusionAndCurrentSection)
{
    sil::onelab_interface::gmsh::StructuredGrid2D grid;
    grid.x_coords = {-2.0, 1.0, 4.0};
    grid.y_coords = {0.0, 2.0, 5.0};
    grid.z_value = 7.0;
    grid.ordered_cells.resize(4);
    for (sil::onelab_interface::gmsh::QuadrilateralCell& cell : grid.ordered_cells)
        cell.physical_tag = 1;
    check_diagnostics(grid, 2.0, 2);
}

TEST(OnelabIntegration, SignedWindingInductance)
{
    sil::onelab_interface::gmsh::StructuredGrid2D grid;
    grid.x_coords = {0., 1., 3., 4.};
    grid.y_coords = {0., 2., 5.};
    std::vector<magnetostatics::detail::CellInputFields> cells(6);
    for (int j = 0; j < 2; ++j) {
        cells[grid.cell_index(0, j)].current_density[2] = 4.;
        cells[grid.cell_index(2, j)].current_density[2] = -4.;
    }
    auto const load = magnetostatics::detail::winding_load(
            grid,
            cells,
            sil::basis_function::uniform_spans(3, 1, [&](int i) { return grid.x_coords[i]; }),
            sil::basis_function::uniform_spans(2, 1, [&](int j) { return grid.y_coords[j]; }));
    // Each side carries 20 ampere-turns. Mean A_z differs by 3 regardless of gauge.
    for (double offset : {0., 17.}) {
        magnetostatics::Result result;
        result.mesh_dimensions = {4, 3, 1};
        result.diagnostic_current_integral = 20.;
        result.diagnostic_flux_integral = 99.;
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 4; ++i)
                result.potential_current_integral
                        += 2. * load[grid.node_index(i, j)] * (offset - grid.x_coords[i]);
        EXPECT_DOUBLE_EQ(result.inductance(10.), 30.);
        result.diagnostic_current_integral = 0.;
        EXPECT_DOUBLE_EQ(result.inductance(10.), 0.);
    }
}

TEST(OnelabIntegration, SpatialSurfaceAndMiddleCurrentSection)
{
    sil::onelab_interface::gmsh::StructuredGrid3D grid;
    grid.x_coords = {-2.0, 1.0, 4.0};
    grid.y_coords = {0.0, 2.0, 5.0};
    grid.z_coords = {1.0, 2.0, 5.0};
    grid.ordered_cells.resize(8);
    for (sil::onelab_interface::gmsh::HexahedralCell& cell : grid.ordered_cells)
        cell.physical_tag = 1;
    check_diagnostics(grid, 4.0, 4);
}

TEST(OnelabIntegration, CubicMagneticStiffnessIntegratesTransverseDegreeSix)
{
    using namespace magnetostatics::detail::magnetostatics_local;
    using Curve = similie::physics::magnetostatics::InterpolatedNonlinearBHCurve<4>;
    using Equations = similie::physics::HamiltonEquations<
            similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>>;
    std::array<double, 4> const samples {0., 1., 2., 3.};
    Equations const equations {
            similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>(
                    Curve(samples, samples))};
    Kokkos::View<double*, Kokkos::HostSpace> x("knots", 4);
    for (int i = 0; i < 4; ++i)
        x(i) = i / 3.;
    MagnetostaticsOperator2D<Kokkos::HostSpace, Equations, PotentialCoboundary2D> const
            op(equations,
               x,
               x,
               similie::solvers::Criterion::MomentsTemporalDerivative,
               3,
               sil::exterior::Formulation::FEEC);
    Kokkos::View<double**, Kokkos::HostSpace> a("controls", 16, 1), result("residual", 16, 1);
    // One clamped cubic span. The (1,1) control gives f(x) f(y),
    // f(t)=3t(1-t)^2. For H=B its energy pairing is 2 int f² int (f')².
    a(5, 0) = 1.;
    op.apply(Kokkos::DefaultHostExecutionSpace(), a, result);
    Kokkos::fence();
    EXPECT_NEAR(result(5, 0), 2. * (3. / 35.) * (6. / 5.), 1.e-12);
}

TEST(OnelabIntegration, NonlinearMagneticJacobianOnNonuniformGrid)
{
    using namespace magnetostatics::detail::magnetostatics_local;
    using Curve = similie::physics::magnetostatics::InterpolatedNonlinearBHCurve<4>;
    using Equations = similie::physics::HamiltonEquations<
            similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>>;
    Curve const
            curve(std::array<double, 4> {0.0, 0.4, 1.3, 3.0},
                  std::array<double, 4> {0.0, 0.5, 3.0, 10.0});
    Equations const equations {
            similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>(curve)};
    Kokkos::View<double*, Kokkos::HostSpace> x("x", 5), y("y", 5);
    for (int i = 0; i < 5; ++i) {
        x(i) = 0.15 * i + (i == 4 ? .1 : 0.);
        y(i) = 0.25 * i + (i == 4 ? .05 : 0.);
    }
    for (auto formulation :
         {sil::exterior::Formulation::StrongFormulation, sil::exterior::Formulation::FEEC})
        for (int degree : {1, 2, 3}) {
            SCOPED_TRACE(degree);
            MagnetostaticsOperator2D<Kokkos::HostSpace, Equations, PotentialCoboundary2D> const
                    op(equations,
                       x,
                       y,
                       similie::solvers::Criterion::PotentialTemporalDerivative,
                       degree,
                       formulation);
            Kokkos::View<double**, Kokkos::HostSpace> state("state", 25, 1),
                    direction("direction", 25, 1), upper("upper", 25, 1), lower("lower", 25, 1),
                    upper_response("upper_response", 25, 1),
                    lower_response("lower_response", 25, 1), tangent("tangent", 25, 1);
            double const step = 1e-6;
            for (int row = 0; row < 25; ++row) {
                state(row, 0) = 0.35 * std::sin(0.4 * row) + 0.02 * row;
                direction(row, 0) = 0.1 * std::cos(0.7 * row);
                upper(row, 0) = state(row, 0) + step * direction(row, 0);
                lower(row, 0) = state(row, 0) - step * direction(row, 0);
            }
            op.apply(Kokkos::DefaultHostExecutionSpace(), upper, upper_response);
            op.apply(Kokkos::DefaultHostExecutionSpace(), lower, lower_response);
            apply_jacobian(Kokkos::DefaultHostExecutionSpace(), op, state, direction, tangent);
            Kokkos::fence();
            for (int row = 0; row < 25; ++row)
                EXPECT_NEAR(
                        tangent(row, 0),
                        (upper_response(row, 0) - lower_response(row, 0)) / (2 * step),
                        2e-7);
        }
}

TEST(OnelabIntegration, MaxwellStressDivergenceUsesPhysicalUnits)
{
    using namespace magnetostatics::detail::magnetostatics_local;
    ddc::DiscreteDomain<DDimX, DDimY> const
            domain(ddc::DiscreteElement<DDimX, DDimY>(0, 0),
                   ddc::DiscreteVector<DDimX, DDimY>(5, 5));
    // A linear stress has the same physical divergence at every mesh scale.
    for (std::array<double, 2> const spacing :
         {std::array<double, 2> {2.0, 3.0}, std::array<double, 2> {0.2, 0.7}}) {
        auto position = [&](ddc::DiscreteElement<DDimX, DDimY> const& elem) {
            return std::array<double, 2> {
                    spacing[0] * ddc::DiscreteElement<DDimX>(elem).uid(),
                    spacing[1] * ddc::DiscreteElement<DDimY>(elem).uid()};
        };
        magnetostatics::detail::fill_force_density_on_cell_domain(
                domain,
                [&](ddc::DiscreteElement<DDimX, DDimY> const& elem) {
                    std::array<double, 2> const point = position(elem);
                    return std::array<double, 6> {
                            2.0 * point[0],
                            3.0 * point[1],
                            0.0,
                            5.0 * point[0] + 7.0 * point[1],
                            11.0 * point[0],
                            13.0 * point[1]};
                },
                position,
                [&](ddc::DiscreteElement<DDimX, DDimY> const& elem,
                    std::array<double, 3> const& force) {
                    std::size_t const i = ddc::DiscreteElement<DDimX>(elem).uid();
                    std::size_t const j = ddc::DiscreteElement<DDimY>(elem).uid();
                    if (i > 0 && i < 4 && j > 0 && j < 4) {
                        EXPECT_NEAR(force[0], 9.0, 1e-11);
                        EXPECT_NEAR(force[1], 8.0, 1e-11);
                        EXPECT_NEAR(force[2], 24.0, 1e-11);
                    }
                });
    }
}

TEST(OnelabIntegration, HexahedralMaxwellStressUsesAllSpatialDerivatives)
{
    for (std::array<double, 3> const spacing :
         {std::array<double, 3> {2.0, 3.0, 0.4}, std::array<double, 3> {0.2, 0.7, 1.3}}) {
        sil::onelab_interface::gmsh::StructuredGrid3D grid;
        for (int i = 0; i < 6; ++i) {
            grid.x_coords.push_back(spacing[0] * i);
            grid.y_coords.push_back(spacing[1] * i);
            grid.z_coords.push_back(spacing[2] * i);
        }
        std::vector<magnetostatics::detail::CellPostProcessFields> output(125);
        // Exercise each axis independently, then their sum and a constant stress.
        // Packed stress order is xx, yy, zz, xy, xz, yz.
        for (int axis = 0; axis < 5; ++axis) {
            SCOPED_TRACE(
                    ::testing::Message() << "axis=" << axis << ", spacing=" << spacing[0] << ","
                                         << spacing[1] << "," << spacing[2]);
            double const dx = axis == 0 || axis == 3 ? 1.0 : 0.0;
            double const dy = axis == 1 || axis == 3 ? 1.0 : 0.0;
            double const dz = axis == 2 || axis == 3 ? 1.0 : 0.0;
            for (std::size_t k = 0; k < 5; ++k)
                for (std::size_t j = 0; j < 5; ++j)
                    for (std::size_t i = 0; i < 5; ++i) {
                        double const x = grid.cell_center_x(i);
                        double const y = grid.cell_center_y(j);
                        double const z = grid.cell_center_z(k);
                        output[grid.cell_index(i, j, k)].maxwell_stress
                                = {31.0 + dx * 2.0 * x,
                                   37.0 + dy * 3.0 * y,
                                   41.0 + dz * 5.0 * z,
                                   43.0 + dx * 7.0 * x + dy * 11.0 * y,
                                   47.0 + dx * 13.0 * x + dz * 17.0 * z,
                                   53.0 + dy * 19.0 * y + dz * 23.0 * z};
                    }
            magnetostatics::detail::fill_force_density_on_hexahedral_grid(grid, output);
            for (std::size_t k = 1; k < 4; ++k)
                for (std::size_t j = 1; j < 4; ++j)
                    for (std::size_t i = 1; i < 4; ++i) {
                        std::array<double, 3> const& force
                                = output[grid.cell_index(i, j, k)].force_density;
                        EXPECT_NEAR(force[0], 2.0 * dx + 11.0 * dy + 17.0 * dz, 1e-10);
                        EXPECT_NEAR(force[1], 7.0 * dx + 3.0 * dy + 23.0 * dz, 1e-10);
                        EXPECT_NEAR(force[2], 13.0 * dx + 19.0 * dy + 5.0 * dz, 1e-10);
                    }
        }
    }
}

} // namespace

TEST(OnelabIntegration, NonlinearMagneticSolveOnNonuniformGrid)
{
    using namespace magnetostatics::detail::magnetostatics_local;
    using Curve = similie::physics::magnetostatics::InterpolatedNonlinearBHCurve<4>;
    using Equations = similie::physics::HamiltonEquations<
            similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>>;
    Curve const
            curve(std::array<double, 4> {0.0, 0.4, 1.3, 3.0},
                  std::array<double, 4> {0.0, 0.5, 3.0, 10.0});
    Equations const equations {
            similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>(curve)};
    Kokkos::View<double*> x("x", 5), y("y", 5);
    auto host_x = Kokkos::create_mirror_view(x);
    auto host_y = Kokkos::create_mirror_view(y);
    for (int i = 0; i < 5; ++i) {
        host_x(i) = 0.15 * i + (i == 4 ? .1 : 0.);
        host_y(i) = 0.25 * i + (i == 4 ? .05 : 0.);
    }
    Kokkos::deep_copy(x, host_x);
    Kokkos::deep_copy(y, host_y);
    for (auto formulation :
         {sil::exterior::Formulation::StrongFormulation, sil::exterior::Formulation::FEEC})
        for (int degree : {1, 2, 3}) {
            SCOPED_TRACE(degree);
            MagnetostaticsOperator2D<
                    Kokkos::DefaultExecutionSpace::memory_space,
                    Equations,
                    PotentialCoboundary2D> const
                    op(equations,
                       x,
                       y,
                       similie::solvers::Criterion::MomentsTemporalDerivative,
                       degree,
                       formulation);
            Kokkos::View<double**> exact("exact", 25, 1), rhs("rhs", 25, 1),
                    solution("solution", 25, 1), response("response", 25, 1);
            auto host_exact = Kokkos::create_mirror_view(exact);
            for (int j = 0; j < 5; ++j)
                for (int i = 0; i < 5; ++i)
                    host_exact(i + 5 * j, 0)
                            = i == 0 || j == 0 || i == 4 || j == 4
                                      ? 0.0
                                      : 0.1 * std::sin(0.7 * i) * std::sin(0.6 * j);
            Kokkos::deep_copy(exact, host_exact);
            op.apply(Kokkos::DefaultExecutionSpace(), exact, rhs);
            auto const matrix = assemble_matrix_data(op, exact);
            std::array<double, 625> entries {};
            for (auto const& entry : matrix.nonzeros)
                entries[25 * entry.row + entry.column] += entry.value;
            double asymmetry = 0.0;
            for (int i = 0; i < 25; ++i)
                for (int j = 0; j < 25; ++j)
                    asymmetry = std::
                            max(asymmetry, std::abs(entries[25 * i + j] - entries[25 * j + i]));
            if (formulation == sil::exterior::Formulation::FEEC)
                EXPECT_LT(asymmetry, 1e-10);
            Kokkos::View<double**> direction("direction", 25, 1), tangent("tangent", 25, 1);
            auto host_direction = Kokkos::create_mirror_view(direction);
            for (int row = 0; row < 25; ++row)
                host_direction(row, 0) = std::cos(0.37 * row);
            Kokkos::deep_copy(direction, host_direction);
            apply_jacobian(Kokkos::DefaultExecutionSpace(), op, exact, direction, tangent);
            auto const host_tangent
                    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tangent);
            double quadratic_form = 0.0;
            for (int row = 0; row < 25; ++row) {
                double assembled_action = 0.0;
                for (int column = 0; column < 25; ++column)
                    assembled_action += entries[25 * row + column] * host_direction(column, 0);
                EXPECT_NEAR(host_tangent(row, 0), assembled_action, 1e-10);
                quadratic_form += host_direction(row, 0) * assembled_action;
            }
            EXPECT_GT(quadratic_form, 0.0);
            for (double forcing : {0., 0.1})
                for (bool matrix_free : {false, true}) {
                    SCOPED_TRACE(forcing);
                    similie::solvers::StrongFormulationSolverSettings settings;
                    settings.max_newton_forcing = forcing;
                    settings.preconditioner = similie::solvers::PreconditionerType::Identity;
                    settings.use_matrix_free = matrix_free;
                    settings.max_iterations = 200;
                    settings.relative_tolerance = 1e-9;
                    auto const diagnostics = similie::solvers::minimize_strong_formulation_residual(
                            Kokkos::DefaultExecutionSpace(),
                            op,
                            rhs,
                            solution,
                            settings);
                    EXPECT_TRUE(diagnostics.converged);
                    EXPECT_LE(diagnostics.final_relative_residual, settings.relative_tolerance);
                    op.apply(Kokkos::DefaultExecutionSpace(), solution, response);
                    auto const host_rhs
                            = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs);
                    auto const host_response
                            = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), response);
                    for (int i = 0; i < 25; ++i)
                        EXPECT_NEAR(host_response(i, 0), host_rhs(i, 0), 1e-8);
                }
        }
}

TEST(OnelabIntegration, MultigridPreconditionerControlRoundTrip)
{
    using namespace similie::onelab_interface::minimize_strong_formulation_residual_onelab;
    EXPECT_DOUBLE_EQ(
            preconditioner_to_control_value(similie::solvers::PreconditionerType::Multigrid),
            8.0);
    EXPECT_EQ(
            preconditioner_from_control_value(8.0),
            similie::solvers::PreconditionerType::Multigrid);
}

TEST(OnelabIntegration, LumpedGradientTranspose)
{
    using namespace sil::exterior;
    using Host = Kokkos::HostSpace;
    using Line = Kokkos::View<double*, Host>;
    StructuredComplex3D const grid {5, 4, 6, GridTopology3D::Open};
    std::array<Line, 3> const coords {Line("x", grid.nx), Line("y", grid.ny), Line("z", grid.nz)};
    for (int d = 0; d < 3; ++d)
        for (int i = 0; i < coords[d].extent_int(0); ++i)
            coords[d](i) = (d + 1.) * i + (i == 0 ? -.25 : 0.);
    for (int degree : {1, 2, 3}) {
        LumpedHodge3D const mass(degree, coords[0], coords[1], coords[2]);
        LumpedGradientTranspose<Host> rows;
        rows.build(grid, mass, coords);
        Line weighted("weighted edges", grid.size()), expected("load", grid.space<0>().size());
        for (int edge = 0; edge < grid.size(); ++edge) {
            if (!grid.active<1>(edge))
                continue;
            int const n = edge / 3;
            weighted(edge) = std::sin(.23 * edge)
                             * mass.mass<1>(
                                     edge % 3,
                                     {n % grid.nx, n / grid.nx % grid.ny, n / (grid.nx * grid.ny)},
                                     coords);
        }
        Kokkos::DefaultHostExecutionSpace const exec;
        Incidence<0, StructuredComplex3D> {grid}.adjoint(exec, expected, weighted);
        exec.fence();
        for (int n = 0; n < rows.size(); ++n) {
            double result = 0.;
            rows.for_each(n, [&](int edge, double weight) {
                result += weight * std::sin(.23 * edge);
            });
            EXPECT_NEAR(result, expected(n), 1.e-12);
        }
    }
}

TEST(OnelabIntegration, LumpedHodgePreservesIntegratedConstants)
{
    for (int degree : {1, 2, 3}) {
        auto line = [](int n) {
            Kokkos::View<double*, Kokkos::HostSpace> x("x", n);
            for (int i = 0; i < n; ++i)
                x(i) = i;
            return x;
        };
        std::array const coordinates {line(9), line(8), line(7)};
        sil::exterior::LumpedHodge3D const
                hodge(degree, coordinates[0], coordinates[1], coordinates[2]);
        double volume = 0.;
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 8; ++j)
                for (int k = 0; k < 7; ++k) {
                    double const weight = hodge.volume(i, j, k);
                    EXPECT_GT(weight, 0.);
                    EXPECT_NEAR(weight, hodge.face(1, i, j, k) * hodge.edge(1, i, j, k), 1.e-14);
                    double const vx = i == 0 || i == 8 ? .5 : 1.;
                    double const vy = j == 0 || j == 7 ? .5 : 1.;
                    double const vz = k == 0 || k == 6 ? .5 : 1.;
                    double const mass = hodge.mass<0>(0, {i, j, k}, coordinates);
                    EXPECT_NEAR(mass, weight * vx * vy * vz, 1.e-14);
                    if (i < 8)
                        EXPECT_NEAR(
                                hodge.mass<1>(0, {i, j, k}, coordinates),
                                hodge.edge(0, i, j, k) * vy * vz,
                                1.e-14);
                    volume += mass;
                }
        EXPECT_NEAR(volume, 8. * 7. * 6., 1.e-10);
    }
}

TEST(OnelabIntegration, GrevilleSpansRespectSpacingChanges)
{
    std::array<double, 6> const y {0., 1., 2., 2.2, 2.4, 2.6};
    auto const spans = sil::basis_function::uniform_spans(5, 3, [&](int i) { return y[i]; });
    double length = 0.;
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(spans[i].first, i < 2 ? 0 : 2);
        EXPECT_EQ(spans[i].degree, i < 2 ? 2 : 3);
        for (double mean : spans[i].mean(i))
            length += (y[i + 1] - y[i]) * mean;
    }
    EXPECT_NEAR(length, y.back(), 1.e-14);
}

TEST(OnelabIntegration, SplineEdgeMapCommutesWithCoboundary)
{
    constexpr int n = 8;
    Kokkos::View<double*, Kokkos::HostSpace> x("x", n);
    std::vector<double> samples(n);
    for (int i = 0; i < n; ++i) {
        x(i) = i;
        samples[i] = std::sin(.6 * i);
    }
    auto c = samples;
    sil::basis_function::greville_line_builder(n - 1)(c);
    Kokkos::View<double**, Kokkos::HostSpace> edges("edges", 3 * n * n * n, 1),
            loads("loads", 3 * n * n * n, 1);
    auto difference = [](std::vector<double> const& f, int i, int j, int k) {
        return i == n - 1 ? 0. : (f[i + 1] - f[i]) * f[j] * f[k];
    };
    for (int row = 0; row < 3 * n * n * n; ++row) {
        int const node = row / 3;
        int const ijk[] = {node % n, node / n % n, node / n / n};
        edges(row, 0) = difference(c, ijk[row % 3], ijk[(row + 1) % 3], ijk[(row + 2) % 3]);
        loads(row, 0) = std::cos(.1 * row);
    }
    auto const original = Kokkos::create_mirror(edges);
    Kokkos::deep_copy(original, edges);
    sil::exterior::transform_edges(edges, x, x, x, false);
    double work = 0.;
    for (int row = 0; row < 3 * n * n * n; ++row) {
        int const node = row / 3;
        int const ijk[] = {node % n, node / n % n, node / n / n};
        EXPECT_NEAR(
                edges(row, 0),
                difference(samples, ijk[row % 3], ijk[(row + 1) % 3], ijk[(row + 2) % 3]),
                1.e-12);
        work += edges(row, 0) * loads(row, 0);
    }
    sil::exterior::transform_edges(loads, x, x, x, true);
    double dual_work = 0.;
    for (int row = 0; row < 3 * n * n * n; ++row)
        dual_work += original(row, 0) * loads(row, 0);
    EXPECT_NEAR(dual_work, work, 1.e-12);
}

TEST(OnelabIntegration, NonlinearMagneticEnergyHessian3D)
{
    using namespace magnetostatics::detail::magnetostatics_local;
    using Curve = similie::physics::magnetostatics::InterpolatedNonlinearBHCurve<4>;
    using Equations = similie::physics::HamiltonEquations<
            similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>>;
    Curve const
            curve(std::array<double, 4> {0., .4, 1.3, 3.}, std::array<double, 4> {0., .5, 3., 10.});
    Equations const equations {
            similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>(curve)};
    using Exec = Kokkos::DefaultExecutionSpace;
    using Operator = MagnetostaticsOperator3D<Exec::memory_space, Equations, PotentialCoboundary3D>;
    constexpr int n = 6, size = 3 * n * n * n;
    Kokkos::View<double*> x("x", n), y("y", n), z("z", n);
    auto hx = Kokkos::create_mirror_view(x), hy = Kokkos::create_mirror_view(y),
         hz = Kokkos::create_mirror_view(z);
    for (int i = 0; i < n; ++i) {
        hx(i) = .13 * i;
        hy(i) = .21 * i + (i == n - 1 ? .04 : 0.);
        hz(i) = .32 * i;
    }
    Kokkos::deep_copy(x, hx);
    Kokkos::deep_copy(y, hy);
    Kokkos::deep_copy(z, hz);
    Kokkos::View<double**> state("state", size, 1), direction("direction", size, 1),
            residual("residual", size, 1), tangent("tangent", size, 1), trial("trial", size, 1),
            response("response", size, 1);
    auto a = Kokkos::create_mirror(state), v = Kokkos::create_mirror(direction);
    for (int row = 0; row < size; ++row) {
        if (free_potential({n, n, n, sil::exterior::GridTopology3D::Open}, row)) {
            a(row, 0) = .018 * std::sin(.37 * row);
            v(row, 0) = .023 * std::cos(.21 * row);
        }
    }
    Kokkos::deep_copy(state, a);
    Kokkos::deep_copy(direction, v);
    using Method = sil::basis_function::Reconstruction;
    using Basis = sil::basis_function::TensorProductBasis<3>;
    for (auto formulation :
         {sil::exterior::Formulation::StrongFormulation, sil::exterior::Formulation::FEEC})
        for (Basis const& order :
             {Basis(1),
              Basis(2),
              Basis(3),
              Basis({Method::Spline3, Method::Lagrange2, Method::Constant})}) {
            SCOPED_TRACE(int(order.axes[0]));
            SCOPED_TRACE(int(order.axes[1]));
            bool const galerkin = formulation == sil::exterior::Formulation::FEEC;
            SCOPED_TRACE(galerkin);
            Operator const
                    op(equations,
                       x,
                       y,
                       z,
                       0.,
                       false,
                       order,
                       {},
                       {},
                       sil::exterior::GridTopology3D::Open,
                       0,
                       formulation);
            Operator const
                    cached(equations,
                           x,
                           y,
                           z,
                           0.,
                           true,
                           order,
                           {},
                           {},
                           sil::exterior::GridTopology3D::Open,
                           0,
                           formulation);
            op.apply(Exec(), state, residual);
            cached.apply(Exec(), state, response);
            apply_jacobian(Exec(), op, state, direction, tangent);
            auto const r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), residual);
            auto const staged = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), response);
            auto const jv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tangent);
            auto const matrix = assemble_matrix_data(cached, state);
            std::vector<double> entries(size * size), product(size);
            for (auto const& e : matrix.nonzeros) {
                entries[e.row * size + e.column] += e.value;
                product[e.row] += e.value * v(e.column, 0);
            }
            auto const jacobi = op.assemble_diagonal(state);
            ASSERT_EQ(jacobi.nonzeros.size(), size);
            for (auto const& e : jacobi.nonzeros) {
                EXPECT_EQ(e.row, e.column);
                EXPECT_NEAR(e.value, entries[e.row * size + e.column], 1.e-10);
            }
            double bh = 0.;
            double work = 0., curvature = 0., asymmetry = 0.;
            for (int i = 0; i < size; ++i) {
                for (int j = 0; j < size; ++j)
                    asymmetry = std::
                            max(asymmetry, std::abs(entries[i * size + j] - entries[j * size + i]));
                EXPECT_NEAR(staged(i, 0), r(i, 0), 1e-10);
                EXPECT_NEAR(product[i], jv(i, 0), 1e-10);
                bh += r(i, 0) * a(i, 0);
                work += r(i, 0) * v(i, 0);
                curvature += jv(i, 0) * v(i, 0);
            }
            EXPECT_EQ(op.is_symmetric(), galerkin);
            if (galerkin) {
                EXPECT_NEAR(bh, op.induction_field_integral(state), 1.e-10);
                EXPECT_LT(asymmetry, 1.e-11);
            } else
                EXPECT_GT(asymmetry, 1.e-8);
            EXPECT_GT(curvature, 0.);
            sil::exterior::FormQuadrature3D<Kokkos::HostSpace> const quadrature(order, hx, hy, hz);
            auto const d = potential_coboundary<Kokkos::HostSpace>(quadrature.grid());
            double energy_difference = 0.;
            constexpr double eps = 1.e-6;
            std::vector<double> difference(size);
            for (double sign : {-1., 1.}) {
                auto u = Kokkos::create_mirror(trial);
                for (int i = 0; i < size; ++i)
                    u(i, 0) = a(i, 0) + sign * eps * v(i, 0);
                double energy = 0.;
                auto const faces = d(Kokkos::DefaultHostExecutionSpace(), u);
                for (int q = 0; q < quadrature.size(); ++q) {
                    auto const b = sil::exterior::StructuredFormReconstruction<
                            2> {}(quadrature.point(q), faces);
                    energy += quadrature.point(q).weight()
                              * curve.magnetic_energy_from_q(
                                      b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
                }
                energy_difference += sign * energy;
                Kokkos::deep_copy(trial, u);
                op.apply(Exec(), trial, response);
                auto const f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), response);
                for (int i = 0; i < size; ++i)
                    difference[i] += sign * f(i, 0);
            }
            if (galerkin)
                EXPECT_NEAR(work, energy_difference / (2 * eps), 1.e-7);
            for (int i = 0; i < size; ++i)
                EXPECT_NEAR(jv(i, 0), difference[i] / (2 * eps), 1.e-7);

            // The gradient of an interior vertex touches three boundary-normal
            // edges. Its curl vanishes, and the Coulomb term lifts this null mode.
            auto gradient = Kokkos::create_mirror(trial);
            Kokkos::deep_copy(gradient, 0.);
            int const vertex = 1 + n + n * n;
            for (int d = 0; d < 3; ++d) {
                int const stride = d == 0 ? 1 : d == 1 ? n : n * n;
                gradient(3 * (vertex - stride) + d, 0) = 1.;
                gradient(3 * vertex + d, 0) = -1.;
            }
            Kokkos::deep_copy(trial, gradient);
            EXPECT_NEAR(op.induction_field_integral(trial), 0., 1.e-20);
            Operator const
                    gauged(equations,
                           x,
                           y,
                           z,
                           1.,
                           false,
                           order,
                           {},
                           {},
                           sil::exterior::GridTopology3D::Open,
                           0,
                           formulation);
            gauged.apply(Exec(), trial, response);
            auto const g = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), response);
            double penalty = 0.;
            for (int i = 0; i < size; ++i)
                penalty += g(i, 0) * gradient(i, 0);
            EXPECT_GT(penalty, 0.);
            // A pure gradient isolates the gauge action in the tangent.
            auto const gauged_matrix = gauged.assemble(state);
            auto const gauged_diagonal = gauged.assemble_diagonal(state);
            std::vector<double> gauge_product(size), diagonal(size);
            for (auto const& e : gauged_matrix.nonzeros) {
                gauge_product[e.row] += e.value * gradient(e.column, 0);
                if (e.column == e.row)
                    diagonal[e.row] += e.value;
            }
            for (int i = 0; i < size; ++i)
                EXPECT_NEAR(gauge_product[i], g(i, 0), 1.e-10);
            for (auto const& e : gauged_diagonal.nonzeros)
                EXPECT_NEAR(diagonal[e.row], e.value, 1.e-10);
        }
}

TEST(OnelabIntegration, GeometricDualEdgeIntegrals)
{
    using namespace sil::exterior;
    Kokkos::View<double*, Kokkos::HostSpace> x("x", 4);
    for (int i = 0; i < 4; ++i)
        x(i) = i * i;
    FormQuadrature3D<Kokkos::HostSpace> const edges(3, x, x, x);
    Kokkos::View<double**, Kokkos::HostSpace> h("dual", edges.grid().size(), 1);
    for (int q = 0; q < edges.size(); ++q)
        reduce_dual_edges(h, edges.point(q), MapSample3D::Field {1., 2., 3.});
    for (int axis = 0; axis < 3; ++axis) {
        EXPECT_NEAR(h(edges.grid().row<2>(axis, 1, 1, 1), 0), 2. * (axis + 1), 1.e-13);
        EXPECT_NEAR(h(edges.grid().row<2>(axis, 0, 0, 0), 0), .5 * (axis + 1), 1.e-13);
    }
}

TEST(OnelabIntegration, DualFluxAndVolumeIntegrals)
{
    using namespace sil::exterior;
    using Host = Kokkos::HostSpace;
    Kokkos::View<double*, Host> x("x", 2);
    x(1) = 1.;
    MappedCell3D cell {};
    for (int n = 0; n < 8; ++n) {
        double const u = n & 1, v = (n >> 1) & 1, w = n >> 2;
        cell.vertices[n] = {2. * u, u + 3. * v, 4. * w};
    }
    for (bool mapped : {false, true}) {
        std::vector<MappedCell3D> geometry;
        if (mapped)
            geometry.push_back(cell);
        FormQuadrature3D<Host> const rule(2, x, x, x, {}, geometry);
        auto const grid = rule.grid();
        Kokkos::View<double**, Host> flux("flux", grid.size(), 1),
                sampled("sampled", grid.size(), 1), density("density", grid.space<0>().size(), 1),
                scalar("scalar", grid.space<3>().size(), 1);
        MapSample3D::Field const current {1., 2., 3.};
        reduce_cell_flux(flux, rule, 0, current);
        for (int q = 0; q < rule.size(); ++q) {
            auto const point = rule.point(q);
            reduce_dual_form<1>(sampled, point, current);
            reduce_dual_form<0>(density, point, MapSample3D::Scalar {1.});
            reduce_dual_form<3>(scalar, point, MapSample3D::Scalar {1.});
        }
        // The cofactor columns are (12,0,0), (-4,8,0), (0,0,6).
        MapSample3D::Field const expected = mapped ? MapSample3D::Field {12., 12., 18.} : current;
        for (int row = 0; row < grid.size(); ++row) {
            EXPECT_NEAR(flux(row, 0), grid.active<1>(row) ? expected[row % 3] / 4. : 0., 1.e-12);
            EXPECT_NEAR(sampled(row, 0), flux(row, 0), 1.e-12);
        }
        for (int row = 0; row < grid.space<0>().size(); ++row) {
            EXPECT_NEAR(density(row, 0), (mapped ? 24. : 1.) / 8., 1.e-12);
            EXPECT_NEAR(scalar(row, 0), row == 0 ? 1. : 0., 1.e-12);
        }
    }
}

TEST(OnelabIntegration, MappedDualEdgesIncludeTransverseVariation)
{
    using namespace sil::exterior;
    Kokkos::View<double*, Kokkos::HostSpace> x("x", 2);
    x(1) = 1.;
    MappedCell3D cell {};
    for (int n = 0; n < 8; ++n) {
        double const u = n & 1, v = (n >> 1) & 1, w = n >> 2;
        cell.vertices[n] = {2. * u, u + 3. * v, 4. * w};
    }
    FormQuadrature3D<Kokkos::HostSpace> const rule(3, x, x, x, {}, {cell});
    Kokkos::View<double**, Kokkos::HostSpace> h("dual", rule.grid().size(), 1);
    // H = v² dx + 2 dy. An x-directed logical segment has tangent
    // (2,1,0). The average over transverse offsets of v² equals 1/3.
    for (int q = 0; q < rule.size(); ++q) {
        double const v = rule.reference_point(q)[1];
        reduce_dual_edges(h, rule.point(q), MapSample3D::Field {v * v, 2., 0.});
    }
    for (int side = 0; side < 2; ++side) {
        EXPECT_NEAR(h(rule.grid().row<2>(0, side, 0, 0), 0), 4. / 3., 1.e-13);
        EXPECT_NEAR(h(rule.grid().row<2>(1, 0, side, 0), 0), 3., 1.e-13);
        EXPECT_NEAR(h(rule.grid().row<2>(2, 0, 0, side), 0), 0., 1.e-13);
    }
}

TEST(OnelabIntegration, FormQuadratureUsesDegreeOrExplicitPointCount)
{
    using namespace sil::exterior;
    using Quadrature = FormQuadrature3D<Kokkos::HostSpace>;
    Kokkos::View<double*, Kokkos::HostSpace> x("coordinates", 4);
    for (int i = 0; i < 4; ++i)
        x(i) = i;
    for (int degree : {1, 2, 3}) {
        for (int requested : {0, 2, 3, 4}) {
            SCOPED_TRACE(degree);
            SCOPED_TRACE(requested);
            Quadrature const rule(degree, x, x, x, {}, {}, GridTopology3D::Open, requested);
            int const n = requested ? requested : degree + 1;
            ASSERT_EQ(rule.points_per_cell(), n * n * n);
            ASSERT_EQ(rule.size(), 27 * n * n * n);
            double integral = 0.;
            for (int q = 0; q < rule.size(); ++q) {
                auto const u = rule.reference_point(q);
                integral += rule.point(q).weight() * std::pow(u[0] * u[1] * u[2], 2 * n - 1);
            }
            EXPECT_NEAR(integral, 27. / std::pow(2 * n, 3), 1.e-13);
        }
    }
    for (int invalid : {-1, 1, 5})
        EXPECT_THROW(
                Quadrature(3, x, x, x, {}, {}, GridTopology3D::Open, invalid),
                std::invalid_argument);
}

void check_staged_curl(sil::exterior::FormQuadrature3D<Kokkos::HostSpace> const& rule)
{
    using namespace sil::exterior;
    using Stencil = QuadratureStencil<Kokkos::HostSpace, StructuredFormWeights<2>>;
    auto const incidence = magnetostatics::detail::magnetostatics_local::potential_coboundary<
            Kokkos::HostSpace>(rule.grid(), false);
    Kokkos::DefaultHostExecutionSpace const exec;
    Kokkos::View<double**, Kokkos::HostSpace> edges("edges", rule.grid().size(), 1);
    for (int i = 0; i < rule.grid().size(); ++i)
        edges(i, 0) = std::sin(.23 * i);
    auto const faces = incidence(exec, edges);
    Stencil stencil;
    stencil.build(rule, incidence);
    int visited = 0;
    stencil.for_each_batch(rule, incidence, [&](Stencil const& batch, int begin, int length) {
        exec.fence();
        ASSERT_EQ(batch.capacity(), rule.column_capacity());
        for (int q = begin; q < begin + length; ++q) {
            auto const expected = StructuredFormReconstruction<2> {}(rule.point(q), faces);
            MapSample3D::Field actual {};
            batch.for_each(q, rule, incidence, [&](Stencil::Entry const& entry) {
                for (int d = 0; d < 3; ++d)
                    actual[d] += entry.weight[d] * edges(entry.row, 0);
            });
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(actual[d], expected[d], 1.e-11) << q;
            ++visited;
        }
    });
    EXPECT_EQ(visited, rule.size());
}

TEST(OnelabIntegration, FormQuadratureLayoutsAgree)
{
    using namespace sil::exterior;
    using Coordinates = Kokkos::View<double*, Kokkos::HostSpace>;
    using Method = sil::basis_function::Reconstruction;
    std::array<Coordinates, 3> axes;
    for (int d = 0; d < 3; ++d) {
        axes[d] = Coordinates("coordinates", d + 3);
        for (int i = 0; i < d + 3; ++i)
            axes[d](i) = d == 1 ? i * (1. + .1 * i) : i;
    }
    sil::basis_function::TensorProductBasis<3> const basis(
            {Method::Lagrange2, Method::Lagrange1, Method::Spline3});
    GaussLegendreQuadrature<1, 2> const rule;
    FormQuadrature<3, Kokkos::HostSpace> const general(basis, axes, {}, rule, rule, rule);
    FormQuadrature3D<Kokkos::HostSpace> const
            structured(basis, axes[0], axes[1], axes[2], {}, {}, GridTopology3D::Open, 2);
    ASSERT_EQ(general.size(), 2 * 3 * 4 * 8);
    ASSERT_EQ(structured.size(), general.size());
    EXPECT_EQ(EdgeStencilLayout(structured).size(), 3 * 5 * 3 * 7);
    EXPECT_EQ(structured.column_capacity(), 2 * 2 * 4 + 3 * 1 * 4 + 3 * 2 * 3);
    check_staged_curl(structured);
    for (int q = 0; q < general.size(); ++q) {
        auto const point = general.point(q);
        auto const& [i, j, k] = point.cell;
        // Generic order is (a,i,b,j,c,k), fastest first. The mapped
        // material arrays use (a,b,c,i,j,k).
        int const sample = q % 2 + 2 * ((q / 4) % 2 + 2 * ((q / 24) % 2));
        int const row = sample + 8 * (i + 2 * (j + 3 * k));
        auto const mapped = structured.point(row);
        EXPECT_EQ(point.line[0]->degree, 2);
        EXPECT_EQ(point.line[1]->degree, 1);
        EXPECT_EQ(point.line[2]->degree, 3);
        EXPECT_EQ(mapped.i, i);
        EXPECT_EQ(mapped.j, j);
        EXPECT_EQ(mapped.k, k);
        EXPECT_EQ(structured.reference_point(row), point.coordinates);
        EXPECT_NEAR(mapped.weight(), point.weight(), 1.e-14);
        for (int d = 0; d < 3; ++d) {
            EXPECT_EQ(mapped.line[d]->first, point.line[d]->first);
            EXPECT_EQ(mapped.line[d]->nodal, point.line[d]->nodal);
            EXPECT_EQ(mapped.line[d]->edge, point.line[d]->edge);
        }
    }
}

TEST(OnelabIntegration, RejectsOverflowingFormQuadrature)
{
    Kokkos::View<double*, Kokkos::HostSpace> x("coordinates", 326);
    for (int i = 0; i < x.extent_int(0); ++i)
        x(i) = i;
    // 325^3 cells times 4^3 points cannot be indexed by a signed int.
    EXPECT_THROW(
            sil::exterior::FormQuadrature3D<Kokkos::HostSpace>(3, x, x, x),
            std::invalid_argument);
}

struct PrescribedFlux
{
    using Field = sil::exterior::MapSample3D::Field;
    Kokkos::View<double*, Kokkos::HostSpace> values;

    KOKKOS_FUNCTION Field operator()(int q, Field const&, Field const&) const
    {
        return {values(q), values(q), values(q)};
    }
};

TEST(OnelabIntegration, TensorProductDualFourierProjection)
{
    using namespace sil::exterior;
    using Method = sil::basis_function::Reconstruction;
    constexpr int n = 5;
    constexpr double h = .3, omega = 2. * std::numbers::pi / n;
    Kokkos::View<double*, Kokkos::HostSpace> x("line", n + 1);
    for (int i = 0; i <= n; ++i)
        x(i) = h * i;
    sil::basis_function::TensorProductBasis<3> const mixed(
            {Method::Fourier, Method::Fourier, Method::Lagrange2});
    FormQuadrature3D<Kokkos::HostSpace> const
            rule(mixed, x, x, x, {}, {}, GridTopology3D::Open, 0, {true, true, false});
    Kokkos::View<double**, Kokkos::HostSpace> dual("dual", rule.grid().size(), 1);
    EdgeStencilLayout const layout(rule);
    EXPECT_EQ(layout.size(), 3 * n * n * 5);
    for (int row = 0; row < rule.grid().size(); ++row) {
        EXPECT_EQ(layout.column(row, layout.slot(row, row)), row);
        if (!rule.grid().active<1>(row))
            continue;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                int const col = rule.grid().row<1>(row % 3, i, j, row / (3 * (n + 1) * (n + 1)));
                EXPECT_EQ(layout.column(row, layout.slot(row, col)), col);
            }
    }
    PrescribedFlux const flux {Kokkos::View<double*, Kokkos::HostSpace>("flux", rule.size())};
    for (int q = 0; q < rule.size(); ++q) {
        auto const point = rule.point(q);
        auto const xi = rule.reference_point(q);
        double const value
                = std::cos(omega * (point.i + xi[0])) * std::cos(omega * (point.j + xi[1]));
        flux.values(q) = value;
        reduce_dual_edges(dual, point, MapSample3D::Field {value, value, value});
    }
    Kokkos::DefaultHostExecutionSpace const exec;
    Kokkos::View<double**, Kokkos::HostSpace> const zero("zero", rule.grid().size(), 1);
    auto const factored = factored_face_hodge(exec, rule, zero, {}, flux, false);
    exec.fence();
    for (int row = 0; row < rule.grid().size(); ++row)
        EXPECT_NEAR(factored(row, 0), dual(row, 0), 1.e-12) << row;
    auto const incidence = magnetostatics::detail::magnetostatics_local::potential_coboundary<
            Kokkos::HostSpace>(rule.grid(), false);
    auto const load = Kokkos::create_mirror(dual);
    incidence.adjoint(exec, load, dual);
    exec.fence();
    std::vector<double> composed(rule.grid().size());
    for (int q = 0; q < rule.size(); ++q)
        for_each_dual_boundary(rule.point(q), incidence, [&](int row, auto const& weight) {
            for (double coefficient : weight)
                composed[row] += coefficient * flux.values(q);
        });
    for (int row = 0; row < rule.grid().size(); ++row)
        EXPECT_NEAR(composed[row], load(row, 0), 1.e-12);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            double const average = 2. * std::sin(.5 * omega) / omega;
            double const u = std::cos(omega * (i + .5)), v = std::cos(omega * (j + .5));
            EXPECT_NEAR(
                    dual(rule.grid().row<2>(0, i, j, 1), 0),
                    h * average * std::cos(omega * i) * v,
                    1.e-12);
            EXPECT_NEAR(
                    dual(rule.grid().row<2>(1, i, j, 1), 0),
                    h * average * std::cos(omega * j) * u,
                    1.e-12);
            EXPECT_NEAR(dual(rule.grid().row<2>(2, i, j, 1), 0), h * u * v, 1.e-12);
        }
}

struct FaceResponse
{
    bool identity = false;
    using Field = sil::exterior::MapSample3D::Field;

    KOKKOS_FUNCTION Field operator()(int q, Field const& b0, Field b) const
    {
        if (identity)
            return b;
        for (int a = 0; a < 3; ++a)
            b[a] *= 1. + b0[(a + 1) % 3] * b0[(a + 1) % 3] + .1 * Kokkos::cos(double(q));
        return b;
    }
};

struct ReversedCoboundary : magnetostatics::detail::magnetostatics_local::PotentialCoboundary3D
{
    template <class... Args>
    KOKKOS_FUNCTION static auto value(Args const&... args)
    {
        auto stencil = magnetostatics::detail::magnetostatics_local::PotentialCoboundary3D::value(
                args...);
        stencil *= -1.;
        return stencil;
    }
};

TEST(OnelabIntegration, ImplicitAndStagedFaceIncidence)
{
    using namespace sil::exterior;
    using Exec = Kokkos::DefaultExecutionSpace;
    using Block = Kokkos::View<double**, Exec::memory_space>;
    Exec const exec;
    for (StructuredComplex3D const grid :
         {StructuredComplex3D {4, 3, 6, GridTopology3D::Open},
          StructuredComplex3D {4, 3, 6, GridTopology3D::Open, {true, false, true}},
          StructuredComplex3D {4, 3, 6, GridTopology3D::Cylindrical}}) {
        using magnetostatics::detail::magnetostatics_local::potential_coboundary;
        for (bool gauge : {false, true}) {
            auto const standard = potential_coboundary<Kokkos::HostSpace>(grid, gauge);
            auto const reversed
                    = potential_coboundary<Kokkos::HostSpace, ReversedCoboundary>(grid, gauge);
            for (int face = 0; face < grid.size(); ++face) {
                auto const columns = [face](auto const& rows, int orientation) {
                    std::array<int, 4> entries {};
                    int i = 0;
                    rows.for_each(face, [&](int edge, double sign) {
                        entries[i++] = orientation * int(sign) * (edge + 1);
                    });
                    std::sort(entries.begin(), entries.end());
                    return entries;
                };
                EXPECT_EQ(columns(standard, 1), columns(reversed, -1)) << face;
            }
        }
        Incidence<1, StructuredComplex3D> const incidence {grid};
        auto const cached = potential_coboundary<Exec::memory_space>(grid, false);
        Block input("edges", grid.size(), 1), load("face load", grid.size(), 1),
                faces("faces", grid.size(), 1), dual("dual", grid.size(), 1),
                accumulated("accumulated", grid.size(), 1);
        auto u = Kokkos::create_mirror_view(input), v = Kokkos::create_mirror_view(load);
        for (int i = 0; i < grid.size(); ++i) {
            u(i, 0) = std::sin(.37 * i);
            v(i, 0) = std::cos(.17 * i);
        }
        Kokkos::deep_copy(exec, input, u);
        Kokkos::deep_copy(exec, load, v);
        Kokkos::deep_copy(exec, dual, 2.);
        Kokkos::deep_copy(exec, accumulated, 2.);
        auto const column = [](Block const& data) { return Kokkos::subview(data, Kokkos::ALL, 0); };
        incidence(exec, column(faces), column(input));
        incidence.adjoint(exec, column(dual), column(load));
        auto const staged = cached(exec, input);
        cached.adjoint(exec, accumulated, load);
        auto const host = [](Block const& data) {
            return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), data);
        };
        auto const a = host(faces), b = host(staged), c = host(dual), d = host(accumulated);
        double pairing = 0.;
        for (int i = 0; i < grid.size(); ++i) {
            EXPECT_NEAR(a(i, 0), b(i, 0), 1.e-13);
            EXPECT_NEAR(c(i, 0) + 2., d(i, 0), 1.e-13);
            pairing += a(i, 0) * v(i, 0) - u(i, 0) * c(i, 0);
        }
        EXPECT_NEAR(pairing, 0., 1.e-12);
    }
}

TEST(OnelabIntegration, MappedFormsAndCylindricalCurl)
{
    using namespace sil::exterior;
    using Quadrature = FormQuadrature3D<Kokkos::HostSpace>;
    using Faces = StructuredFormReconstruction<2>;
    using Edges = StructuredFormReconstruction<1>;
    constexpr int nr = 4, ny = 3, nt = 8;
    Kokkos::View<double*, Kokkos::HostSpace> r("r", nr), y("y", ny), theta("theta", nt + 1);
    for (int i = 0; i < nr; ++i)
        r(i) = i;
    for (int i = 0; i < ny; ++i)
        y(i) = i;
    for (int i = 0; i <= nt; ++i)
        theta(i) = i;
    std::vector<MappedCell3D> geometry;
    for (int k = 0; k < nt; ++k)
        for (int j = 0; j < ny - 1; ++j)
            for (int i = 0; i < nr - 1; ++i) {
                MappedCell3D cell {};
                for (int n = 0; n < 8; ++n) {
                    double const a = 2 * std::numbers::pi * (k + (n >> 2)) / nt;
                    double const radius = i + (n & 1);
                    cell.vertices[n]
                            = {radius * std::cos(a),
                               double(j + ((n >> 1) & 1)),
                               radius * std::sin(a)};
                }
                geometry.push_back(cell);
            }
    Kokkos::View<double**, Kokkos::HostSpace> gradient("gradient", 3 * nr * ny * (nt + 1), 1);
    // A = (z,0,-x)/2 has curl (0,1,0). Its only nonzero edge
    // integrals lie on chords of the angular rings.
    Kokkos::View<double**, Kokkos::HostSpace> azimuth("azimuth", gradient.extent(0), 1);
    for (int k = 0; k < nt; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nr; ++i)
                azimuth(3 * (i + nr * (j + ny * k)) + 2, 0)
                        = -.5 * i * i * std::sin(2 * std::numbers::pi / nt);
    auto potential = [](int i, int j, int k) { return std::sin(i + j + .3 * i * (k % nt)); };
    for (int k = 0; k < nt; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nr; ++i)
                for (int d = 0; d < 3; ++d)
                    gradient(3 * (i + nr * (j + ny * k)) + d, 0)
                            = potential(i + (d == 0), j + (d == 1), k + (d == 2))
                              - potential(i, j, k);
    using Method = sil::basis_function::Reconstruction;
    using Basis = sil::basis_function::TensorProductBasis<3>;
    // A global axial factor selects batched assembly. Local angular
    // supports far from the seam still meet the same edge on the axis.
    for (Method angular : {Method::Lagrange1, Method::Spline3}) {
        Quadrature const
                rule(Basis({Method::Lagrange1, Method::Fourier, angular}),
                     r,
                     y,
                     theta,
                     {},
                     geometry,
                     GridTopology3D::Cylindrical,
                     2,
                     {false, true, false});
        auto const incidence = magnetostatics::detail::magnetostatics_local::potential_coboundary<
                Kokkos::HostSpace>(rule.grid(), false);
        using Weights = StructuredFormWeights<2>;
        ASSERT_GT(rule.global_capacity(), 0);
        check_staged_curl(rule);
        std::vector<int> columns(rule.global_capacity());
        for (int q = 0; q < rule.size(); q += rule.points_per_cell()) {
            auto const point = rule.point(q);
            std::fill(columns.begin(), columns.end(), -1);
            Weights::for_each_weight(point, [&](int face, auto const&) {
                incidence.for_each(face, [&](int col, double) {
                    int const slot = Weights::column_slot(point, col);
                    ASSERT_GE(slot, 0);
                    ASSERT_LT(slot, rule.global_capacity());
                    if (columns[slot] < 0)
                        columns[slot] = col;
                    EXPECT_EQ(columns[slot], col);
                });
            });
        }
    }
    Basis const mixed({Method::Lagrange2, Method::Spline3, Method::Fourier});
    EXPECT_THROW(Quadrature(mixed, r, y, theta), std::invalid_argument);
    theta(2) += .1;
    EXPECT_THROW(
            Quadrature(mixed, r, y, theta, {}, geometry, GridTopology3D::Cylindrical),
            std::invalid_argument);
    theta(2) = 2;
    for (Basis const& methods :
         {Basis(1),
          Basis(2),
          Basis(3),
          mixed,
          Basis({Method::Spline3, Method::Spline3, Method::Fourier})}) {
        SCOPED_TRACE(int(methods.axes[2]));
        Quadrature const basis(methods, r, y, theta, {}, geometry, GridTopology3D::Cylindrical);
        auto const d = magnetostatics::detail::magnetostatics_local::potential_coboundary<
                Kokkos::HostSpace>(basis.grid(), false);
        Kokkos::DefaultHostExecutionSpace const exec;
        auto const exact = d(exec, gradient), axial = d(exec, azimuth);
        // F = (0,y,0) has unit divergence. Its axial flux through a
        // triangular sector on the first ring is y times the sector area.
        auto const grid = basis.grid();
        Kokkos::View<double**, Kokkos::HostSpace> scalar("constant", grid.space<0>().size(), 1),
                density("divergence", grid.space<3>().size(), 1);
        Kokkos::View<double*, Kokkos::HostSpace> field("axial flux", grid.space<2>().size());
        Kokkos::deep_copy(scalar, 1.);
        for (int k = 0; k < nt; ++k)
            for (int j = 0; j < ny; ++j)
                field(grid.row<2>(1, 0, j, k)) = j * .5 * std::sin(2 * std::numbers::pi / nt);
        Incidence<2, StructuredComplex3D> {
                grid}(exec, Kokkos::subview(density, Kokkos::ALL, 0), field);
        exec.fence();
        // Compare both reductions with direct pointwise integration, including
        // angular variation on the collapsed axis and a nonzero tangent state.
        Kokkos::View<double**, Kokkos::HostSpace> const trial("trial", basis.grid().size(), 1);
        for (int row = 0; row < basis.grid().size(); ++row)
            trial(row, 0) = std::sin(.37 * row);
        // The factorized inductor kernel must give the same Gram load as
        // physical reconstruction followed by the weighted adjoint.
        sil::feec::GalerkinComplex const complex(exec, basis);
        Kokkos::View<double*, Kokkos::HostSpace> coefficients("faces", grid.size()),
                gram("face Gram", grid.size());
        Kokkos::deep_copy(coefficients, Kokkos::subview(trial, Kokkos::ALL, 0));
        complex.mass<2>(coefficients, gram);
        auto const factored = factored_face_hodge(
                exec,
                basis,
                trial,
                {},
                FaceResponse {.identity = true},
                true);
        exec.fence();
        for (int row = 0; row < grid.size(); ++row)
            EXPECT_NEAR(gram(row), factored(row, 0), 1.e-11) << row;
        for (bool galerkin : {false, true}) {
            FaceResponse const response {};
            auto const actual = factored_face_hodge(exec, basis, trial, axial, response, galerkin);
            auto const expected = Kokkos::create_mirror(trial);
            for (int q = 0; q < basis.size(); ++q) {
                auto const point = basis.point(q);
                auto const h = response(q, Faces {}(point, axial), Faces {}(point, trial));
                if (galerkin)
                    sil::feec::integrate_test_form(Faces {}, expected, point, h);
                else
                    reduce_dual_edges(expected, point, h);
            }
            for (int row = 0; row < basis.grid().size(); ++row)
                EXPECT_NEAR(actual(row, 0), expected(row, 0), 1.e-11) << row;
        }
        auto dual_faces = Kokkos::create_mirror(exact),
             dual_edges = Kokkos::create_mirror(gradient), load = Kokkos::create_mirror(gradient);
        double pairing = 0.;
        double volume = 0., flux = 0., cell_volume = 0.;
        for (int q = 0; q < basis.size(); ++q) {
            auto const point = basis.point(q);
            auto const& map = *point.map;
            volume += point.weight();
            MapSample3D::Field const f {.1, -.2, 1.3};
            auto const a = map.pushforward<1>(map.pullback<1>(f));
            auto const b = map.pushforward<2>(map.pullback<2>(f));
            sil::feec::integrate_test_form(Faces {}, dual_faces, point, f);
            sil::feec::integrate_test_form(Edges {}, dual_edges, point, f);
            auto const reconstructed = Edges {}(point, gradient);
            for (int a = 0; a < 3; ++a)
                pairing += point.weight() * f[a] * reconstructed[a];
            // The fan has a constant physical curl. On non-affine
            // hexahedra the lowest-order flux is exact in integral form.
            EXPECT_NEAR(StructuredFormReconstruction<0> {}(point, scalar)[0], 1., 1.e-12);
            if (point.i == 0) {
                EXPECT_NEAR(Faces {}(point, axial)[1], 1., 1.e-12);
                EXPECT_NEAR(StructuredFormReconstruction<3> {}(point, density)[0], 1., 1.e-12);
            }
            if (basis.global(2)) {
                auto const& line = *point.line[2];
                double value = 0., gradient_value = 0., edge_value = 0.;
                double const omega = 4. * std::numbers::pi / nt;
                for (int l = 0; l < nt; ++l) {
                    double const phase = omega * (point.k + l);
                    value += line.value(l, false) * std::cos(phase);
                    gradient_value += line.gradient(l) * std::cos(phase);
                    edge_value += line.value(l, true) * (std::cos(phase + omega) - std::cos(phase));
                }
                double const phase = omega * (point.k + basis.reference_point(q)[2]);
                EXPECT_NEAR(value, std::cos(phase), 1.e-12);
                EXPECT_NEAR(gradient_value, -omega * std::sin(phase), 1.e-12);
                EXPECT_NEAR(edge_value, gradient_value, 1.e-12);
            }
            if (methods.radius() == 1) {
                flux += point.weight() * Faces {}(point, axial)[1];
                cell_volume += point.weight();
                if ((q + 1) % basis.points_per_cell() == 0) {
                    EXPECT_NEAR(flux, cell_volume, 1.e-12);
                    flux = 0.;
                    cell_volume = 0.;
                }
            }
            EXPECT_NEAR(map.metric(1, 1), 1., 1.e-12);
            auto const curl = Faces {}(point, exact);
            for (int d = 0; d < 3; ++d) {
                EXPECT_NEAR(a[d], f[d], 1.e-12);
                EXPECT_NEAR(b[d], f[d], 1.e-12);
                EXPECT_NEAR(curl[d], 0., 1.e-11);
            }
            EXPECT_NEAR(map.pushforward<3>(map.pullback<3>(1.)), 1., 1.e-12);
        }
        d.adjoint(exec, load, dual_faces);
        double weak = 0., direct = 0., edge_work = 0., face_work = 0.;
        for (int e = 0; e < basis.grid().size(); ++e) {
            weak += load(e, 0) * gradient(e, 0);
            edge_work += load(e, 0) * azimuth(e, 0);
            face_work += dual_faces(e, 0) * axial(e, 0);
            direct += dual_edges(e, 0) * gradient(e, 0);
        }
        EXPECT_GT(std::abs(face_work), 1.e-6);
        EXPECT_NEAR(edge_work, face_work, 1.e-11);
        EXPECT_NEAR(weak, 0., 1.e-11);
        EXPECT_NEAR(direct, pairing, 1.e-11);
        EXPECT_NEAR(volume, nt * 9. * std::sin(2 * std::numbers::pi / nt), 1.e-11);
    }
    // Compare both reductions with their assembled tangents, including
    // contributions across the seam and the diagonal used by Jacobi.
    using namespace magnetostatics::detail::magnetostatics_local;
    using Curve = similie::physics::magnetostatics::InterpolatedNonlinearBHCurve<4>;
    using Hamiltonian = similie::physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>;
    using Equations = similie::physics::HamiltonEquations<Hamiltonian>;
    Curve const
            curve(std::array<double, 4> {0., .4, 1.3, 3.}, std::array<double, 4> {0., .5, 3., 10.});
    Equations const equations {Hamiltonian(curve)};
    using Exec = Kokkos::DefaultExecutionSpace;
    using Operator = MagnetostaticsOperator3D<Exec::memory_space, Equations, PotentialCoboundary3D>;
    auto const device = [](auto const& h) {
        return Kokkos::create_mirror_view_and_copy(Exec::memory_space(), h);
    };
    auto const state = device(azimuth), direction = device(gradient);
    for (auto formulation : {Formulation::StrongFormulation, Formulation::FEEC}) {
        Operator const
                op(equations,
                   device(r),
                   device(y),
                   device(theta),
                   0.,
                   false,
                   mixed,
                   {},
                   geometry,
                   GridTopology3D::Cylindrical,
                   2,
                   formulation);
        Kokkos::View<double**> tangent("mixed tangent", op.size(), 1);
        apply_jacobian(Exec(), op, state, direction, tangent);
        auto const jv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tangent);
        std::vector<double> product(op.size()), diagonal(op.size());
        auto const matrix = op.assemble(state);
        for (auto const& e : matrix.nonzeros) {
            product[e.row] += e.value * gradient(e.column, 0);
            if (e.row == e.column)
                diagonal[e.row] += e.value;
        }
        auto const jacobi = op.assemble_diagonal(state);
        for (auto const& e : jacobi.nonzeros) {
            EXPECT_NEAR(e.value, diagonal[e.row], 1.e-10);
            EXPECT_NEAR(product[e.row], jv(e.row, 0), 1.e-10);
        }
    }
    geometry[0] = {};
    EXPECT_THROW(
            Quadrature(1, r, y, theta, {}, geometry, GridTopology3D::Cylindrical),
            std::invalid_argument);
}

TEST(OnelabIntegration, RoundedWindingCurrentIsCurlOfStream)
{
    similie::physics::magnetostatics::RoundedWinding const coil {2., 3., 1., -1., 1., 5.};
    for (double x : {-2.4, 0., 2.4})
        for (double z : {-3.4, 0., 3.4}) {
            auto const j = coil.current({x, 0., z});
            double const h = 1.e-6;
            auto stream = [&](double u, double v) { return coil.stream({u, 0., v})[1]; };
            EXPECT_NEAR(j[0], (stream(x, z - h) - stream(x, z + h)) / (2 * h), 1.e-8);
            EXPECT_NEAR(j[2], (stream(x + h, z) - stream(x - h, z)) / (2 * h), 1.e-8);
        }
    EXPECT_DOUBLE_EQ(coil.current({-2.5, 0., 0.})[2], 5.);
    EXPECT_DOUBLE_EQ(coil.current({2.8, 0., 3.8})[0], 0.);
    EXPECT_DOUBLE_EQ(coil.stream({0., 0., 0.})[1], 5.);
    EXPECT_DOUBLE_EQ(coil.stream({0., 1.1, 0.})[1], 0.);
}
