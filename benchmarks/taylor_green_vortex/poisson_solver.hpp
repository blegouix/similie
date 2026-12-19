// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

#include <similie/feec/periodic_hodge.hpp>
#include <similie/solvers/minimize_strong_formulation_residual.hpp>

#include <Kokkos_Core.hpp>

#include "profiling.hpp"
#include "structured_grid.hpp"

namespace taylor_green_vortex {
template <class Operator, class Source, class Solution>
similie::solvers::StrongFormulationSolverDiagnostics profiled_poisson_solve(
        std::string const& name,
        Kokkos::DefaultExecutionSpace const& exec,
        Operator const& operation,
        Source const& source,
        Solution const& solution,
        similie::solvers::StrongFormulationSolverSettings const& settings)
{
    ProfilingRegion const region("optimizer/" + name);
    return similie::solvers::
            minimize_strong_formulation_residual(exec, operation, source, solution, settings);
}

/** Reusable Ginkgo preconditioning for the periodic scalar and vector solves.
 * The seven-point Laplacian plus a unit shift is an SPD approximation used only
 * for preconditioning. The outer Krylov method still applies the native DEC
 * operator and checks its residual. The shift makes the coarse systems invertible
 * without changing the physical equation or its constant-potential gauge.
 * \important This operator and documentation is fully AI-generated.
 */
class PoissonSolver
{
    int const m_n, m_components;
    double const m_h;
    std::shared_ptr<gko::LinOp const> m_preconditioner;
    similie::solvers::PreconditionerType m_type = similie::solvers::PreconditionerType::Identity;

public:
    PoissonSolver(int n, int components, double h) : m_n(n), m_components(components), m_h(h) {}

    template <class System>
    similie::solvers::StrongFormulationSolverSettings settings(
            std::optional<System> const& mixed,
            StructuredGrid const& grid)
    {
        similie::solvers::StrongFormulationSolverSettings settings;
        // The CI meshes benefit from sparse polynomial preconditioning;
        // tiny validation meshes converge faster without its extra kernels.
        settings.preconditioner = m_n >= 64 ? similie::solvers::PreconditionerType::ChebyshevJacobi
                                            : similie::solvers::PreconditionerType::Identity;
        settings.use_initial_guess
                = !similie::solvers::detail::env_value_equals("SIMILIE_TGV_WARM_START", "0");
        settings.relative_tolerance = 1e-11;
        // A varying metric couples the modes, including those absent
        // from the uniform initial condition.
        settings.max_iterations = (grid.mapped_hodge ? 32 : 8) * m_n;
        if (mixed) {
            // The mixed operator is symmetric indefinite. MINRES requires a fixed SPD map.
            settings.krylov_method = similie::solvers::KrylovMethod::Minres;
            settings.preconditioner = similie::solvers::PreconditionerType::Identity;
            settings.max_iterations = (grid.mapped_hodge ? 64 : 32) * m_n;
            settings.relative_tolerance = 1.e-12;
            // The reference graph bound assumes a constant metric.
            if (grid.mapped_hodge)
                return settings;
            char const* const option = std::getenv("SIMILIE_FEEC_PRECONDITIONER");
            char const* const solver = std::getenv("SIMILIE_SOLVER");
            std::string_view method = option ? option : "hybrid";
            if (!option && solver && *solver)
                method = std::string_view(solver) == "bicgstab" ? "triangular" : "graph";
            // Forward substitution satisfies the upper flux equation exactly.
            // On the CI meshes, lumping the two graph blocks cuts the
            // cost of polynomial mass applications. For Fourier it costs
            // too many extra MINRES iterations. The mixed equations and
            // residual checks always use the consistent mass.
            if (method == "hybrid") {
                if constexpr (System::form_degree == 0) {
                    method = "triangular";
                } else {
                    using Basis = sil::basis_function::Reconstruction;
                    Basis const basis = StructuredGrid::basis_method(grid.configuration);
                    method = m_n >= 64 && (basis == Basis::Lagrange2 || basis == Basis::Spline3)
                                     ? "lumped-graph"
                                     : "graph";
                }
            }
            bool const triangular = method == "triangular";
            if (triangular) {
                settings.krylov_method = similie::solvers::KrylovMethod::Bicgstab;
                if (similie::solvers::detail::selected_krylov_method(settings, true)
                    != settings.krylov_method)
                    throw std::invalid_argument(
                            "Triangular FEEC preconditioning requires BiCGStab in TGV");
            }
            if (!m_preconditioner) {
                if (method == "identity")
                    return settings;
                bool const lumped = method == "lumped-graph";
                if (method != "graph" && method != "mass" && !lumped && !triangular)
                    throw std::invalid_argument("Unknown SIMILIE_FEEC_PRECONDITIONER");
                // The derivative norm grows linearly with resolution. Cap the
                // polynomial cost at the largest degree measured on the CI mesh.
                int const degree = std::clamp(m_n / 4, 4, 16);
                int const steps
                        = method == "mass"
                                  ? 1
                                  : similie::solvers::detail::
                                            env_int_or("SIMILIE_CHEBYSHEV_ITERATIONS", degree);
                double const bound = lumped || steps == 1
                                             ? 12. / (m_h * m_h)
                                             : sil::feec::periodic_derivative_norm_squared_bound(
                                                       grid.hodge,
                                                       m_h,
                                                       m_n);
                // Scale the graph term so this fixed polynomial resolves the
                // interval even when a fine mesh would require more steps.
                double const weight = std::min(1., (double(steps) * steps - 1.) / bound);
                using Preconditioner = typename System::Preconditioner;
                Kokkos::DefaultExecutionSpace exec;
                m_preconditioner = std::make_shared<similie::solvers::detail::MatrixFreeLinOp<
                        Kokkos::DefaultExecutionSpace,
                        Preconditioner>>(
                        gko::ext::kokkos::create_executor(exec),
                        exec,
                        std::make_shared<
                                Preconditioner>(*mixed, steps, weight, bound, lumped, triangular));
            }
            settings.generated_preconditioner = m_preconditioner;
            return settings;
        }
        // Exact spectral bounds for the Jacobi-scaled, shifted surrogate.
        double const diagonal = 6 / (m_h * m_h) + 1;
        settings.chebyshev_lower_bound = 1 / diagonal;
        settings.chebyshev_upper_bound = (12 / (m_h * m_h) + 1) / diagonal;
        // A longer polynomial saves expensive matrix-free Laplacian calls
        // on finer meshes. Balance these against the extra sparse products.
        int const iterations = similie::solvers::detail::
                env_int_or("SIMILIE_CHEBYSHEV_ITERATIONS", m_n >= 128 ? 12 : 10);
        settings.chebyshev_iterations = static_cast<unsigned int>(std::max(1, iterations));
        similie::solvers::PreconditionerType const type
                = similie::solvers::detail::selected_preconditioner(settings);
        if (!m_preconditioner || type != m_type) {
            ProfilingRegion const region("preconditioner/build");
            Kokkos::DefaultExecutionSpace exec;
            std::shared_ptr<gko::Executor> const executor = gko::ext::kokkos::create_executor(exec);
            int const n = m_n, cells = n * n * n, rows = cells * m_components;
            int const stride_per_cell = grid.configuration.direct_feec() ? m_components : 1;
            if (type == similie::solvers::PreconditionerType::Identity) {
                m_preconditioner
                        = similie::solvers::detail::build_identity_preconditioner(executor, rows);
            } else {
                std::shared_ptr<gko::matrix::Csr<double, gko::int32>> matrix
                        = gko::matrix::Csr<double, gko::int32>::
                                create(executor, gko::dim<2>(rows, rows), 7 * std::size_t(rows));
                double* const values = matrix->get_values();
                gko::int32* const columns = matrix->get_col_idxs();
                gko::int32* const pointers = matrix->get_row_ptrs();
                double const scale = 1 / (m_h * m_h);
                Kokkos::parallel_for(
                        "periodic_poisson_preconditioner",
                        Kokkos::RangePolicy<>(exec, 0, rows + 1),
                        KOKKOS_LAMBDA(int row) {
                            pointers[row] = 7 * row;
                            if (row == rows)
                                return;
                            int const i = row / stride_per_cell % cells;
                            values[7 * row] = 6 * scale + 1;
                            columns[7 * row] = row;
                            for (int axis = 0; axis < 3; ++axis) {
                                int const stride = axis == 0 ? n * n : (axis == 1 ? n : 1);
                                int const coordinate = (i / stride) % n;
                                for (int side = 0; side < 2; ++side) {
                                    int const offset = 1 + 2 * axis + side;
                                    int const neighbor = i
                                                         + (((coordinate + (side ? 1 : n - 1)) % n)
                                                            - coordinate)
                                                                   * stride;
                                    values[7 * row + offset] = -scale;
                                    columns[7 * row + offset]
                                            = row + stride_per_cell * (neighbor - i);
                                }
                            }
                        });
                exec.fence();
                matrix->sort_by_column_index();
                matrix->set_strategy(matrix->get_strategy());
                m_preconditioner = similie::solvers::detail::
                        build_preconditioner(executor, matrix, settings);
            }
            executor->synchronize();
            m_type = type;
        }
        settings.generated_preconditioner = m_preconditioner;
        return settings;
    }
};
} // namespace taylor_green_vortex
