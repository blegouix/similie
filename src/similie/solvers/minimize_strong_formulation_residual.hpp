// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/log/convergence.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/identity.hpp>
#include <ginkgo/core/multigrid/pgm.hpp>
#include <ginkgo/core/preconditioner/gauss_seidel.hpp>
#include <ginkgo/core/preconditioner/isai.hpp>
#include <ginkgo/core/preconditioner/jacobi.hpp>
#include <ginkgo/core/preconditioner/sor.hpp>
#include <ginkgo/core/solver/bicgstab.hpp>
#include <ginkgo/core/solver/cg.hpp>
#include <ginkgo/core/solver/chebyshev.hpp>
#include <ginkgo/core/solver/fcg.hpp>
#include <ginkgo/core/solver/gcr.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/solver/idr.hpp>
#include <ginkgo/core/solver/ir.hpp>
#include <ginkgo/core/solver/minres.hpp>
#include <ginkgo/core/solver/multigrid.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>
#include <ginkgo/extensions/kokkos.hpp>

#include <Kokkos_Core.hpp>

namespace similie::solvers {

enum class Criterion {
    PotentialTemporalDerivative,
    MomentsTemporalDerivative,
    PotentialAndMomentsTemporalDerivative,
};

enum class PreconditionerType {
    Identity,
    Jacobi,
    SpdIsai,
    SymmetricGaussSeidel,
    Ssor,
    ChebyshevJacobi,
    IrJacobi,
    GeneralIsai,
    Multigrid,
};

inline constexpr std::string_view preconditioner_name(PreconditionerType preconditioner)
{
    switch (preconditioner) {
    case PreconditionerType::Identity:
        return "Identity";
    case PreconditionerType::Jacobi:
        return "Jacobi";
    case PreconditionerType::SpdIsai:
        return "SpdIsai";
    case PreconditionerType::SymmetricGaussSeidel:
        return "SymmetricGaussSeidel";
    case PreconditionerType::Ssor:
        return "Ssor";
    case PreconditionerType::ChebyshevJacobi:
        return "ChebyshevJacobi";
    case PreconditionerType::IrJacobi:
        return "IrJacobi";
    case PreconditionerType::GeneralIsai:
        return "GeneralIsai";
    case PreconditionerType::Multigrid:
        return "Multigrid";
    }
    return "Jacobi";
}

inline PreconditionerType parse_preconditioner(std::string_view name)
{
    if (name == "Identity" || name == "identity") {
        return PreconditionerType::Identity;
    }
    if (name == "Jacobi" || name == "jacobi") {
        return PreconditionerType::Jacobi;
    }
    if (name == "SpdIsai" || name == "spd-isai" || name == "spd_isai") {
        return PreconditionerType::SpdIsai;
    }
    if (name == "SymmetricGaussSeidel" || name == "symmetric-gauss-seidel"
        || name == "symmetric_gauss_seidel") {
        return PreconditionerType::SymmetricGaussSeidel;
    }
    if (name == "Ssor" || name == "SSOR" || name == "ssor") {
        return PreconditionerType::Ssor;
    }
    if (name == "ChebyshevJacobi" || name == "chebyshev-jacobi" || name == "chebyshev_jacobi") {
        return PreconditionerType::ChebyshevJacobi;
    }
    if (name == "IrJacobi" || name == "ir-jacobi" || name == "ir_jacobi") {
        return PreconditionerType::IrJacobi;
    }
    if (name == "GeneralIsai" || name == "general-isai" || name == "general_isai"
        || name == "isai") {
        return PreconditionerType::GeneralIsai;
    }
    if (name == "Multigrid" || name == "multigrid" || name == "amg") {
        return PreconditionerType::Multigrid;
    }
    throw std::runtime_error("unknown strong-formulation preconditioner: " + std::string(name));
}

enum class KrylovMethod { Automatic, Cg, Fcg, Gmres, Bicgstab, Gcr, Idr, Minres };

struct StrongFormulationSolverSettings
{
    unsigned int max_iterations = 2000U;
    double relative_tolerance = 1.0e-12;
    unsigned int jacobi_max_block_size = 1U;
    bool use_matrix_free = true;
    bool use_initial_guess = false;
    // Reuse an already generated preconditioner and its executor across solves.
    std::shared_ptr<gko::LinOp const> generated_preconditioner;
    Criterion criterion = Criterion::MomentsTemporalDerivative;
    PreconditionerType preconditioner = PreconditionerType::Jacobi;
    double vector_potential_gauge_penalty = 20.0;
    double sor_relaxation_factor = 1.2;
    unsigned int chebyshev_iterations = 8U;
    double chebyshev_lower_bound = 0.05;
    double chebyshev_upper_bound = 1.5;
    unsigned int ir_iterations = 8U;
    double ir_relaxation_factor = 1.0;
    double multigrid_relaxation_factor = 0.8;
    // Zero retains the requested linear tolerance at every Newton step.
    double max_newton_forcing = 0.;
    KrylovMethod krylov_method = KrylovMethod::Automatic;
    std::optional<int> gmres_krylov_dim;
};

struct StrongFormulationSolverDiagnostics
{
    unsigned int iterations = 0U;
    double rhs_norm_l2 = 0.0;
    double initial_residual_l2 = 0.0;
    double final_residual_l2 = 0.0;
    double final_relative_residual = 0.0;
    double duration = 0.0;
    bool converged = true;
};

namespace detail {

inline unsigned int solver_progress_stride()
{
    char const* const value = std::getenv("SIMILIE_SOLVER_PROGRESS_STRIDE");
    if (value == nullptr || value[0] == '\0') {
        return 1000U;
    }

    char* parse_end = nullptr;
    unsigned long const parsed = std::strtoul(value, &parse_end, 10);
    if (parse_end == value) {
        return 1U;
    }
    if (parsed == 0UL) {
        return 0U;
    }
    if (parsed > std::numeric_limits<unsigned int>::max()) {
        return std::numeric_limits<unsigned int>::max();
    }
    return static_cast<unsigned int>(parsed);
}

inline bool solver_progress_enabled()
{
    return solver_progress_stride() != 0U;
}

inline bool env_flag_enabled(char const* name)
{
    char const* const value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

inline void require_convergence(
        StrongFormulationSolverDiagnostics const& diagnostics,
        double tolerance,
        char const* stage)
{
    if (diagnostics.converged && std::isfinite(diagnostics.final_residual_l2)
        && std::isfinite(diagnostics.final_relative_residual)
        && diagnostics.final_relative_residual <= tolerance)
        return;

    std::ostringstream message;
    message << "SimiLie " << stage << " solve did not converge after " << diagnostics.iterations
            << " iterations, converged=" << diagnostics.converged
            << ", true relative residual=" << diagnostics.final_relative_residual
            << ", tolerance=" << tolerance;
    throw std::runtime_error(message.str());
}

inline bool env_value_equals(char const* name, char const* expected)
{
    char const* const value = std::getenv(name);
    return value != nullptr && std::string_view(value) == expected;
}

inline double env_double_or(char const* name, double default_value)
{
    char const* const value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    char* parse_end = nullptr;
    double const parsed = std::strtod(value, &parse_end);
    if (parse_end == value) {
        return default_value;
    }
    return parsed;
}

inline int env_int_or(char const* name, int default_value)
{
    char const* const value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    char* parse_end = nullptr;
    long const parsed = std::strtol(value, &parse_end, 10);
    if (parse_end == value) {
        return default_value;
    }
    if (parsed > std::numeric_limits<int>::max()) {
        return std::numeric_limits<int>::max();
    }
    if (parsed < std::numeric_limits<int>::min()) {
        return std::numeric_limits<int>::min();
    }
    return static_cast<int>(parsed);
}

template <class MatrixData>
void log_matrix_diagnostics(MatrixData const& matrix_data)
{
    std::size_t const size = matrix_data.size[0];
    std::vector<double> diagonal(size, 0.0);
    std::size_t negative_diagonal_count = 0;
    std::size_t zero_diagonal_count = 0;
    double min_diagonal = std::numeric_limits<double>::infinity();
    double max_diagonal = -std::numeric_limits<double>::infinity();
    std::vector<double> off_diagonal_abs_row_sum(size, 0.0);
    for (auto const& entry : matrix_data.nonzeros) {
        if (entry.row == entry.column) {
            diagonal[static_cast<std::size_t>(entry.row)] += entry.value;
        } else {
            off_diagonal_abs_row_sum[static_cast<std::size_t>(entry.row)] += std::abs(entry.value);
        }
    }
    double jacobi_gershgorin_lower = std::numeric_limits<double>::infinity();
    double jacobi_gershgorin_upper = -std::numeric_limits<double>::infinity();
    double jacobi_max_abs_off_diagonal_row_sum = 0.0;
    for (double const value : diagonal) {
        if (value < 0.0) {
            ++negative_diagonal_count;
        }
        if (value == 0.0) {
            ++zero_diagonal_count;
        }
        min_diagonal = std::min(min_diagonal, value);
        max_diagonal = std::max(max_diagonal, value);
    }
    for (std::size_t row = 0; row < size; ++row) {
        if (diagonal[row] == 0.0) {
            continue;
        }
        double const scaled_radius = off_diagonal_abs_row_sum[row] / std::abs(diagonal[row]);
        jacobi_max_abs_off_diagonal_row_sum
                = std::max(jacobi_max_abs_off_diagonal_row_sum, scaled_radius);
        jacobi_gershgorin_lower = std::min(jacobi_gershgorin_lower, 1.0 - scaled_radius);
        jacobi_gershgorin_upper = std::max(jacobi_gershgorin_upper, 1.0 + scaled_radius);
    }

    double max_abs_asymmetry = 0.0;
    std::size_t asymmetric_entry_count = 0;
    bool const symmetry_diagnostics_skipped
            = env_flag_enabled("SIMILIE_SKIP_MATRIX_SYMMETRY_DIAGNOSTICS");
    if (!symmetry_diagnostics_skipped) {
        auto matrix_entries = std::unordered_map<std::uint64_t, double>();
        matrix_entries.reserve(matrix_data.nonzeros.size());
        auto const entry_key = [size](std::size_t row, std::size_t column) {
            return static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(size)
                   + static_cast<std::uint64_t>(column);
        };
        for (auto const& entry : matrix_data.nonzeros) {
            matrix_entries[entry_key(
                    static_cast<std::size_t>(entry.row),
                    static_cast<std::size_t>(entry.column))]
                    += entry.value;
        }
        for (auto const& [key, value] : matrix_entries) {
            std::size_t const row
                    = static_cast<std::size_t>(key / static_cast<std::uint64_t>(size));
            std::size_t const column
                    = static_cast<std::size_t>(key % static_cast<std::uint64_t>(size));
            double transposed_value = 0.0;
            if (auto const transposed = matrix_entries.find(entry_key(column, row));
                transposed != matrix_entries.end()) {
                transposed_value = transposed->second;
            }
            double const asymmetry = std::abs(value - transposed_value);
            if (asymmetry
                > 1.0e-10 * std::max({1.0, std::abs(value), std::abs(transposed_value)})) {
                ++asymmetric_entry_count;
            }
            max_abs_asymmetry = std::max(max_abs_asymmetry, asymmetry);
        }
    }

    std::cout << "SimiLie matrix diagnostics: size=" << size
              << " nonzeros=" << matrix_data.nonzeros.size() << " diagonal_min=" << min_diagonal
              << " diagonal_max=" << max_diagonal
              << " diagonal_negative_count=" << negative_diagonal_count
              << " diagonal_zero_count=" << zero_diagonal_count
              << " jacobi_gershgorin_lower=" << jacobi_gershgorin_lower
              << " jacobi_gershgorin_upper=" << jacobi_gershgorin_upper
              << " jacobi_max_abs_off_diagonal_row_sum=" << jacobi_max_abs_off_diagonal_row_sum
              << " symmetry_diagnostics_skipped=" << symmetry_diagnostics_skipped
              << " asymmetric_entry_count=" << asymmetric_entry_count
              << " max_abs_asymmetry=" << max_abs_asymmetry << '\n';
}

class SolverProgressLogger final : public gko::log::Logger
{
public:
    SolverProgressLogger(
            std::shared_ptr<gko::Executor const> master_executor,
            double initial_residual_l2,
            unsigned int stride)
        : Logger(gko::log::Logger::iteration_complete_mask)
        , m_master_executor(std::move(master_executor))
        , m_initial_residual_l2(initial_residual_l2)
        , m_stride(stride)
    {
    }

protected:
    using gko::log::Logger::on_iteration_complete;

    void on_iteration_complete(
            gko::LinOp const*,
            gko::LinOp const*,
            gko::LinOp const*,
            gko::size_type const& num_iterations,
            gko::LinOp const* residual,
            gko::LinOp const* residual_norm,
            gko::LinOp const*,
            gko::array<gko::stopping_status> const*,
            bool) const override
    {
        if (m_stride == 0U || num_iterations % m_stride != 0U) {
            return;
        }
        std::optional<double> residual_l2 = residual_norm_value(residual_norm);
        if (!residual_l2.has_value()) {
            residual_l2 = residual_vector_l2(residual);
        }
        if (!residual_l2.has_value()) {
            return;
        }
        double const relative_residual
                = m_initial_residual_l2 == 0.0 ? 0.0 : *residual_l2 / m_initial_residual_l2;
        std::cout << "SimiLie solver progress: iteration=" << num_iterations
                  << " residual_l2=" << *residual_l2 << " relative_residual=" << relative_residual
                  << std::endl;
    }

private:
    std::optional<double> residual_norm_value(gko::LinOp const* residual_norm) const
    {
        auto const* residual_norm_dense
                = dynamic_cast<gko::matrix::Dense<double> const*>(residual_norm);
        if (residual_norm_dense == nullptr) {
            return std::nullopt;
        }
        auto host_dense = gko::matrix::Dense<
                double>::create(m_master_executor, residual_norm_dense->get_size());
        residual_norm_dense->convert_to(host_dense.get());
        return host_dense->at(0, 0);
    }

    std::optional<double> residual_vector_l2(gko::LinOp const* residual) const
    {
        auto const* residual_dense = dynamic_cast<gko::matrix::Dense<double> const*>(residual);
        if (residual_dense == nullptr) {
            return std::nullopt;
        }
        auto host_dense
                = gko::matrix::Dense<double>::create(m_master_executor, residual_dense->get_size());
        residual_dense->convert_to(host_dense.get());
        double squared_norm = 0.0;
        for (gko::size_type row = 0; row < host_dense->get_size()[0]; ++row) {
            for (gko::size_type column = 0; column < host_dense->get_size()[1]; ++column) {
                double const value = host_dense->at(row, column);
                squared_norm += value * value;
            }
        }
        return std::sqrt(squared_norm);
    }

    std::shared_ptr<gko::Executor const> m_master_executor;
    double m_initial_residual_l2;
    unsigned int m_stride;
};

inline void log_nonlinear_progress(
        unsigned int iteration,
        StrongFormulationSolverDiagnostics const& diagnostics)
{
    if (!solver_progress_enabled()) {
        return;
    }
    std::cout << "SimiLie nonlinear progress: iteration=" << iteration
              << " residual_l2=" << diagnostics.final_residual_l2
              << " relative_residual=" << diagnostics.final_relative_residual << std::endl;
}

template <class ExecSpace, class OperatorModel, class = void>
struct MatrixFreeWorkspaceTraits
{
    static constexpr bool enabled = false;
    struct type
    {
    };
};

template <class ExecSpace, class OperatorModel>
struct MatrixFreeWorkspaceTraits<
        ExecSpace,
        OperatorModel,
        std::void_t<decltype(std::declval<OperatorModel const&>().create_matrix_free_workspace(
                std::declval<ExecSpace>()))>>
{
    static constexpr bool enabled = true;
    using type = decltype(std::declval<OperatorModel const&>().create_matrix_free_workspace(
            std::declval<ExecSpace>()));
};

template <class OperatorModel>
bool uses_precomputed_matrix_free_stencils(OperatorModel const& operator_model)
{
    if constexpr (requires(OperatorModel const& model) { model.has_precomputed_stencils(); }) {
        return operator_model.has_precomputed_stencils();
    }
    return false;
}

template <class ExecSpace, class ViewType1, class ViewType2>
double dot(ExecSpace const& exec_space, ViewType1 const& lhs, ViewType2 const& rhs)
{
    double result = 0.0;
    Kokkos::parallel_reduce(
            "similie_dot",
            Kokkos::RangePolicy<ExecSpace>(exec_space, 0, lhs.extent(0)),
            KOKKOS_LAMBDA(std::size_t row, double& local_sum) {
                for (std::size_t column = 0; column < lhs.extent(1); ++column)
                    local_sum += lhs(row, column) * rhs(row, column);
            },
            result);
    exec_space.fence();
    return result;
}

template <class ExecSpace, class ViewType>
double residual_norm_l2(ExecSpace const& exec_space, ViewType const& residual)
{
    return std::sqrt(dot(exec_space, residual, residual));
}

// A single right-hand side is stored as a dense matrix with one column.
// Launch one thread per row in that case, preserving strides of mapped views.
template <class ExecSpace, class View, class Operation>
void for_each_dense_entry(
        char const* label,
        ExecSpace const& exec_space,
        View const& view,
        Operation const& operation)
{
    if (view.extent(1) == 1) {
        Kokkos::parallel_for(
                label,
                Kokkos::RangePolicy<ExecSpace>(exec_space, 0, view.extent(0)),
                KOKKOS_LAMBDA(std::size_t row) { operation(row, 0); });
    } else {
        Kokkos::parallel_for(
                label,
                Kokkos::MDRangePolicy<
                        ExecSpace,
                        Kokkos::Rank<2>>(exec_space, {0, 0}, {view.extent(0), view.extent(1)}),
                operation);
    }
    exec_space.fence();
}

template <class ExecSpace, class ViewType>
void fill(ExecSpace const& exec_space, ViewType const& view, double value)
{
    for_each_dense_entry(
            "similie_fill",
            exec_space,
            view,
            KOKKOS_LAMBDA(std::size_t row, std::size_t column) { view(row, column) = value; });
}

template <class ExecSpace, class DestinationView, class SourceView>
void copy(ExecSpace const& exec_space, DestinationView const& destination, SourceView const& source)
{
    for_each_dense_entry(
            "similie_copy",
            exec_space,
            destination,
            KOKKOS_LAMBDA(std::size_t row, std::size_t column) {
                destination(row, column) = source(row, column);
            });
}

template <class ExecSpace, class ViewType1, class ViewType2, class ViewType3>
void update_axpby(
        ExecSpace const& exec_space,
        ViewType1 const& destination,
        double alpha,
        ViewType2 const& x,
        double beta,
        ViewType3 const& y)
{
    for_each_dense_entry(
            "similie_axpby",
            exec_space,
            destination,
            KOKKOS_LAMBDA(std::size_t row, std::size_t column) {
                destination(row, column) = alpha * x(row, column) + beta * y(row, column);
            });
}

template <class ExecSpace, class ViewType1, class ViewType2>
void axpy_inplace(
        ExecSpace const& exec_space,
        ViewType1 const& destination,
        double alpha,
        ViewType2 const& source)
{
    for_each_dense_entry(
            "similie_axpy_inplace",
            exec_space,
            destination,
            KOKKOS_LAMBDA(std::size_t row, std::size_t column) {
                destination(row, column) += alpha * source(row, column);
            });
}

template <class KokkosViewType>
struct GkoDenseHandle
{
    std::shared_ptr<gko::matrix::Dense<typename KokkosViewType::non_const_value_type>> dense;
    std::unique_ptr<Kokkos::View<
            typename KokkosViewType::non_const_value_type**,
            Kokkos::LayoutRight,
            typename KokkosViewType::memory_space>>
            owned_view;
};

template <class KokkosViewType>
auto to_gko_dense(std::shared_ptr<gko::Executor const> const& gko_exec, KokkosViewType const& view)
{
    static_assert(Kokkos::is_view_v<KokkosViewType> && KokkosViewType::rank == 2);
    using value_type = typename KokkosViewType::traits::value_type;
    using non_const_value_type = typename KokkosViewType::non_const_value_type;
    using owning_view_type = Kokkos::View<
            non_const_value_type**,
            Kokkos::LayoutRight,
            typename KokkosViewType::memory_space>;

    GkoDenseHandle<KokkosViewType> handle;
    if (view.stride(1) == 1) {
        handle.dense = gko::matrix::Dense<value_type>::
                create(gko_exec,
                       gko::dim<2>(view.extent(0), view.extent(1)),
                       gko::array<value_type>::view(gko_exec, view.span(), view.data()),
                       view.stride(0));
        return handle;
    }

    handle.owned_view = std::make_unique<
            owning_view_type>("similie_gko_dense_bridge", view.extent(0), view.extent(1));
    Kokkos::deep_copy(*handle.owned_view, view);
    handle.dense = gko::matrix::Dense<value_type>::
            create(gko_exec,
                   gko::dim<2>(handle.owned_view->extent(0), handle.owned_view->extent(1)),
                   gko::array<value_type>::
                           view(gko_exec, handle.owned_view->span(), handle.owned_view->data()),
                   handle.owned_view->stride(0));
    return handle;
}

template <class DestinationView, class KokkosViewType>
void copy_back_from_gko_dense_bridge(
        DestinationView const& destination,
        GkoDenseHandle<KokkosViewType> const& handle)
{
    if (handle.owned_view) {
        Kokkos::deep_copy(destination, *handle.owned_view);
    }
}

inline std::shared_ptr<gko::matrix::Csr<double, gko::int32>> csr_from_matrix_data(
        std::shared_ptr<gko::Executor const> const& gko_exec,
        gko::matrix_data<double, gko::int32> const& matrix_data)
{
    using matrix_type = gko::matrix::Csr<double, gko::int32>;
    std::vector<double> values(matrix_data.nonzeros.size());
    std::vector<gko::int32> columns(matrix_data.nonzeros.size());
    std::vector<gko::int32> row_ptrs(matrix_data.size[0] + 1, 0);
    for (auto const& nonzero : matrix_data.nonzeros) {
        ++row_ptrs[static_cast<std::size_t>(nonzero.row) + 1];
    }
    for (std::size_t row = 0; row < matrix_data.size[0]; ++row) {
        row_ptrs[row + 1] += row_ptrs[row];
    }

    auto next_offsets = row_ptrs;
    auto const next_offsets_view = Kokkos::
            View<gko::int32*, Kokkos::HostSpace>(next_offsets.data(), next_offsets.size());
    auto const nonzeros_view = Kokkos::View<
            gko::matrix_data<double, gko::int32>::nonzero_type const*,
            Kokkos::HostSpace>(matrix_data.nonzeros.data(), matrix_data.nonzeros.size());
    auto const columns_view
            = Kokkos::View<gko::int32*, Kokkos::HostSpace>(columns.data(), columns.size());
    auto const values_view = Kokkos::View<double*, Kokkos::HostSpace>(values.data(), values.size());
    Kokkos::parallel_for(
            "similie_pack_ginkgo_csr_arrays",
            Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(
                    Kokkos::DefaultHostExecutionSpace(),
                    0,
                    static_cast<Kokkos::DefaultHostExecutionSpace::size_type>(
                            matrix_data.nonzeros.size())),
            KOKKOS_LAMBDA(std::size_t nonzero_index) {
                auto const nonzero = nonzeros_view(nonzero_index);
                gko::int32 const output_index
                        = Kokkos::atomic_fetch_add(&next_offsets_view(nonzero.row), 1);
                columns_view(static_cast<std::size_t>(output_index)) = nonzero.column;
                values_view(static_cast<std::size_t>(output_index)) = nonzero.value;
            });
    Kokkos::DefaultHostExecutionSpace().fence();

    return std::shared_ptr<matrix_type>(
            matrix_type::
                    create(gko_exec,
                           matrix_data.size,
                           gko::array<double>(gko_exec, values.begin(), values.end()),
                           gko::array<gko::int32>(gko_exec, columns.begin(), columns.end()),
                           gko::array<gko::int32>(gko_exec, row_ptrs.begin(), row_ptrs.end()))
                            .release());
}

template <class OperatorModel>
std::shared_ptr<gko::matrix::Csr<double, gko::int32>> build_matrix(
        std::shared_ptr<gko::Executor const> const& gko_exec,
        OperatorModel const& operator_model)
{
    if constexpr (requires { assemble_matrix_data(operator_model); }) {
        auto matrix_data = assemble_matrix_data(operator_model);
        matrix_data.sum_duplicates();
        if (env_flag_enabled("SIMILIE_MATRIX_DIAGNOSTICS"))
            log_matrix_diagnostics(matrix_data);
        return csr_from_matrix_data(gko_exec, matrix_data);
    } else {
        throw std::invalid_argument(
                "This operator supports only matrix-free solves with identity preconditioning");
    }
}

template <class OperatorModel, class StateView>
std::shared_ptr<gko::matrix::Csr<double, gko::int32>> build_matrix(
        std::shared_ptr<gko::Executor const> const& gko_exec,
        OperatorModel const& operator_model,
        StateView const& state)
{
    auto matrix_data = assemble_matrix_data(operator_model, state);
    matrix_data.sum_duplicates();
    if (env_flag_enabled("SIMILIE_MATRIX_DIAGNOSTICS")) {
        log_matrix_diagnostics(matrix_data);
    }
    return csr_from_matrix_data(gko_exec, matrix_data);
}

template <class ExecSpace, class OperatorModel>
class MatrixFreeLinOp
    : public gko::LinOp
    , public gko::EnableCloneable<MatrixFreeLinOp<ExecSpace, OperatorModel>>
{
    using value_type = double;
    using dense_type = gko::matrix::Dense<value_type>;
    using memory_space = typename ExecSpace::memory_space;
    using base_type = gko::LinOp;
    using workspace_traits = MatrixFreeWorkspaceTraits<ExecSpace, OperatorModel>;
    using workspace_type = typename workspace_traits::type;

    ExecSpace m_exec_space;
    std::shared_ptr<OperatorModel const> m_operator_model;
    mutable std::shared_ptr<workspace_type> m_workspace;
    mutable Kokkos::View<double**, Kokkos::LayoutRight, memory_space> m_advanced_applied;
    mutable std::size_t m_apply_count = 0;
    mutable std::size_t m_advanced_apply_count = 0;
    mutable double m_apply_duration = 0.0;
    mutable double m_advanced_apply_duration = 0.0;

public:
    explicit MatrixFreeLinOp(std::shared_ptr<gko::Executor const> exec)
        : base_type(std::move(exec))
        , m_exec_space()
        , m_operator_model()
    {
    }

    MatrixFreeLinOp(
            std::shared_ptr<gko::Executor const> exec,
            ExecSpace const& exec_space,
            std::shared_ptr<OperatorModel const> operator_model)
        : base_type(exec, gko::dim<2>(operator_model->size(), operator_model->size()))
        , m_exec_space(exec_space)
        , m_operator_model(std::move(operator_model))
        , m_advanced_applied(
                  "similie_matrix_free_linop_advanced_workspace",
                  m_operator_model->size(),
                  1)
    {
        if constexpr (workspace_traits::enabled) {
            if (!uses_precomputed_matrix_free_stencils(*m_operator_model)) {
                m_workspace = std::make_shared<workspace_type>(
                        m_operator_model->create_matrix_free_workspace(m_exec_space));
            }
        }
    }

public:
    void apply_impl(gko::LinOp const* b, gko::LinOp* x) const override
    {
        log_apply_start("simple", m_apply_count + 1);
        auto const apply_start = std::chrono::steady_clock::now();
        auto const* b_dense = dynamic_cast<dense_type const*>(b);
        auto* x_dense = dynamic_cast<dense_type*>(x);
        if (b_dense == nullptr || x_dense == nullptr) {
            throw std::invalid_argument("MatrixFreeLinOp expects dense inputs and outputs");
        }
        auto b_view = gko::ext::kokkos::map_data<memory_space>(*b_dense);
        auto x_view = gko::ext::kokkos::map_data<memory_space>(*x_dense);
        if constexpr (workspace_traits::enabled) {
            if constexpr (requires(
                                  OperatorModel const& model,
                                  ExecSpace const& ex,
                                  decltype(b_view) input,
                                  decltype(x_view) output,
                                  workspace_type& workspace) {
                              model.apply(ex, input, output, workspace);
                          }) {
                if (uses_precomputed_matrix_free_stencils(*m_operator_model)) {
                    m_operator_model->apply(m_exec_space, b_view, x_view);
                } else {
                    if (m_workspace == nullptr) {
                        m_workspace = std::make_shared<workspace_type>(
                                m_operator_model->create_matrix_free_workspace(m_exec_space));
                    }
                    m_operator_model->apply(m_exec_space, b_view, x_view, *m_workspace);
                }
            } else {
                m_operator_model->apply(m_exec_space, b_view, x_view);
            }
        } else {
            m_operator_model->apply(m_exec_space, b_view, x_view);
        }
        m_exec_space.fence();
        auto const apply_end = std::chrono::steady_clock::now();
        ++m_apply_count;
        m_apply_duration += std::chrono::duration<double>(apply_end - apply_start).count();
        log_apply_progress("simple", m_apply_count, m_apply_duration);
    }

    void apply_impl(
            gko::LinOp const* alpha,
            gko::LinOp const* b,
            gko::LinOp const* beta,
            gko::LinOp* x) const override
    {
        log_apply_start("advanced", m_advanced_apply_count + 1);
        auto const apply_start = std::chrono::steady_clock::now();
        auto const* alpha_dense = dynamic_cast<dense_type const*>(alpha);
        auto const* b_dense = dynamic_cast<dense_type const*>(b);
        auto const* beta_dense = dynamic_cast<dense_type const*>(beta);
        auto* x_dense = dynamic_cast<dense_type*>(x);
        if (alpha_dense == nullptr || b_dense == nullptr || beta_dense == nullptr
            || x_dense == nullptr) {
            throw std::invalid_argument(
                    "MatrixFreeLinOp expects dense alpha, beta, input, and output");
        }

        auto alpha_view = gko::ext::kokkos::map_data<memory_space>(*alpha_dense);
        auto b_view = gko::ext::kokkos::map_data<memory_space>(*b_dense);
        auto beta_view = gko::ext::kokkos::map_data<memory_space>(*beta_dense);
        auto x_view = gko::ext::kokkos::map_data<memory_space>(*x_dense);
        if (x_view.extent(0) != m_advanced_applied.extent(0)
            || x_view.extent(1) != m_advanced_applied.extent(1)) {
            throw std::invalid_argument("MatrixFreeLinOp received an unsupported dense shape");
        }
        auto const applied = m_advanced_applied;
        if constexpr (workspace_traits::enabled) {
            if constexpr (requires(
                                  OperatorModel const& model,
                                  ExecSpace const& ex,
                                  decltype(b_view) input,
                                  decltype(applied) output,
                                  workspace_type& workspace) {
                              model.apply(ex, input, output, workspace);
                          }) {
                if (uses_precomputed_matrix_free_stencils(*m_operator_model)) {
                    m_operator_model->apply(m_exec_space, b_view, applied);
                } else {
                    if (m_workspace == nullptr) {
                        m_workspace = std::make_shared<workspace_type>(
                                m_operator_model->create_matrix_free_workspace(m_exec_space));
                    }
                    m_operator_model->apply(m_exec_space, b_view, applied, *m_workspace);
                }
            } else {
                m_operator_model->apply(m_exec_space, b_view, applied);
            }
        } else {
            m_operator_model->apply(m_exec_space, b_view, applied);
        }
        for_each_dense_entry(
                "similie_matrix_free_linop_advanced_apply",
                m_exec_space,
                x_view,
                KOKKOS_LAMBDA(std::size_t row, std::size_t column) {
                    x_view(row, column) = alpha_view(0, 0) * applied(row, column)
                                          + beta_view(0, 0) * x_view(row, column);
                });
        auto const apply_end = std::chrono::steady_clock::now();
        ++m_advanced_apply_count;
        m_advanced_apply_duration += std::chrono::duration<double>(apply_end - apply_start).count();
        log_apply_progress("advanced", m_advanced_apply_count, m_advanced_apply_duration);
    }

    void log_apply_start(char const* apply_kind, std::size_t apply_count) const
    {
        if (!env_flag_enabled("SIMILIE_MATRIX_FREE_APPLY_PROGRESS")) {
            return;
        }
        std::size_t const stride = static_cast<std::size_t>(
                std::max(1, env_int_or("SIMILIE_MATRIX_FREE_APPLY_PROGRESS_STRIDE", 10)));
        if (apply_count == 1 || apply_count % stride == 0) {
            std::cout << "SimiLie matrix-free apply start: kind=" << apply_kind
                      << " count=" << apply_count << std::endl;
        }
    }

    void log_apply_progress(char const* apply_kind, std::size_t apply_count, double duration) const
    {
        if (!env_flag_enabled("SIMILIE_MATRIX_FREE_APPLY_PROGRESS")) {
            return;
        }
        std::size_t const stride = static_cast<std::size_t>(
                std::max(1, env_int_or("SIMILIE_MATRIX_FREE_APPLY_PROGRESS_STRIDE", 10)));
        if (apply_count == 1 || apply_count % stride == 0) {
            std::cout << "SimiLie matrix-free apply progress: kind=" << apply_kind
                      << " count=" << apply_count << " cumulative_duration=" << duration
                      << std::endl;
        }
    }

    void log_timing() const
    {
        if (!env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
            return;
        }
        std::cout << "SimiLie matrix-free operator timing: apply_count=" << m_apply_count
                  << " apply_duration=" << m_apply_duration
                  << " advanced_apply_count=" << m_advanced_apply_count
                  << " advanced_apply_duration=" << m_advanced_apply_duration << '\n';
    }
};

template <class ExecSpace, class OperatorModel, class StateView>
class StateDependentMatrixFreeLinOp
    : public gko::LinOp
    , public gko::EnableCloneable<
              StateDependentMatrixFreeLinOp<ExecSpace, OperatorModel, StateView>>
{
    using value_type = double;
    using dense_type = gko::matrix::Dense<value_type>;
    using memory_space = typename ExecSpace::memory_space;
    using base_type = gko::LinOp;

    ExecSpace m_exec_space;
    std::shared_ptr<OperatorModel const> m_operator_model;
    StateView m_state;
    mutable Kokkos::View<double**, Kokkos::LayoutRight, memory_space> m_advanced_applied;

public:
    static constexpr bool IS_SYMMETRIC = [] {
        if constexpr (requires { OperatorModel::IS_SYMMETRIC; }) {
            return OperatorModel::IS_SYMMETRIC;
        }
        return true;
    }();

    bool is_symmetric() const
    {
        if constexpr (requires { m_operator_model->is_symmetric(); })
            return m_operator_model->is_symmetric();
        return IS_SYMMETRIC;
    }

    explicit StateDependentMatrixFreeLinOp(std::shared_ptr<gko::Executor const> exec)
        : base_type(std::move(exec))
        , m_exec_space()
        , m_operator_model()
        , m_state()
    {
    }

    StateDependentMatrixFreeLinOp(
            std::shared_ptr<gko::Executor const> exec,
            ExecSpace const& exec_space,
            std::shared_ptr<OperatorModel const> operator_model,
            StateView const& state)
        : base_type(exec, gko::dim<2>(operator_model->size(), operator_model->size()))
        , m_exec_space(exec_space)
        , m_operator_model(std::move(operator_model))
        , m_state(state)
        , m_advanced_applied(
                  "similie_state_dependent_linop_advanced_workspace",
                  m_operator_model->size(),
                  1)
    {
    }

public:
    void apply_impl(gko::LinOp const* b, gko::LinOp* x) const override
    {
        auto const* b_dense = dynamic_cast<dense_type const*>(b);
        auto* x_dense = dynamic_cast<dense_type*>(x);
        if (b_dense == nullptr || x_dense == nullptr) {
            throw std::invalid_argument(
                    "StateDependentMatrixFreeLinOp expects dense inputs and outputs");
        }
        auto b_view = gko::ext::kokkos::map_data<memory_space>(*b_dense);
        auto x_view = gko::ext::kokkos::map_data<memory_space>(*x_dense);
        apply_jacobian(m_exec_space, *m_operator_model, m_state, b_view, x_view);
    }

    void apply_impl(
            gko::LinOp const* alpha,
            gko::LinOp const* b,
            gko::LinOp const* beta,
            gko::LinOp* x) const override
    {
        auto const* alpha_dense = dynamic_cast<dense_type const*>(alpha);
        auto const* b_dense = dynamic_cast<dense_type const*>(b);
        auto const* beta_dense = dynamic_cast<dense_type const*>(beta);
        auto* x_dense = dynamic_cast<dense_type*>(x);
        if (alpha_dense == nullptr || b_dense == nullptr || beta_dense == nullptr
            || x_dense == nullptr) {
            throw std::invalid_argument(
                    "StateDependentMatrixFreeLinOp expects dense alpha, beta, input, and output");
        }
        auto alpha_view = gko::ext::kokkos::map_data<memory_space>(*alpha_dense);
        auto b_view = gko::ext::kokkos::map_data<memory_space>(*b_dense);
        auto beta_view = gko::ext::kokkos::map_data<memory_space>(*beta_dense);
        auto x_view = gko::ext::kokkos::map_data<memory_space>(*x_dense);
        if (x_view.extent(0) != m_advanced_applied.extent(0)
            || x_view.extent(1) != m_advanced_applied.extent(1)) {
            throw std::invalid_argument(
                    "StateDependentMatrixFreeLinOp received an unsupported dense shape");
        }
        auto const applied = m_advanced_applied;
        apply_jacobian(m_exec_space, *m_operator_model, m_state, b_view, applied);
        for_each_dense_entry(
                "similie_state_dependent_linop_advanced_apply",
                m_exec_space,
                x_view,
                KOKKOS_LAMBDA(std::size_t row, std::size_t column) {
                    x_view(row, column) = alpha_view(0, 0) * applied(row, column)
                                          + beta_view(0, 0) * x_view(row, column);
                });
    }
};

inline auto build_jacobi_preconditioner_factory(
        std::shared_ptr<gko::Executor const> const& gko_exec,
        StrongFormulationSolverSettings const& settings)
{
    return gko::preconditioner::Jacobi<double>::build()
            .with_max_block_size(settings.jacobi_max_block_size)
            .on(gko_exec);
}

inline KrylovMethod selected_krylov_method(
        StrongFormulationSolverSettings const& settings,
        bool nonsymmetric)
{
    char const* const value = std::getenv("SIMILIE_SOLVER");
    if (value && *value) {
        std::string_view const name(value);
        if (name == "cg")
            return KrylovMethod::Cg;
        if (name == "fcg")
            return KrylovMethod::Fcg;
        if (name == "gmres")
            return KrylovMethod::Gmres;
        if (name == "bicgstab")
            return KrylovMethod::Bicgstab;
        if (name == "gcr")
            return KrylovMethod::Gcr;
        if (name == "idr")
            return KrylovMethod::Idr;
        if (name == "minres")
            return KrylovMethod::Minres;
        throw std::invalid_argument("Unknown SIMILIE_SOLVER: " + std::string(name));
    }
    if (settings.krylov_method != KrylovMethod::Automatic)
        return settings.krylov_method;
    return nonsymmetric ? KrylovMethod::Gmres : KrylovMethod::Cg;
}

inline PreconditionerType selected_preconditioner(StrongFormulationSolverSettings const& settings)
{
    char const* const value = std::getenv("SIMILIE_PRECONDITIONER");
    if (value == nullptr || value[0] == '\0') {
        if (env_flag_enabled("SIMILIE_DISABLE_JACOBI_PRECONDITIONER")) {
            return PreconditionerType::Identity;
        }
        return settings.preconditioner;
    }
    return parse_preconditioner(value);
}

template <class OperatorModel, class State>
std::shared_ptr<gko::matrix::Csr<double, gko::int32>> build_solver_matrix(
        std::shared_ptr<gko::Executor const> const& gko_exec,
        OperatorModel const& model,
        State const& state,
        StrongFormulationSolverSettings const& settings)
{
    if constexpr (requires { model.assemble_diagonal(state); }) {
        if (settings.use_matrix_free
            && selected_preconditioner(settings) == PreconditionerType::Jacobi
            && settings.jacobi_max_block_size == 1
            && !env_flag_enabled("SIMILIE_MATRIX_DIAGNOSTICS")
            && !env_flag_enabled("SIMILIE_COMPARE_MATRIX_FREE_APPLY")) {
            auto const diagonal = model.assemble_diagonal(state);
            return csr_from_matrix_data(gko_exec, diagonal);
        }
    }
    if constexpr (OperatorModel::IS_LINEAR)
        return build_matrix(gko_exec, model);
    else
        return build_matrix(gko_exec, model, state);
}

inline std::shared_ptr<gko::LinOp const> build_identity_preconditioner(
        std::shared_ptr<gko::Executor const> const& gko_exec,
        gko::size_type size)
{
    return gko::matrix::Identity<double>::create(gko_exec, size);
}

inline std::shared_ptr<gko::LinOp const> build_preconditioner(
        std::shared_ptr<gko::Executor const> const& gko_exec,
        std::shared_ptr<gko::LinOp const> const& matrix,
        StrongFormulationSolverSettings const& settings)
{
    PreconditionerType const preconditioner = selected_preconditioner(settings);
    if (!env_flag_enabled("SIMILIE_SOLVER_QUIET"))
        std::cout << "SimiLie Ginkgo preconditioner: " << preconditioner_name(preconditioner)
                  << '\n';
    switch (preconditioner) {
    case PreconditionerType::Multigrid: {
        auto level = gko::multigrid::Pgm<double, gko::int32>::build().with_deterministic(true).on(
                gko_exec);
        // Fixed smoothing keeps this V-cycle a linear preconditioner.
        auto coarse = gko::solver::Ir<double>::build()
                              .with_solver(build_jacobi_preconditioner_factory(gko_exec, settings))
                              .with_relaxation_factor(settings.multigrid_relaxation_factor)
                              .with_default_initial_guess(gko::solver::initial_guess_mode::zero)
                              .with_criteria(gko::stop::Iteration::build().with_max_iters(20U))
                              .on(gko_exec);
        return gko::solver::Multigrid::build()
                .with_mg_level(std::move(level))
                .with_min_coarse_rows(32U)
                .with_max_levels(20U)
                .with_smoother_iters(2U)
                .with_smoother_relax(settings.multigrid_relaxation_factor)
                .with_post_uses_pre(true)
                .with_coarsest_solver(std::move(coarse))
                .with_default_initial_guess(gko::solver::initial_guess_mode::zero)
                .with_criteria(gko::stop::Iteration::build().with_max_iters(1U))
                .on(gko_exec)
                ->generate(matrix);
    }
    case PreconditionerType::Identity:
        return build_identity_preconditioner(gko_exec, matrix->get_size()[0]);
    case PreconditionerType::Jacobi: {
        auto preconditioner_factory = build_jacobi_preconditioner_factory(gko_exec, settings);
        return std::shared_ptr<gko::LinOp const>(
                preconditioner_factory->generate(matrix).release());
    }
    case PreconditionerType::SpdIsai: {
        auto preconditioner_factory
                = gko::preconditioner::SpdIsai<double, gko::int32>::build().on(gko_exec);
        return std::shared_ptr<gko::LinOp const>(
                preconditioner_factory->generate(matrix).release());
    }
    case PreconditionerType::GeneralIsai: {
        auto preconditioner_factory
                = gko::preconditioner::GeneralIsai<double, gko::int32>::build().on(gko_exec);
        return std::shared_ptr<gko::LinOp const>(
                preconditioner_factory->generate(matrix).release());
    }
    case PreconditionerType::SymmetricGaussSeidel: {
        auto preconditioner_factory = gko::preconditioner::GaussSeidel<double, gko::int32>::build()
                                              .with_symmetric(true)
                                              .on(gko_exec);
        return std::shared_ptr<gko::LinOp const>(
                preconditioner_factory->generate(matrix).release());
    }
    case PreconditionerType::Ssor: {
        auto preconditioner_factory = gko::preconditioner::Sor<double, gko::int32>::build()
                                              .with_symmetric(true)
                                              .with_relaxation_factor(env_double_or(
                                                      "SIMILIE_SOR_RELAXATION_FACTOR",
                                                      settings.sor_relaxation_factor))
                                              .on(gko_exec);
        return std::shared_ptr<gko::LinOp const>(
                preconditioner_factory->generate(matrix).release());
    }
    case PreconditionerType::ChebyshevJacobi: {
        auto jacobi_factory = build_jacobi_preconditioner_factory(gko_exec, settings);
        auto iterations_criterion = gko::stop::Iteration::build()
                                            .with_max_iters(settings.chebyshev_iterations)
                                            .on(gko_exec);
        auto preconditioner_factory
                = gko::solver::Chebyshev<double>::build()
                          .with_criteria(std::move(iterations_criterion))
                          .with_preconditioner(std::move(jacobi_factory))
                          .with_foci(settings.chebyshev_lower_bound, settings.chebyshev_upper_bound)
                          .with_default_initial_guess(gko::solver::initial_guess_mode::zero)
                          .on(gko_exec);
        return std::shared_ptr<gko::LinOp const>(
                preconditioner_factory->generate(matrix).release());
    }
    case PreconditionerType::IrJacobi: {
        auto jacobi_factory = build_jacobi_preconditioner_factory(gko_exec, settings);
        auto iterations_criterion
                = gko::stop::Iteration::build().with_max_iters(settings.ir_iterations).on(gko_exec);
        auto preconditioner_factory
                = gko::solver::Ir<double>::build()
                          .with_criteria(std::move(iterations_criterion))
                          .with_solver(std::move(jacobi_factory))
                          .with_relaxation_factor(settings.ir_relaxation_factor)
                          .with_default_initial_guess(gko::solver::initial_guess_mode::zero)
                          .on(gko_exec);
        return std::shared_ptr<gko::LinOp const>(
                preconditioner_factory->generate(matrix).release());
    }
    }
    throw std::runtime_error("unsupported strong-formulation preconditioner");
}

template <class ExecSpace, class OperatorModel, class RHSViewType, class SolutionViewType>
StrongFormulationSolverDiagnostics solve_linearized_system(
        ExecSpace const& exec_space,
        std::shared_ptr<gko::Executor const> const& gko_exec,
        OperatorModel const& operator_model,
        RHSViewType const& rhs,
        SolutionViewType const& solution,
        StrongFormulationSolverSettings const& settings,
        std::shared_ptr<gko::LinOp const> const& assembled_matrix,
        std::shared_ptr<gko::LinOp const> const& preconditioner)
{
    StrongFormulationSolverDiagnostics diagnostics;
    if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
        std::cout << "SimiLie linear solve stage: computing initial residual norm" << std::endl;
    }
    auto const initial_residual_start = std::chrono::steady_clock::now();
    if (!settings.use_initial_guess) {
        fill(exec_space, solution, 0.0);
    }
    diagnostics.rhs_norm_l2 = residual_norm_l2(exec_space, rhs);
    diagnostics.initial_residual_l2 = diagnostics.rhs_norm_l2;
    if (settings.use_initial_guess && diagnostics.rhs_norm_l2 != 0.0) {
        using memory_space = typename SolutionViewType::memory_space;
        Kokkos::View<double**, memory_space>
                residual("similie_initial_residual", rhs.extent(0), rhs.extent(1));
        if constexpr (std::is_base_of_v<gko::LinOp, OperatorModel>) {
            auto x = to_gko_dense(gko_exec, solution);
            auto applied = to_gko_dense(gko_exec, residual);
            assembled_matrix->apply(x.dense, applied.dense);
            gko_exec->synchronize();
            copy_back_from_gko_dense_bridge(residual, applied);
        } else {
            operator_model.apply(exec_space, solution, residual);
        }
        axpy_inplace(exec_space, residual, -1.0, rhs);
        diagnostics.initial_residual_l2 = residual_norm_l2(exec_space, residual);
    }
    auto const initial_residual_end = std::chrono::steady_clock::now();
    if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
        std::cout << "SimiLie linear solve stage: initial residual norm computed duration="
                  << std::chrono::duration<double>(initial_residual_end - initial_residual_start)
                             .count()
                  << std::endl;
    }
    diagnostics.final_residual_l2 = diagnostics.initial_residual_l2;
    diagnostics.final_relative_residual = diagnostics.initial_residual_l2 == 0.0 ? 0.0 : 1.0;
    if (diagnostics.rhs_norm_l2 == 0.0) {
        fill(exec_space, solution, 0.0);
        diagnostics.initial_residual_l2 = 0.0;
        return diagnostics;
    }
    bool const strict = env_flag_enabled("SIMILIE_REQUIRE_CONVERGENCE");
    if (strict
        && (!std::isfinite(diagnostics.rhs_norm_l2)
            || !std::isfinite(diagnostics.initial_residual_l2)))
        throw std::runtime_error("Nonfinite initial linear residual or right-hand side");
    if (diagnostics.initial_residual_l2 <= settings.relative_tolerance * diagnostics.rhs_norm_l2) {
        diagnostics.final_relative_residual
                = diagnostics.initial_residual_l2 / diagnostics.rhs_norm_l2;
        return diagnostics;
    }

    if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
        std::cout << "SimiLie linear solve stage: building solver factory" << std::endl;
    }
    auto const solver_factory_start = std::chrono::steady_clock::now();
    // Leave room for drift between the Krylov recurrence and the independently
    // evaluated residual. Acceptance still uses the configured tolerance.
    double const stopping_tolerance
            = strict ? 0.5 * settings.relative_tolerance : settings.relative_tolerance;
    std::shared_ptr<gko::stop::CriterionFactory const> residual_criterion
            = gko::stop::ResidualNorm<double>::build()
                      .with_reduction_factor(stopping_tolerance)
                      .with_baseline(gko::stop::mode::rhs_norm)
                      .on(gko_exec);
    auto iterations_criterion
            = gko::stop::Iteration::build().with_max_iters(settings.max_iterations).on(gko_exec);
    std::unique_ptr<gko::LinOpFactory> solver_factory;
    bool const nonsymmetric_operator = [&] {
        if constexpr (requires { operator_model.is_symmetric(); })
            return !operator_model.is_symmetric();
        if constexpr (requires { OperatorModel::IS_SYMMETRIC; }) {
            return !OperatorModel::IS_SYMMETRIC;
        }
        return std::is_base_of_v<gko::LinOp, OperatorModel>;
    }();
    KrylovMethod const method = selected_krylov_method(settings, nonsymmetric_operator);
    gko::size_type const gmres_krylov_dim = static_cast<gko::size_type>(
            std::
                    max(1,
                        env_int_or(
                                "SIMILIE_GMRES_KRYLOV_DIM",
                                settings.gmres_krylov_dim.value_or(
                                        nonsymmetric_operator ? 1500 : 100))));
    if (method == KrylovMethod::Minres) {
        solver_factory = gko::solver::Minres<double>::build()
                                 .with_generated_preconditioner(preconditioner)
                                 .with_criteria(
                                         std::move(residual_criterion),
                                         std::move(iterations_criterion))
                                 .on(gko_exec);
    } else if (method == KrylovMethod::Fcg) {
        solver_factory = gko::solver::Fcg<double>::build()
                                 .with_generated_preconditioner(preconditioner)
                                 .with_criteria(
                                         std::move(residual_criterion),
                                         std::move(iterations_criterion))
                                 .on(gko_exec);
    } else if (method == KrylovMethod::Gmres) {
        solver_factory = gko::solver::Gmres<double>::build()
                                 .with_generated_preconditioner(preconditioner)
                                 .with_criteria(
                                         std::move(residual_criterion),
                                         std::move(iterations_criterion))
                                 .with_krylov_dim(gmres_krylov_dim)
                                 .on(gko_exec);
    } else if (method == KrylovMethod::Bicgstab) {
        solver_factory = gko::solver::Bicgstab<double>::build()
                                 .with_generated_preconditioner(preconditioner)
                                 .with_criteria(
                                         std::move(residual_criterion),
                                         std::move(iterations_criterion))
                                 .on(gko_exec);
    } else if (method == KrylovMethod::Gcr) {
        solver_factory
                = gko::solver::Gcr<double>::build()
                          .with_generated_preconditioner(preconditioner)
                          .with_criteria(
                                  std::move(residual_criterion),
                                  std::move(iterations_criterion))
                          .with_krylov_dim(
                                  static_cast<gko::size_type>(
                                          std::max(1, env_int_or("SIMILIE_GCR_KRYLOV_DIM", 100))))
                          .on(gko_exec);
    } else if (method == KrylovMethod::Idr) {
        solver_factory
                = gko::solver::Idr<double>::build()
                          .with_generated_preconditioner(preconditioner)
                          .with_criteria(
                                  std::move(residual_criterion),
                                  std::move(iterations_criterion))
                          .with_subspace_dim(
                                  static_cast<gko::size_type>(
                                          std::max(1, env_int_or("SIMILIE_IDR_SUBSPACE_DIM", 8))))
                          .with_deterministic(true)
                          .on(gko_exec);
    } else {
        solver_factory = gko::solver::Cg<double>::build()
                                 .with_generated_preconditioner(preconditioner)
                                 .with_criteria(residual_criterion, std::move(iterations_criterion))
                                 .on(gko_exec);
    }
    auto const solver_factory_end = std::chrono::steady_clock::now();
    if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
        std::cout << "SimiLie linear solve stage: solver factory built duration="
                  << std::chrono::duration<double>(solver_factory_end - solver_factory_start)
                             .count()
                  << std::endl;
    }
    using MatrixFree = std::conditional_t<
            std::is_base_of_v<gko::LinOp, OperatorModel>,
            gko::LinOp,
            MatrixFreeLinOp<ExecSpace, OperatorModel>>;
    std::shared_ptr<MatrixFree const> matrix_free_system_matrix;
    std::shared_ptr<gko::LinOp const> system_matrix;
    if constexpr (std::is_base_of_v<gko::LinOp, OperatorModel>)
        system_matrix = assembled_matrix;
    else if (settings.use_matrix_free) {
        if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
            std::cout << "SimiLie linear solve stage: constructing matrix-free LinOp" << std::endl;
        }
        auto const matrix_free_linop_start = std::chrono::steady_clock::now();
        auto operator_model_ptr
                = std::shared_ptr<OperatorModel const>(&operator_model, [](OperatorModel const*) {
                  });
        matrix_free_system_matrix = std::make_shared<MatrixFreeLinOp<
                ExecSpace,
                OperatorModel>>(gko_exec, exec_space, std::move(operator_model_ptr));
        auto const matrix_free_linop_end = std::chrono::steady_clock::now();
        if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
            std::cout << "SimiLie linear solve stage: matrix-free LinOp constructed duration="
                      << std::chrono::duration<double>(
                                 matrix_free_linop_end - matrix_free_linop_start)
                                 .count()
                      << std::endl;
        }
        system_matrix = matrix_free_system_matrix;
    } else {
        system_matrix = assembled_matrix;
    }
    if (settings.use_matrix_free && matrix_free_system_matrix != nullptr
        && assembled_matrix != nullptr && env_flag_enabled("SIMILIE_COMPARE_MATRIX_FREE_APPLY")) {
        using memory_space = typename RHSViewType::memory_space;
        Kokkos::View<double**, memory_space> matrix_free_applied(
                "similie_compare_matrix_free_applied",
                rhs.extent(0),
                rhs.extent(1));
        Kokkos::View<double**, memory_space> assembled_applied(
                "similie_compare_assembled_applied",
                rhs.extent(0),
                rhs.extent(1));
        Kokkos::View<double**, memory_space>
                difference("similie_compare_apply_difference", rhs.extent(0), rhs.extent(1));
        auto probe_gko = to_gko_dense(gko_exec, rhs);
        auto matrix_free_applied_gko = to_gko_dense(gko_exec, matrix_free_applied);
        auto assembled_applied_gko = to_gko_dense(gko_exec, assembled_applied);
        matrix_free_system_matrix->apply(probe_gko.dense, matrix_free_applied_gko.dense);
        assembled_matrix->apply(probe_gko.dense, assembled_applied_gko.dense);
        gko_exec->synchronize();
        copy_back_from_gko_dense_bridge(matrix_free_applied, matrix_free_applied_gko);
        copy_back_from_gko_dense_bridge(assembled_applied, assembled_applied_gko);
        copy(exec_space, difference, matrix_free_applied);
        axpy_inplace(exec_space, difference, -1.0, assembled_applied);
        double const difference_norm = residual_norm_l2(exec_space, difference);
        double const assembled_norm = residual_norm_l2(exec_space, assembled_applied);
        std::cout << "SimiLie matrix-free apply comparison: difference_l2=" << difference_norm
                  << " assembled_l2=" << assembled_norm << " relative_difference="
                  << (assembled_norm == 0.0 ? 0.0 : difference_norm / assembled_norm) << '\n';
        if (rhs.extent(1) == 1 && rhs.extent(0) % 3 == 0) {
            auto const difference_host
                    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), difference);
            auto const assembled_host
                    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), assembled_applied);
            std::array<double, 3> component_difference_norms {};
            std::array<double, 3> component_assembled_norms {};
            for (std::size_t row = 0; row < rhs.extent(0); ++row) {
                std::size_t const component = row % 3;
                component_difference_norms[component]
                        += difference_host(row, 0) * difference_host(row, 0);
                component_assembled_norms[component]
                        += assembled_host(row, 0) * assembled_host(row, 0);
            }
            std::cout << "SimiLie matrix-free apply component comparison:";
            for (std::size_t component = 0; component < 3; ++component) {
                double const component_difference
                        = std::sqrt(component_difference_norms[component]);
                double const component_assembled = std::sqrt(component_assembled_norms[component]);
                std::cout << " component" << component << "_difference_l2=" << component_difference
                          << " component" << component << "_relative_difference="
                          << (component_assembled == 0.0
                                      ? 0.0
                                      : component_difference / component_assembled);
            }
            std::cout << '\n';
        }
    }
    if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
        std::cout << "SimiLie linear solve stage: generating solver" << std::endl;
    }
    auto const solver_generate_start = std::chrono::steady_clock::now();
    auto solver = solver_factory->generate(system_matrix);
    auto const solver_generate_end = std::chrono::steady_clock::now();
    if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
        std::cout << "SimiLie linear solve stage: solver generated duration="
                  << std::chrono::duration<double>(solver_generate_end - solver_generate_start)
                             .count()
                  << std::endl;
    }
    auto convergence_logger = std::shared_ptr<gko::log::Convergence<double>>(
            gko::log::Convergence<double>::create().release());
    solver->add_logger(convergence_logger);
    std::shared_ptr<SolverProgressLogger> progress_logger;
    if (unsigned int const progress_stride = solver_progress_stride(); progress_stride != 0U) {
        progress_logger = std::make_shared<SolverProgressLogger>(
                gko_exec->get_master(),
                diagnostics.initial_residual_l2,
                progress_stride);
        solver->add_logger(progress_logger);
    }

    auto rhs_gko = to_gko_dense(gko_exec, rhs);
    auto solution_gko = to_gko_dense(gko_exec, solution);
    auto const optimization_start = std::chrono::steady_clock::now();
    if (env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
        std::cout << "SimiLie linear solve stage: applying solver" << std::endl;
    }
    solver->apply(rhs_gko.dense, solution_gko.dense);
    gko_exec->synchronize();
    copy_back_from_gko_dense_bridge(solution, solution_gko);
    auto const optimization_end = std::chrono::steady_clock::now();
    diagnostics.duration
            = std::chrono::duration<double>(optimization_end - optimization_start).count();
    if constexpr (!std::is_base_of_v<gko::LinOp, OperatorModel>)
        if (matrix_free_system_matrix != nullptr)
            matrix_free_system_matrix->log_timing();
    if (progress_logger != nullptr) {
        solver->remove_logger(progress_logger);
    }
    solver->remove_logger(convergence_logger);
    diagnostics.iterations = static_cast<unsigned int>(convergence_logger->get_num_iterations());
    diagnostics.converged = convergence_logger->has_converged();
    auto residual_norm_dense = dynamic_cast<gko::matrix::Dense<double> const*>(
            convergence_logger->get_residual_norm());
    bool const log_true_residual = env_flag_enabled("SIMILIE_TRUE_RESIDUAL_DIAGNOSTICS");
    bool const check_final_residual = strict || log_true_residual || method == KrylovMethod::Minres
                                      || method == KrylovMethod::Bicgstab
                                      || method == KrylovMethod::Gcr || method == KrylovMethod::Idr;
    if (residual_norm_dense != nullptr && !check_final_residual) {
        auto host_dense = gko::matrix::Dense<
                double>::create(gko_exec->get_master(), residual_norm_dense->get_size());
        residual_norm_dense->convert_to(host_dense.get());
        diagnostics.final_residual_l2 = host_dense->at(0, 0);
    } else {
        // MINRES can leave an earlier explicit norm in the logger while
        // updating an implicit norm; BiCGStab can finish in a half-iteration.
        // Check b-Ax instead of accepting a stale logged norm in these methods.
        using memory_space = typename SolutionViewType::memory_space;
        Kokkos::View<double**, memory_space>
                residual("similie_final_residual", rhs.extent(0), rhs.extent(1));
        auto residual_gko = to_gko_dense(gko_exec, residual);
        auto true_residual = [&] {
            system_matrix->apply(solution_gko.dense, residual_gko.dense);
            gko_exec->synchronize();
            copy_back_from_gko_dense_bridge(residual, residual_gko);
            axpy_inplace(exec_space, residual, -1.0, rhs);
            return residual_norm_l2(exec_space, residual);
        };
        diagnostics.final_residual_l2 = true_residual();
        // CG's recursive residual can drift away from b-Ax on ill-conditioned
        // systems. Restart once from x to rebuild it, keeping the original
        // operator, preconditioner, RHS normalization and iteration budget.
        if (strict && method == KrylovMethod::Cg && diagnostics.converged
            && diagnostics.iterations < settings.max_iterations
            && std::isfinite(diagnostics.final_residual_l2)
            && diagnostics.final_residual_l2
                       > settings.relative_tolerance * diagnostics.rhs_norm_l2) {
            auto const start = std::chrono::steady_clock::now();
            auto remaining
                    = gko::stop::Iteration::build()
                              .with_max_iters(settings.max_iterations - diagnostics.iterations)
                              .on(gko_exec);
            solver = gko::solver::Cg<double>::build()
                             .with_generated_preconditioner(preconditioner)
                             .with_criteria(residual_criterion, std::move(remaining))
                             .on(gko_exec)
                             ->generate(system_matrix);
            auto const restart_log = std::shared_ptr<gko::log::Convergence<double>>(
                    gko::log::Convergence<double>::create().release());
            solver->add_logger(restart_log);
            solver->apply(rhs_gko.dense, solution_gko.dense);
            gko_exec->synchronize();
            copy_back_from_gko_dense_bridge(solution, solution_gko);
            diagnostics.duration
                    += std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                               .count();
            diagnostics.iterations += static_cast<unsigned int>(restart_log->get_num_iterations());
            diagnostics.converged = restart_log->has_converged();
            diagnostics.final_residual_l2 = true_residual();
        }
    }
    diagnostics.final_relative_residual
            = diagnostics.rhs_norm_l2 == 0.0
                      ? 0.0
                      : diagnostics.final_residual_l2 / diagnostics.rhs_norm_l2;
    if (log_true_residual)
        std::cout << "SimiLie true residual diagnostics: residual_l2="
                  << diagnostics.final_residual_l2
                  << " relative_residual=" << diagnostics.final_relative_residual << '\n';
    if (strict)
        require_convergence(diagnostics, settings.relative_tolerance, "linear");
    return diagnostics;
}

} // namespace detail

/** Solve independent loads with one native sparse matrix and preconditioner.
 * \important This operator and documentation is fully AI-generated.
 * An already assembled matrix uses Ginkgo's own application in every solve.
 * Matrix-free evaluation remains available to ordinary operator models.
 */
template <class ExecSpace, class RHSView, class SolutionView>
std::vector<StrongFormulationSolverDiagnostics> minimize_strong_formulation_residual(
        ExecSpace const& exec,
        std::shared_ptr<gko::matrix::Csr<double, gko::int32>> const& matrix,
        std::vector<RHSView> const& rhs,
        std::vector<SolutionView> const& solutions,
        StrongFormulationSolverSettings settings = {})
{
    if (!matrix || rhs.empty() || rhs.size() != solutions.size())
        throw std::invalid_argument("invalid assembled linear system batch");
    auto const executor = matrix->get_executor();
    if (detail::env_flag_enabled("SIMILIE_MATRIX_DIAGNOSTICS")) {
        gko::matrix_data<double, gko::int32> data;
        matrix->write(data);
        detail::log_matrix_diagnostics(data);
    }
    auto const preconditioner = detail::build_preconditioner(executor, matrix, settings);
    settings.use_matrix_free = false;
    if (!detail::env_flag_enabled("SIMILIE_SOLVER_QUIET"))
        std::cout << "SimiLie linear system mode: assembled tensor stencils" << '\n';
    std::vector<StrongFormulationSolverDiagnostics> diagnostics;
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        if (rhs[i].extent(0) != matrix->get_size()[0] || rhs[i].extent(1) != 1
            || solutions[i].extent(0) != rhs[i].extent(0) || solutions[i].extent(1) != 1)
            throw std::invalid_argument("assembled linear system shape mismatch");
        diagnostics.push_back(
                detail::solve_linearized_system(
                        exec,
                        executor,
                        *matrix,
                        rhs[i],
                        solutions[i],
                        settings,
                        matrix,
                        preconditioner));
        if (!std::isfinite(diagnostics.back().final_relative_residual)
            || diagnostics.back().final_relative_residual > settings.relative_tolerance * 10.0)
            throw std::runtime_error("assembled linear solve did not converge");
    }
    return diagnostics;
}

template <class ExecSpace, class OperatorModel, class RHSViewType, class SolutionViewType>
StrongFormulationSolverDiagnostics minimize_strong_formulation_residual(
        ExecSpace const& exec_space,
        OperatorModel const& operator_model,
        RHSViewType const& rhs,
        SolutionViewType const& solution,
        StrongFormulationSolverSettings settings = {})
{
    StrongFormulationSolverDiagnostics diagnostics;

    if (!settings.use_initial_guess || !OperatorModel::IS_LINEAR) {
        detail::fill(exec_space, solution, 0.0);
    }
    auto const gko_exec = settings.generated_preconditioner
                                  ? settings.generated_preconditioner->get_executor()
                                  : gko::ext::kokkos::create_executor(exec_space);
    if constexpr (OperatorModel::IS_LINEAR) {
        if (!detail::env_flag_enabled("SIMILIE_SOLVER_QUIET"))
            std::cout << "SimiLie linear system mode: "
                      << (settings.use_matrix_free ? "matrix-free" : "assembled") << '\n';
        diagnostics.initial_residual_l2 = detail::residual_norm_l2(exec_space, rhs);
        diagnostics.final_residual_l2 = diagnostics.initial_residual_l2;
        diagnostics.final_relative_residual = diagnostics.initial_residual_l2 == 0.0 ? 0.0 : 1.0;
        if (diagnostics.initial_residual_l2 == 0.0) {
            detail::fill(exec_space, solution, 0.0);
            return diagnostics;
        }
        auto const matrix_build_start = std::chrono::steady_clock::now();
        std::shared_ptr<gko::matrix::Csr<double, gko::int32>> matrix;
        auto const matrix_build_end = std::chrono::steady_clock::now();
        std::shared_ptr<gko::LinOp const> preconditioner;
        PreconditionerType const preconditioner_type = detail::selected_preconditioner(settings);
        if (settings.generated_preconditioner) {
            preconditioner = settings.generated_preconditioner;
            if (!settings.use_matrix_free)
                matrix = detail::build_matrix(gko_exec, operator_model);
        } else if (
                settings.use_matrix_free && preconditioner_type == PreconditionerType::Identity) {
            if (!detail::env_flag_enabled("SIMILIE_SOLVER_QUIET"))
                std::cout << "SimiLie Ginkgo preconditioner: "
                          << preconditioner_name(preconditioner_type) << '\n';
            preconditioner = detail::build_identity_preconditioner(gko_exec, operator_model.size());
        } else {
            matrix = detail::build_solver_matrix(gko_exec, operator_model, solution, settings);
            auto const actual_matrix_build_end = std::chrono::steady_clock::now();
            preconditioner = detail::build_preconditioner(
                    gko_exec,
                    std::static_pointer_cast<gko::LinOp const>(matrix),
                    settings);
            if (detail::env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
                std::cout << "SimiLie linear setup timing: matrix_build_duration="
                          << std::chrono::duration<double>(
                                     actual_matrix_build_end - matrix_build_start)
                                     .count()
                          << " preconditioner_build_duration="
                          << std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - actual_matrix_build_end)
                                     .count()
                          << '\n';
            }
            return detail::solve_linearized_system(
                    exec_space,
                    gko_exec,
                    operator_model,
                    rhs,
                    solution,
                    settings,
                    std::static_pointer_cast<gko::LinOp const>(matrix),
                    preconditioner);
        }
        auto const preconditioner_build_end = std::chrono::steady_clock::now();
        if (detail::env_flag_enabled("SIMILIE_SOLVER_TIMING")) {
            std::cout << "SimiLie linear setup timing: matrix_build_duration="
                      << std::chrono::duration<double>(matrix_build_end - matrix_build_start)
                                 .count()
                      << " preconditioner_build_duration="
                      << std::chrono::duration<double>(preconditioner_build_end - matrix_build_end)
                                 .count()
                      << '\n';
        }
        return detail::solve_linearized_system(
                exec_space,
                gko_exec,
                operator_model,
                rhs,
                solution,
                settings,
                std::static_pointer_cast<gko::LinOp const>(matrix),
                preconditioner);
    } else {
        using memory_space = typename SolutionViewType::memory_space;
        Kokkos::View<double**, memory_space>
                residual("similie_nonlinear_residual", rhs.extent(0), rhs.extent(1));
        Kokkos::View<double**, memory_space>
                operator_value("similie_nonlinear_operator_value", rhs.extent(0), rhs.extent(1));
        Kokkos::View<double**, memory_space>
                correction_rhs("similie_nonlinear_correction_rhs", rhs.extent(0), rhs.extent(1));
        Kokkos::View<double**, memory_space>
                delta("similie_nonlinear_delta", rhs.extent(0), rhs.extent(1));
        Kokkos::View<double**, memory_space> candidate_solution(
                "similie_nonlinear_candidate_solution",
                rhs.extent(0),
                rhs.extent(1));
        Kokkos::View<double**, memory_space> candidate_residual(
                "similie_nonlinear_candidate_residual",
                rhs.extent(0),
                rhs.extent(1));
        Kokkos::View<double**, memory_space> candidate_operator_value(
                "similie_nonlinear_candidate_operator_value",
                rhs.extent(0),
                rhs.extent(1));
        auto const optimization_start = std::chrono::steady_clock::now();
        diagnostics.converged = false;

        operator_model.apply(exec_space, solution, operator_value);
        detail::copy(exec_space, residual, rhs);
        detail::axpy_inplace(exec_space, residual, -1.0, operator_value);
        diagnostics.initial_residual_l2 = detail::residual_norm_l2(exec_space, residual);
        diagnostics.final_residual_l2 = diagnostics.initial_residual_l2;
        diagnostics.final_relative_residual = diagnostics.initial_residual_l2 == 0.0 ? 0.0 : 1.0;
        if (diagnostics.initial_residual_l2 == 0.0) {
            diagnostics.converged = true;
            return diagnostics;
        }

        constexpr unsigned int NONLINEAR_MAX_ITERS = 30U;
        for (unsigned int iteration = 0; iteration < NONLINEAR_MAX_ITERS; ++iteration) {
            diagnostics.final_residual_l2 = detail::residual_norm_l2(exec_space, residual);
            diagnostics.final_relative_residual
                    = diagnostics.initial_residual_l2 == 0.0
                              ? 0.0
                              : diagnostics.final_residual_l2 / diagnostics.initial_residual_l2;
            detail::log_nonlinear_progress(iteration, diagnostics);
            if (!std::isfinite(diagnostics.final_residual_l2)) {
                break;
            }
            if (diagnostics.final_relative_residual <= settings.relative_tolerance) {
                diagnostics.converged = true;
                break;
            }

            auto matrix = detail::build_solver_matrix(gko_exec, operator_model, solution, settings);
            auto preconditioner = detail::build_preconditioner(
                    gko_exec,
                    std::static_pointer_cast<gko::LinOp const>(matrix),
                    settings);

            detail::copy(exec_space, correction_rhs, residual);
            StrongFormulationSolverSettings correction_settings = settings;
            correction_settings.use_initial_guess = false;
            // Inexact Newton: bound the linear residual relative to the current
            // nonlinear residual. Tighten the bound as the outer solve converges.
            correction_settings.relative_tolerance = std::
                    max(settings.relative_tolerance,
                        std::min(settings.max_newton_forcing, diagnostics.final_relative_residual));
            if (settings.use_matrix_free) {
                auto operator_model_ptr = std::shared_ptr<
                        OperatorModel const>(&operator_model, [](OperatorModel const*) {});
                auto system_matrix = std::make_shared<detail::StateDependentMatrixFreeLinOp<
                        ExecSpace,
                        OperatorModel,
                        SolutionViewType>>(gko_exec, exec_space, operator_model_ptr, solution);
                auto const inner = detail::solve_linearized_system(
                        exec_space,
                        gko_exec,
                        *system_matrix,
                        correction_rhs,
                        delta,
                        correction_settings,
                        system_matrix,
                        preconditioner);
                diagnostics.iterations += inner.iterations;
            } else {
                auto inner = detail::solve_linearized_system(
                        exec_space,
                        gko_exec,
                        operator_model,
                        correction_rhs,
                        delta,
                        correction_settings,
                        std::static_pointer_cast<gko::LinOp const>(matrix),
                        preconditioner);
                diagnostics.iterations += inner.iterations;
            }
            double const current_residual_l2 = detail::residual_norm_l2(exec_space, residual);
            if (!std::isfinite(detail::residual_norm_l2(exec_space, delta))) {
                break;
            }
            double alpha = 1.0;
            double best_alpha = 0.0;
            double best_residual_l2 = std::numeric_limits<double>::infinity();
            unsigned int const max_line_search_steps = static_cast<unsigned int>(
                    std::max(1, detail::env_int_or("SIMILIE_NONLINEAR_LINE_SEARCH_STEPS", 8)));
            double const line_search_reduction = std::
                    clamp(detail::env_double_or("SIMILIE_NONLINEAR_LINE_SEARCH_REDUCTION", 0.5),
                          1.0e-3,
                          0.99);
            for (unsigned int line_search_step = 0; line_search_step < max_line_search_steps;
                 ++line_search_step) {
                detail::copy(exec_space, candidate_solution, solution);
                detail::axpy_inplace(exec_space, candidate_solution, alpha, delta);
                operator_model.apply(exec_space, candidate_solution, candidate_operator_value);
                detail::copy(exec_space, candidate_residual, rhs);
                detail::axpy_inplace(
                        exec_space,
                        candidate_residual,
                        -1.0,
                        candidate_operator_value);
                double const candidate_residual_l2
                        = detail::residual_norm_l2(exec_space, candidate_residual);
                if (candidate_residual_l2 < best_residual_l2) {
                    best_alpha = alpha;
                    best_residual_l2 = candidate_residual_l2;
                }
                if (candidate_residual_l2 < current_residual_l2) {
                    break;
                }
                alpha *= line_search_reduction;
            }
            // Keep the last valid iterate when no finite, improving step exists.
            // In particular, a zero step cannot neutralize a NaN correction.
            if (!std::isfinite(best_residual_l2) || best_residual_l2 >= current_residual_l2) {
                break;
            }
            if (best_alpha != alpha) {
                alpha = best_alpha;
                detail::copy(exec_space, candidate_solution, solution);
                detail::axpy_inplace(exec_space, candidate_solution, alpha, delta);
                operator_model.apply(exec_space, candidate_solution, candidate_operator_value);
                detail::copy(exec_space, candidate_residual, rhs);
                detail::axpy_inplace(
                        exec_space,
                        candidate_residual,
                        -1.0,
                        candidate_operator_value);
                best_residual_l2 = detail::residual_norm_l2(exec_space, candidate_residual);
            }
            if (detail::solver_progress_enabled()) {
                std::cout << "SimiLie nonlinear line search: iteration=" << iteration
                          << " alpha=" << alpha << " residual_l2=" << best_residual_l2
                          << " previous_residual_l2=" << current_residual_l2 << std::endl;
            }
            detail::copy(exec_space, solution, candidate_solution);
            detail::copy(exec_space, operator_value, candidate_operator_value);
            detail::copy(exec_space, residual, candidate_residual);
        }
        auto const optimization_end = std::chrono::steady_clock::now();
        diagnostics.duration
                = std::chrono::duration<double>(optimization_end - optimization_start).count();
        diagnostics.final_residual_l2 = detail::residual_norm_l2(exec_space, residual);
        diagnostics.final_relative_residual
                = diagnostics.initial_residual_l2 == 0.0
                          ? 0.0
                          : diagnostics.final_residual_l2 / diagnostics.initial_residual_l2;
        // The last permitted Newton update may itself reach the tolerance.
        diagnostics.converged
                = std::isfinite(diagnostics.final_relative_residual)
                  && diagnostics.final_relative_residual <= settings.relative_tolerance;
        if (detail::env_flag_enabled("SIMILIE_REQUIRE_CONVERGENCE"))
            detail::require_convergence(diagnostics, settings.relative_tolerance, "nonlinear");
        return diagnostics;
    }
}

} // namespace similie::solvers
