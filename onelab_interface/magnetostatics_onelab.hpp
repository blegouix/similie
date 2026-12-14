// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <ginkgo/core/base/matrix_data.hpp>
#include <similie/exterior/coboundary/coboundary.hpp>
#include <similie/exterior/coboundary/structured_coboundary.hpp>
#include <similie/exterior/codifferential/codifferential.hpp>
#include <similie/exterior/continuous_hodge_star/continuous_hodge_star.hpp>
#include <similie/exterior/discrete_hodge_star/lumped_hodge.hpp>
#include <similie/exterior/discrete_hodge_star/quadrature_hodge.hpp>
#include <similie/exterior/formulation.hpp>
#include <similie/exterior/integration/dual_flux.hpp>
#include <similie/exterior/integration/integration.hpp>
#include <similie/exterior/reduction_and_reconstruction/patch_gradient.hpp>
#include <similie/exterior/reduction_and_reconstruction/reduction_and_reconstruction.hpp>
#include <similie/exterior/reduction_and_reconstruction/structured_form.hpp>
#include <similie/exterior/reduction_and_reconstruction/vertex_reconstructed_derivative.hpp>
#include <similie/exterior/staged_operator/quadrature_stencil.hpp>
#include <similie/feec/galerkin.hpp>
#include <similie/misc/macros.hpp>
#include <similie/physics/hamilton_equations.hpp>
#include <similie/physics/magnetostatics/linear_magnetostatics.hpp>
#include <similie/physics/magnetostatics/magnetic_form_response.hpp>
#include <similie/physics/magnetostatics/magnetostatics_quantities.hpp>
#include <similie/physics/magnetostatics/nonlinear_magnetostatics.hpp>
#include <similie/physics/magnetostatics/rounded_winding.hpp>
#include <similie/solvers/minimize_strong_formulation_residual.hpp>

#include <Kokkos_Core.hpp>

#include "gmsh_structured_grid.hpp"

namespace similie::onelab_interface::magnetostatics_onelab {

struct Inputs
{
    sil::exterior::Formulation formulation = sil::exterior::Formulation::StrongFormulation;
    sil::basis_function::Reconstruction reconstruction
            = sil::basis_function::Reconstruction::Lagrange1;
    std::array<std::optional<sil::basis_function::Reconstruction>, 3> reconstruction_axes {};
    int quadrature_points = 0;
    double current_density_magnitude_x = 0.0;
    double current_density_magnitude_z = 0.0;
    double num_turns = 1.0;
    double core_mu = 0.0;
    double mu0 = 0.0;
    double length_z = 1.0;
    std::vector<int> positive_electrical_conductor_tags;
    std::vector<int> negative_electrical_conductor_tags;
    std::vector<int> positive_electrical_conductor_x_tags;
    std::vector<int> negative_electrical_conductor_x_tags;
    std::vector<int> magnetic_material_tags;
    std::vector<int> diagnostic_region_tags;
    bool use_nonlinear_magnetic_material = false;
    std::string nonlinear_bh_curve = "EIcore";
    std::vector<double> nonlinear_b_samples;
    std::vector<double> nonlinear_h_samples;
};

struct Result
{
    std::string topology;
    std::size_t node_count = 0;
    std::array<std::size_t, 3> mesh_dimensions {0, 0, 0};
    std::size_t num_cells = 0;
    std::size_t num_air_cells = 0;
    std::size_t num_core_cells = 0;
    std::size_t num_coil_cells = 0;
    std::size_t num_diagnostic_faces = 0;
    std::size_t num_current_cells = 0;
    double max_abs_potential = 0.0;
    double max_abs_induction = 0.0;
    double max_abs_field = 0.0;
    double diagnostic_surface_measure = 0.0;
    double diagnostic_traction_magnitude_integral = 0.0;
    double diagnostic_flux_integral = 0.0;
    double diagnostic_current_integral = 0.0;
    double induction_field_integral = 0.;
    double potential_current_integral = 0.;

    double inductance(double turns) const
    {
        if (diagnostic_current_integral == 0.)
            return 0.;
        double const terminal_current = diagnostic_current_integral / turns;
        return (mesh_dimensions[2] > 1 ? induction_field_integral : potential_current_integral)
               / (terminal_current * terminal_current);
    }
    std::array<double, 3> diagnostic_traction_integral {0.0, 0.0, 0.0};
    solvers::StrongFormulationSolverDiagnostics solver_diagnostics;
};

template <class Problem, class ProblemParameterName, class PublishString, class PublishNumber>
void synchronize_controls(
        Problem const& problem,
        ProblemParameterName&& problem_parameter_name,
        PublishString&& publish_or_sync_string,
        PublishNumber&& publish_or_sync_number)
{
    publish_or_sync_string(
            problem_parameter_name("2LinearMagnetostatics", "0Preprocess"),
            "Preprocess",
            "Linear magnetostatics preprocessing strategy selected in the .silpro file.",
            problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                    .name,
            true);
    publish_or_sync_string(
            problem_parameter_name("2LinearMagnetostatics", "1PostProcess"),
            "PostProcess",
            "Linear magnetostatics postprocess strategy selected in the .silpro file.",
            problem.force_density_diagnostics_postprocess.name,
            true);
}

template <class Problem, class ReadNumberParameter, class ReadRequiredIntegerParameter>
Inputs read_inputs(
        Problem const& problem,
        ReadNumberParameter&& read_number_parameter,
        ReadRequiredIntegerParameter&& read_required_integer_parameter)
{
    auto const& preprocess
            = problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess;
    double const current_density_magnitude_z = read_number_parameter(
            problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                    .current_density_z_parameter,
            std::nullopt,
            std::numeric_limits<double>::quiet_NaN());
    double const current_density_magnitude_x
            = preprocess.current_density_x_parameter.empty()
                      ? 0.0
                      : read_number_parameter(
                                preprocess.current_density_x_parameter,
                                std::nullopt,
                                0.0);
    double const core_mu = read_number_parameter(
            problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                    .magnetic_permeability_parameter,
            std::nullopt,
            std::numeric_limits<double>::quiet_NaN());
    double const num_turns = read_number_parameter(
            "Input/4Coil Parameters/1Number of turns",
            std::nullopt,
            std::numeric_limits<double>::quiet_NaN());
    double const length_z = read_number_parameter(
            "Input/10Geometric dimensions/00Length along z-axis [m]",
            std::nullopt,
            1.0);
    double const mu0 = 4.e-7 * std::numbers::pi_v<double>;

    if (!(current_density_magnitude_z > 0.0)) {
        throw std::runtime_error(
                "missing or invalid 'Input/90SimiLie/0Coil current density magnitude z [A/m^2]' "
                "ONELAB parameter");
    }
    if (!(num_turns > 0.0)) {
        throw std::runtime_error(
                "missing or invalid 'Input/4Coil Parameters/1Number of turns' ONELAB parameter");
    }
    if (!problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                 .use_nonlinear_magnetic_material
        && !(core_mu > 0.0)) {
        throw std::runtime_error(
                "missing or invalid 'Input/90SimiLie/1Core magnetic permeability [H/m]' ONELAB "
                "parameter");
    }

    Inputs inputs;
    inputs.current_density_magnitude_x = current_density_magnitude_x;
    inputs.current_density_magnitude_z = current_density_magnitude_z;
    inputs.num_turns = num_turns;
    inputs.core_mu = core_mu > 0.0 ? core_mu : mu0;
    inputs.mu0 = mu0;
    inputs.length_z = length_z > 0.0 ? length_z : 1.0;
    inputs.use_nonlinear_magnetic_material
            = problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                      .use_nonlinear_magnetic_material;
    inputs.nonlinear_bh_curve
            = problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                      .nonlinear_bh_curve;
    for (std::string const& parameter_name :
         problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                 .positive_electrical_conductor_tags) {
        inputs.positive_electrical_conductor_tags.push_back(
                read_required_integer_parameter(parameter_name));
    }
    for (std::string const& parameter_name :
         problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                 .negative_electrical_conductor_tags) {
        inputs.negative_electrical_conductor_tags.push_back(
                read_required_integer_parameter(parameter_name));
    }
    for (std::string const& parameter_name :
         problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                 .positive_electrical_conductor_x_tags) {
        inputs.positive_electrical_conductor_x_tags.push_back(
                read_required_integer_parameter(parameter_name));
    }
    for (std::string const& parameter_name :
         problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                 .negative_electrical_conductor_x_tags) {
        inputs.negative_electrical_conductor_x_tags.push_back(
                read_required_integer_parameter(parameter_name));
    }
    for (std::string const& parameter_name :
         problem.single_electrical_conductor_material_with_single_linear_magnetic_material_preprocess
                 .magnetic_material_tags) {
        inputs.magnetic_material_tags.push_back(read_required_integer_parameter(parameter_name));
    }
    for (std::string const& parameter_name :
         problem.force_density_diagnostics_postprocess.diagnostic_region_tags) {
        inputs.diagnostic_region_tags.push_back(read_required_integer_parameter(parameter_name));
    }
    return inputs;
}

template <class PublishOutputString, class PublishOutputNumber, class PublishStatus>
void publish_outputs(
        std::filesystem::path const& mesh_file,
        Inputs const& inputs,
        solvers::StrongFormulationSolverSettings const& solver_settings,
        Result const& result,
        PublishOutputString&& publish_output_string,
        PublishOutputNumber&& publish_output_number,
        PublishStatus&& publish_status)
{
    publish_output_string(
            "Mesh file",
            mesh_file.string(),
            "Mesh file",
            "Mesh file exported by Gmsh for the linear magnetostatics interface.",
            "file");
    publish_output_number(
            "Coil current density magnitude [A/m^2]",
            inputs.current_density_magnitude_z,
            "Coil current density magnitude [A/m^2]",
            "Current density magnitude read from the ONELAB model inputs.");
    publish_output_number(
            "Coil end-turn current density magnitude x [A/m^2]",
            inputs.current_density_magnitude_x,
            "Coil end-turn current density magnitude x [A/m^2]",
            "X-directed current density magnitude read from the ONELAB model inputs.");
    publish_output_number(
            "Number of turns",
            inputs.num_turns,
            "Number of turns",
            "Number of conductor turns used by the homogenized winding source.");
    publish_output_number(
            "Air permeability [H/m]",
            inputs.mu0,
            "Air permeability [H/m]",
            "Magnetic permeability used in air and coil cells.");
    publish_output_number(
            "Core permeability [H/m]",
            inputs.core_mu,
            "Core permeability [H/m]",
            inputs.use_nonlinear_magnetic_material ? "Reference linear permeability used outside "
                                                     "the nonlinear constitutive update."
                                                   : "Magnetic permeability read from the ONELAB "
                                                     "model inputs and used in core cells.");
    publish_output_string(
            "Core constitutive law",
            inputs.use_nonlinear_magnetic_material ? inputs.nonlinear_bh_curve
                                                   : "LinearPermeability",
            "Core constitutive law",
            "Core constitutive law selected for the magnetostatics solve.",
            "generic");
    publish_output_number(
            "Number of air cells",
            static_cast<double>(result.num_air_cells),
            "Number of air cells",
            "Number of " + result.topology + " cells tagged as air.");
    publish_output_number(
            "Number of core cells",
            static_cast<double>(result.num_core_cells),
            "Number of core cells",
            "Number of " + result.topology + " cells tagged as linear magnetic material.");
    publish_output_number(
            "Number of coil cells",
            static_cast<double>(result.num_coil_cells),
            "Number of coil cells",
            "Number of " + result.topology + " cells tagged as conductor.");
    publish_output_number(
            "Solver iterations",
            static_cast<double>(result.solver_diagnostics.iterations),
            "Solver iterations",
            "Number of Krylov iterations performed by the stationary solver.");
    publish_output_string(
            "Solver backend",
            solver_settings.use_matrix_free ? "matrix-free" : "assembled-matrix",
            "Solver backend",
            "Backend used by the stationary solver.",
            "generic");
    publish_output_number(
            "Solver converged",
            result.solver_diagnostics.converged ? 1.0 : 0.0,
            "Solver converged",
            "Equals 1 when the stationary solver met its relative-residual "
            "target, 0 otherwise.");
    publish_output_number(
            "Final residual L2",
            result.solver_diagnostics.final_residual_l2,
            "Final residual L2",
            "Final L2 norm of the discrete residual returned by the stationary solver.");
    publish_output_number(
            "Final relative residual",
            result.solver_diagnostics.final_relative_residual,
            "Final relative residual",
            "Final residual divided by the initial residual, as returned by the stationary "
            "solver.");
    publish_output_number(
            "Solver duration [s]",
            result.solver_diagnostics.duration,
            "Solver duration [s]",
            "Wall-clock time spent inside the iterative solver, excluding matrix and "
            "preconditioner assembly.");
    publish_output_number(
            "Maximum magnetic vector potential [SI]",
            result.max_abs_potential,
            "Maximum magnetic vector potential [SI]",
            "Maximum absolute value of the computed magnetic vector potential.");
    publish_output_number(
            "Maximum magnetic induction [T]",
            result.max_abs_induction,
            "Maximum magnetic induction [T]",
            "Maximum absolute value of the computed magnetic induction.");
    publish_output_number(
            "Maximum magnetic field [A/m]",
            result.max_abs_field,
            "Maximum magnetic field [A/m]",
            "Maximum absolute value of the computed magnetic field.");
    publish_output_number(
            "Upper air-gap flux integral [Wb]",
            result.diagnostic_flux_integral,
            "Upper air-gap flux integral [Wb]",
            "Integral of the normal magnetic induction over the detected upper air-gap surface.");
    publish_output_number(
            "Positive-conductor current integral [A]",
            result.diagnostic_current_integral,
            "Positive-conductor current integral [A]",
            "Integral of the homogenized current density over the positively oriented conductor "
            "region.");
    publish_output_number(
            "Positive-conductor terminal current [A]",
            result.diagnostic_current_integral / inputs.num_turns,
            "Positive-conductor terminal current [A]",
            "Positive-conductor current integral divided by the number of turns.");
    publish_output_number(
            "Inductance from upper air-gap flux [H]",
            result.diagnostic_current_integral == 0.0
                    ? 0.0
                    : inputs.num_turns * inputs.num_turns * result.diagnostic_flux_integral
                              / result.diagnostic_current_integral,
            "Inductance from upper air-gap flux [H]",
            "Inductance estimated as L = N Phi / I_terminal = N^2 Phi / integral(J dS), "
            "with Phi the upper air-gap flux integral and N the number of turns.");
    publish_output_number(
            "Secant inductance [H]",
            result.inductance(inputs.num_turns),
            "Secant inductance [H]",
            result.mesh_dimensions[2] > 1
                    ? "Volume integral of B dot H divided by the squared terminal current."
                    : "Winding flux linkage divided by the terminal current.");
    std::string const integrated_traction_unit = "N";
    publish_output_number(
            "Number of upper air-gap faces",
            static_cast<double>(result.num_diagnostic_faces),
            "Number of upper air-gap faces",
            "Number of air-gap faces detected on the upper boundary of the configured "
            "diagnostic region.");
    publish_output_number(
            "Upper air-gap surface measure",
            result.diagnostic_surface_measure,
            "Upper air-gap surface measure",
            "Effective surface area of the detected upper air-gap surface. In 2D this uses the "
            "configured extrusion length along z.");
    publish_output_number(
            "Integrated upper air-gap traction x [" + integrated_traction_unit + "]",
            result.diagnostic_traction_integral[0],
            "Integrated upper air-gap traction x [" + integrated_traction_unit + "]",
            "Integral of the Maxwell traction T n over the upper air-gap surface, x component.");
    publish_output_number(
            "Integrated upper air-gap traction y [" + integrated_traction_unit + "]",
            result.diagnostic_traction_integral[1],
            "Integrated upper air-gap traction y [" + integrated_traction_unit + "]",
            "Integral of the Maxwell traction T n over the upper air-gap surface, y component.");
    publish_output_number(
            "Integrated upper air-gap traction z [" + integrated_traction_unit + "]",
            result.diagnostic_traction_integral[2],
            "Integrated upper air-gap traction z [" + integrated_traction_unit + "]",
            "Integral of the Maxwell traction T n over the upper air-gap surface, z component.");
    publish_output_number(
            "Mean upper air-gap traction magnitude [Pa]",
            result.diagnostic_surface_measure == 0.0 ? 0.0
                                                     : result.diagnostic_traction_magnitude_integral
                                                               / result.diagnostic_surface_measure,
            "Mean upper air-gap traction magnitude [Pa]",
            "Mean magnitude of the Maxwell traction T n over the detected upper air-gap "
            "surface.");
    publish_status(
            inputs.use_nonlinear_magnetic_material ? "Nonlinear magnetostatics solve completed"
                                                   : "Linear magnetostatics solve completed");
}

namespace detail {

struct CellInputFields
{
    double mu = 0.0;
    std::array<double, 3> current_density {0.0, 0.0, 0.0};
    bool nonlinear_material = false;
};

struct CellPostProcessFields
{
    std::array<double, 3> magnetic_induction {0.0, 0.0, 0.0};
    std::array<double, 3> magnetic_field {0.0, 0.0, 0.0};
    std::array<double, 6> maxwell_stress {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 3> force_density {0.0, 0.0, 0.0};
};

struct DiagnosticFaceSample
{
    double x = 0.0;
    double z = 0.0;
    double measure = 0.0;
    std::array<double, 3> traction {0.0, 0.0, 0.0};
};

template <class Logger>
void log_info(Logger&& logger, std::string const& message)
{
    if constexpr (std::is_invocable_v<Logger, std::string const&>) {
        logger(message);
    }
}

inline std::string format_seconds(double seconds)
{
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << seconds;
    return output.str();
}

inline std::string solve_backend_description(bool use_matrix_free)
{
    return use_matrix_free ? "matrix-free preconditioned Krylov"
                           : "assembled-matrix Ginkgo preconditioned Krylov";
}

inline std::string solve_start_message(bool use_matrix_free)
{
    return "SimiLie starting " + solve_backend_description(use_matrix_free) + " solve";
}

inline std::string solve_finished_message(bool use_matrix_free, double duration_seconds)
{
    return "SimiLie " + solve_backend_description(use_matrix_free) + " solve finished in "
           + format_seconds(duration_seconds) + " seconds";
}

inline std::string phase_finished_message(std::string const& phase, double duration_seconds)
{
    return "SimiLie " + phase + " finished in " + format_seconds(duration_seconds) + " seconds";
}

inline bool has_tag(std::vector<int> const& tags, int physical_tag)
{
    return std::find(tags.begin(), tags.end(), physical_tag) != tags.end();
}

[[nodiscard]] inline std::array<double, 3> traction_on_positive_y_face(
        std::array<double, 3> const& magnetic_induction,
        std::array<double, 3> const& magnetic_field)
{
    double const half_trace = 0.5
                              * (magnetic_induction[0] * magnetic_field[0]
                                 + magnetic_induction[1] * magnetic_field[1]
                                 + magnetic_induction[2] * magnetic_field[2]);
    return {
            magnetic_induction[0] * magnetic_field[1],
            magnetic_induction[1] * magnetic_field[1] - half_trace,
            magnetic_induction[2] * magnetic_field[1],
    };
}

inline void apply_x_mirror_symmetry_projection_to_traction_integral(
        std::vector<DiagnosticFaceSample> const& face_samples,
        Result& result)
{
    if (face_samples.empty()) {
        return;
    }

    constexpr double tol = 1.0e-12;
    std::vector<DiagnosticFaceSample> sorted_samples(face_samples);
    std::
            sort(sorted_samples.begin(),
                 sorted_samples.end(),
                 [](DiagnosticFaceSample const& lhs, DiagnosticFaceSample const& rhs) {
                     if (std::abs(lhs.z - rhs.z) > tol) {
                         return lhs.z < rhs.z;
                     }
                     return lhs.x < rhs.x;
                 });

    std::size_t left = 0;
    std::size_t right = sorted_samples.size();
    while (left < right) {
        --right;
        DiagnosticFaceSample const& left_face = sorted_samples[left];
        DiagnosticFaceSample const& right_face = sorted_samples[right];
        if (left == right) {
            if (std::abs(left_face.x) > tol) {
                return;
            }
            break;
        }

        if (std::abs(left_face.z - right_face.z) > tol || std::abs(left_face.x + right_face.x) > tol
            || std::abs(left_face.measure - right_face.measure) > tol) {
            return;
        }

        ++left;
    }

    result.diagnostic_traction_integral[0] = 0.0;
}

inline void validate_nonlinear_bh_curve(std::string const& nonlinear_bh_curve)
{
    if (nonlinear_bh_curve != "EIcore") {
        throw std::runtime_error(
                "unsupported nonlinear magnetostatics B-H curve '" + nonlinear_bh_curve
                + "' (supported: EIcore)");
    }
}

inline std::vector<double> parse_number_list(std::string const& values)
{
    std::vector<double> parsed;
    std::string token;
    for (char const c : values) {
        if (c == ',' || std::isspace(static_cast<unsigned char>(c)) != 0) {
            if (!token.empty()) {
                parsed.push_back(std::stod(token));
                token.clear();
            }
        } else {
            token.push_back(c);
        }
    }
    if (!token.empty()) {
        parsed.push_back(std::stod(token));
    }
    return parsed;
}

inline std::vector<double> read_bh_curve_component(
        std::string const& bh_pro_content,
        std::string const& curve_name,
        char component_name)
{
    std::string const signature = "Mat" + curve_name + "_" + component_name + "()";
    std::size_t const signature_pos = bh_pro_content.find(signature);
    if (signature_pos == std::string::npos) {
        throw std::runtime_error(
                "could not find B-H curve component '" + signature + "' in BH.pro");
    }
    std::size_t const open_brace = bh_pro_content.find('{', signature_pos);
    std::size_t const close_brace = bh_pro_content.find('}', open_brace);
    if (open_brace == std::string::npos || close_brace == std::string::npos) {
        throw std::runtime_error("malformed B-H curve component '" + signature + "' in BH.pro");
    }
    return parse_number_list(bh_pro_content.substr(open_brace + 1, close_brace - open_brace - 1));
}

inline void load_bh_curve_from_bh_pro(Inputs& inputs, std::filesystem::path const& bh_pro_file)
{
    std::ifstream stream(bh_pro_file);
    if (!stream.is_open()) {
        throw std::runtime_error("failed to open nonlinear B-H file: " + bh_pro_file.string());
    }
    std::string const
            content((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    inputs.nonlinear_h_samples = read_bh_curve_component(content, inputs.nonlinear_bh_curve, 'h');
    inputs.nonlinear_b_samples = read_bh_curve_component(content, inputs.nonlinear_bh_curve, 'b');
    if (inputs.nonlinear_h_samples.size() != inputs.nonlinear_b_samples.size()
        || inputs.nonlinear_b_samples.size() < 2) {
        throw std::runtime_error(
                "invalid nonlinear B-H curve samples parsed from " + bh_pro_file.string());
    }
}

template <class MemorySpace>
using coord_view_type = Kokkos::View<double const*, MemorySpace>;

namespace magnetostatics_local {

struct X
{
    static constexpr bool PERIODIC = false;
};

struct Y
{
    static constexpr bool PERIODIC = false;
};

struct Z
{
    static constexpr bool PERIODIC = false;
};

template <class MuTensor>
using LinearMagnetostaticsHamiltonian
        = physics::magnetostatics::LinearMagnetostaticsHamiltonian<MuTensor, X, Y, Z>;
using PotentialCoboundary2D = sil::exterior::Coboundary<
        sil::tensor::Covariant<sil::tensor::TensorNaturalIndex<X, Y>>,
        sil::tensor::ScalarIndex>;
using PotentialCoboundary3D = sil::exterior::Coboundary<
        sil::tensor::Contravariant<sil::tensor::TensorNaturalIndex<X, Y, Z>>,
        sil::tensor::Covariant<sil::tensor::TensorNaturalIndex<X, Y, Z>>>;
using InPlaneIndex = sil::tensor::TensorNaturalIndex<X, Y>;

struct MagneticMoments
{
    double x;
    double y;
    double z;

    template <class Index>
    [[nodiscard]] KOKKOS_FUNCTION constexpr double get() const
    {
        if constexpr (std::is_same_v<Index, X>) {
            return x;
        } else if constexpr (std::is_same_v<Index, Y>) {
            return y;
        } else if constexpr (std::is_same_v<Index, Z>) {
            return z;
        } else {
            static_assert(
                    std::is_same_v<Index, X> || std::is_same_v<Index, Y>
                            || std::is_same_v<Index, Z>,
                    "unsupported magnetostatics moment tag");
        }
    }

    [[nodiscard]] KOKKOS_FUNCTION constexpr double norm2() const
    {
        return x * x + y * y + z * z;
    }
};

template <class Index, class Equations, class Elem>
[[nodiscard]] KOKKOS_FUNCTION double dpotential_dt_component(
        Equations const& equations,
        MagneticMoments moments,
        Elem elem)
{
    typename Equations::State state {};
    state.moments = {moments.x, moments.y, moments.z};
    return physics::magnetostatics::MagneticFormResponse<X, Y, Z>::euclidean()
            .field(equations, state, elem)
                    [std::is_same_v<Index, X>   ? 0
                     : std::is_same_v<Index, Y> ? 1
                                                : 2];
}

template <class RowIndex, class ColumnIndex, class Equations, class Elem>
[[nodiscard]] KOKKOS_FUNCTION double jacobian_component(
        Equations const& equations,
        MagneticMoments moments,
        Elem elem)
{
    typename Equations::State state {};
    state.moments = {moments.x, moments.y, moments.z};
    return physics::magnetostatics::MagneticFormResponse<X, Y, Z>::euclidean()
            .jacobian(equations, state, elem)
                    [3
                             * (std::is_same_v<RowIndex, X>   ? 0
                                : std::is_same_v<RowIndex, Y> ? 1
                                                              : 2)
                     + (std::is_same_v<ColumnIndex, X>   ? 0
                        : std::is_same_v<ColumnIndex, Y> ? 1
                                                         : 2)];
}

struct DDimX
{
    using continuous_dimension_type = X;
    static constexpr bool PERIODIC = false;
};

struct DDimY
{
    using continuous_dimension_type = Y;
    static constexpr bool PERIODIC = false;
};

struct DDimZ
{
    using continuous_dimension_type = Z;
    static constexpr bool PERIODIC = false;
};

using NodeDomain2D = ddc::DiscreteDomain<DDimX, DDimY>;
using NodeDomain3D = ddc::DiscreteDomain<DDimX, DDimY, DDimZ>;
using ScalarPotentialIndex = sil::tensor::Covariant<sil::tensor::ScalarIndex>;

// Select the physical curl component from the canonical exterior coboundary.
// The returned coefficients still act on cochains; callers reconstruct fields.
template <class Index, class PotentialCoboundary, class Elem>
[[nodiscard]] KOKKOS_FUNCTION auto magnetic_induction_stencil(Elem const& elem)
{
    using Source = typename PotentialCoboundary::cochain_tag;
    using Direction = std::conditional_t<
            Source::rank() == 0,
            sil::tensor::Covariant<sil::tensor::TensorNaturalIndex<X, Y>>,
            sil::tensor::Contravariant<sil::tensor::TensorNaturalIndex<X, Y, Z>>>;
    using Target = sil::exterior::coboundary_index_t<Direction, Source>;
    using Domain = sil::misc::convert_type_seq_to_t<ddc::DiscreteDomain, ddc::to_type_seq_t<Elem>>;
    [[maybe_unused]] sil::tensor::TensorAccessor<Target> accessor;
    typename sil::tensor::TensorAccessor<Target>::discrete_element_type component;
    if constexpr (Source::rank() == 0) {
        static_assert(std::is_same_v<Index, X> || std::is_same_v<Index, Y>);
        if constexpr (std::is_same_v<Index, X>)
            component = accessor.template access_element<Y>();
        else
            component = accessor.template access_element<X>();
    } else {
        static_assert(
                std::is_same_v<Index, X> || std::is_same_v<Index, Y> || std::is_same_v<Index, Z>);
        if constexpr (std::is_same_v<Index, X>)
            component = accessor.template access_element<Y, Z>();
        else if constexpr (std::is_same_v<Index, Y>)
            component = accessor.template access_element<X, Z>();
        else
            component = accessor.template access_element<X, Y>();
    }
    auto stencil = PotentialCoboundary::
            value(sil::exterior::tangent_basis<Target::rank(), Domain>(elem),
                  sil::exterior::tangent_basis<Source::rank(), Domain>(elem),
                  elem,
                  component);
    if constexpr (std::is_same_v<Index, Y>)
        stencil *= -1.0;
    return stencil;
}


template <class... CDim>
using MetricIndex = sil::tensor::TensorSymmetricIndex<
        sil::tensor::Covariant<sil::tensor::MetricIndex1<CDim...>>,
        sil::tensor::Covariant<sil::tensor::MetricIndex2<CDim...>>>;

using PositionIndex2D = sil::tensor::Contravariant<sil::tensor::TensorNaturalIndex<X, Y>>;
using PositionIndex3D = sil::tensor::Contravariant<sil::tensor::TensorNaturalIndex<X, Y, Z>>;
using MetricIndex2D = MetricIndex<X, Y>;
using MetricIndex3D = MetricIndex<X, Y, Z>;

template <class MemorySpace>
using scalar_tensor_alloc_type = ddc::Chunk<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, ScalarPotentialIndex>,
        ddc::KokkosAllocator<double, MemorySpace>>;

template <class MemorySpace>
using ScalarPotentialTensor2D = sil::tensor::Tensor<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, ScalarPotentialIndex>,
        Kokkos::layout_right,
        MemorySpace>;

template <class MemorySpace>
using scalar_tensor_alloc_type_3d = ddc::Chunk<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, ScalarPotentialIndex>,
        ddc::KokkosAllocator<double, MemorySpace>>;

template <class MemorySpace>
using ScalarPotentialTensor3D = sil::tensor::Tensor<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, ScalarPotentialIndex>,
        Kokkos::layout_right,
        MemorySpace>;

using CoboundaryIndex3D = sil::tensor::Contravariant<sil::tensor::TensorNaturalIndex<X, Y, Z>>;

template <class MemorySpace, class VectorPotentialIndex>
using vector_potential_tensor_alloc_type_3d = ddc::Chunk<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, VectorPotentialIndex>,
        ddc::KokkosAllocator<double, MemorySpace>>;

template <class MemorySpace, class VectorPotentialIndex>
using VectorPotentialTensor3D = sil::tensor::Tensor<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, VectorPotentialIndex>,
        Kokkos::layout_right,
        MemorySpace>;

template <class MemorySpace, class MagneticInductionIndex>
using magnetic_induction_tensor_alloc_type_3d = ddc::Chunk<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, MagneticInductionIndex>,
        ddc::KokkosAllocator<double, MemorySpace>>;

template <class MemorySpace, class MagneticInductionIndex>
using MagneticInductionTensor3D = sil::tensor::Tensor<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, MagneticInductionIndex>,
        Kokkos::layout_right,
        MemorySpace>;

template <class MemorySpace>
using metric_tensor_alloc_type_3d = ddc::Chunk<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, MetricIndex3D>,
        ddc::KokkosAllocator<double, MemorySpace>>;

template <class MemorySpace>
using MetricTensor3D = sil::tensor::Tensor<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, MetricIndex3D>,
        Kokkos::layout_right,
        MemorySpace>;

template <class MemorySpace>
using position_tensor_alloc_type_3d = ddc::Chunk<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, PositionIndex3D>,
        ddc::KokkosAllocator<double, MemorySpace>>;

template <class MemorySpace>
using PositionTensor3D = sil::tensor::Tensor<
        double,
        ddc::DiscreteDomain<DDimX, DDimY, DDimZ, PositionIndex3D>,
        Kokkos::layout_right,
        MemorySpace>;

template <class Index>
[[nodiscard]] constexpr int component_id()
{
    if constexpr (std::is_same_v<Index, X>) {
        return 0;
    } else if constexpr (std::is_same_v<Index, Y>) {
        return 1;
    } else {
        static_assert(std::is_same_v<Index, Z>, "unsupported magnetostatics component tag");
        return 2;
    }
}

template <class VectorPotentialIndex, class PotentialComponentElem>
[[nodiscard]] KOKKOS_FUNCTION int potential_component_id(PotentialComponentElem potential_component)
{
    [[maybe_unused]] sil::tensor::TensorAccessor<VectorPotentialIndex> accessor;
    if (potential_component == accessor.template access_element<X>()) {
        return 0;
    }
    if (potential_component == accessor.template access_element<Y>()) {
        return 1;
    }
    return 2;
}

template <class CoordView>
[[nodiscard]] KOKKOS_FUNCTION double local_spacing(CoordView coords, std::size_t index)
{
    std::size_t const n = coords.extent(0);
    if (n < 2) {
        return 1.0;
    }
    if (index == 0) {
        return coords(1) - coords(0);
    }
    if (index + 1 == n) {
        return coords(n - 1) - coords(n - 2);
    }
    return 0.5 * (coords(index + 1) - coords(index - 1));
}

template <class Index, class XCoordView, class YCoordView>
[[nodiscard]] KOKKOS_FUNCTION double magnetic_induction_primal_edge_length_2d(
        XCoordView x_coords,
        YCoordView y_coords,
        std::size_t i,
        std::size_t j)
{
    if constexpr (std::is_same_v<Index, X>) {
        return y_coords(j + 1) - y_coords(j);
    } else {
        static_assert(std::is_same_v<Index, Y>, "unsupported 2D magnetic induction component");
        return x_coords(i + 1) - x_coords(i);
    }
}

template <class Index, class XCoordView, class YCoordView>
[[nodiscard]] KOKKOS_FUNCTION double magnetic_field_dual_edge_length_2d(
        XCoordView x_coords,
        YCoordView y_coords,
        std::size_t i,
        std::size_t j)
{
    double const dual_cell_measure = local_spacing(x_coords, i) * local_spacing(y_coords, j);
    if constexpr (std::is_same_v<Index, X>) {
        return dual_cell_measure
               / magnetic_induction_primal_edge_length_2d<X>(x_coords, y_coords, i, j);
    } else {
        static_assert(std::is_same_v<Index, Y>, "unsupported 2D magnetic field component");
        return dual_cell_measure
               / magnetic_induction_primal_edge_length_2d<Y>(x_coords, y_coords, i, j);
    }
}

template <std::size_t NumSamples>
std::array<double, NumSamples> to_std_array(std::vector<double> const& values)
{
    if (values.size() != NumSamples) {
        throw std::runtime_error("unexpected nonlinear B-H curve sample count");
    }
    std::array<double, NumSamples> array {};
    std::copy_n(values.begin(), NumSamples, array.begin());
    return array;
}

template <std::size_t MaxSamples>
std::array<double, MaxSamples> to_padded_std_array(std::vector<double> const& values)
{
    if (values.size() > MaxSamples) {
        throw std::runtime_error("nonlinear B-H curve exceeds supported storage capacity");
    }
    std::array<double, MaxSamples> array {};
    std::copy(values.begin(), values.end(), array.begin());
    return array;
}

template <class LinearPermeabilityTensor, class FerromagneticMaterialTensor, class Curve>
class MaterialMagnetostaticsHamiltonian
{
    LinearPermeabilityTensor m_linear_permeability;
    FerromagneticMaterialTensor m_ferromagnetic_material;
    physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve> m_nonlinear_hamiltonian;

public:
    using State =
            typename physics::magnetostatics::NonlinearMagnetostaticsHamiltonian<Curve>::State;
    static constexpr bool IS_LINEAR = false;

    MaterialMagnetostaticsHamiltonian(
            LinearPermeabilityTensor const& linear_permeability,
            FerromagneticMaterialTensor const& ferromagnetic_material,
            Curve const& nonlinear_bh_curve)
        : m_linear_permeability(linear_permeability)
        , m_ferromagnetic_material(ferromagnetic_material)
        , m_nonlinear_hamiltonian(nonlinear_bh_curve)
    {
    }

    template <class Elem>
    [[nodiscard]] KOKKOS_FUNCTION bool is_ferromagnetic(Elem elem) const
    {
        return m_ferromagnetic_material(
                       elem,
                       ddc::DiscreteElement<sil::tensor::Covariant<sil::tensor::ScalarIndex>>(0))
               > 0.5;
    }

    template <class Elem>
    [[nodiscard]] KOKKOS_FUNCTION double linear_mu(Elem elem) const
    {
        return m_linear_permeability(
                elem,
                ddc::DiscreteElement<sil::tensor::Covariant<sil::tensor::ScalarIndex>>(0));
    }

    template <class Index, class Elem>
    [[nodiscard]] KOKKOS_FUNCTION double dpotential_dt(State const& state, Elem elem) const
    {
        if (is_ferromagnetic(elem)) {
            return m_nonlinear_hamiltonian.template dhamiltonian_dmoments<Index>(state, elem);
        }
        return state.moments[Index::value] / linear_mu(elem);
    }

    template <class RowIndex, class ColumnIndex, class Elem>
    [[nodiscard]] KOKKOS_FUNCTION double jacobian(State const& state, Elem elem) const
    {
        if (is_ferromagnetic(elem)) {
            return m_nonlinear_hamiltonian.template jacobian<RowIndex, ColumnIndex>(state, elem);
        }
        return RowIndex::value == ColumnIndex::value ? 1.0 / linear_mu(elem) : 0.0;
    }
};

template <class MemorySpace, class Equations, class PotentialCoboundary>
class MagnetostaticsOperator2D
{
    Equations m_equations;
    detail::coord_view_type<MemorySpace> m_x_coords, m_y_coords;
    solvers::Criterion m_criterion;
    std::size_t m_nx, m_ny;
    int m_order;
    int m_columns;
    bool m_galerkin;
    Kokkos::View<double****, Kokkos::LayoutRight, MemorySpace> m_flux;
    Kokkos::View<sil::basis_function::IndexedSpan*, MemorySpace> m_sx, m_sy;
    Kokkos::View<double****, Kokkos::LayoutRight, MemorySpace> m_gradients;
    Kokkos::View<double**, Kokkos::LayoutRight, MemorySpace> m_measures;

public:
    static constexpr bool IS_LINEAR = Equations::IS_LINEAR;
    bool is_symmetric() const
    {
        return m_galerkin;
    }

    MagnetostaticsOperator2D(
            Equations equations,
            detail::coord_view_type<MemorySpace> x_coords,
            detail::coord_view_type<MemorySpace> y_coords,
            solvers::Criterion criterion,
            int order = 1,
            sil::exterior::Formulation formulation = sil::exterior::Formulation::StrongFormulation)
        : m_equations(std::move(equations))
        , m_x_coords(x_coords)
        , m_y_coords(y_coords)
        , m_criterion(criterion)
        , m_nx(x_coords.extent(0))
        , m_ny(y_coords.extent(0))
        , m_order(order)
        , m_galerkin(formulation == sil::exterior::Formulation::FEEC)
    {
        auto const x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x_coords);
        auto const y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y_coords);
        auto const sx = sil::basis_function::uniform_spans(m_nx - 1, order, x);
        auto const sy = sil::basis_function::uniform_spans(m_ny - 1, order, y);
        m_columns = sx.back().index + 1;
        int const spans = m_columns * (sy.back().index + 1);
        m_sx = decltype(m_sx)("x_spans", sx.size());
        m_sy = decltype(m_sy)("y_spans", sy.size());
        using SpanView = Kokkos::View<
                sil::basis_function::IndexedSpan const*,
                Kokkos::HostSpace,
                Kokkos::MemoryUnmanaged>;
        Kokkos::deep_copy(m_sx, SpanView(sx.data(), sx.size()));
        Kokkos::deep_copy(m_sy, SpanView(sy.data(), sy.size()));
        int const count = (order + 1) * (order + 1);
        if (!m_galerkin) {
            using Flux = sil::exterior::DualFlux;
            m_columns = m_nx - 1;
            int const cells = m_columns * (m_ny - 1);
            m_gradients = decltype(m_gradients)("magnetic gradients", cells, Flux::count, count, 2);
            m_flux = decltype(m_flux)("dual flux", cells, Flux::count, 4, 2);
            auto gradients = Kokkos::create_mirror_view(m_gradients);
            auto normals = Kokkos::create_mirror_view(m_flux);
            for (int j = 0; j < m_ny - 1; ++j)
                for (int i = 0; i < m_nx - 1; ++i) {
                    sil::exterior::PatchGradient const patch {sx[i], sy[j]};
                    int const cell = i + m_columns * j;
                    for (int q = 0; q < Flux::count; ++q) {
                        Flux const f(q);
                        auto const sample = patch.rectilinear(
                                i,
                                j,
                                x(i + 1) - x(i),
                                y(j + 1) - y(j),
                                f.point[0],
                                f.point[1]);
                        for (int d = 0; d < 2; ++d) {
                            double const w = f.weight * sample.normal[f.axis][d];
                            normals(cell, q, f.lower, d) = -w;
                            normals(cell, q, f.upper, d) = w;
                            for (int a = 0; a < patch.count(); ++a)
                                gradients(cell, q, a, d) = sample.gradient[a][d];
                        }
                    }
                }
            Kokkos::deep_copy(m_gradients, gradients);
            Kokkos::deep_copy(m_flux, normals);
            return;
        }
        int const samples = order == 3 ? 4 : count;
        m_gradients = decltype(m_gradients)("magnetic_gradients", spans, samples, count, 2);
        m_measures = decltype(m_measures)("magnetic_measures", spans, samples);
        auto gradients = Kokkos::create_mirror_view(m_gradients);
        auto measures = Kokkos::create_mirror_view(m_measures);
        for (int j = 0; j < m_ny - 1; j += order == 3 ? 1 : sy[j].degree)
            for (int i = 0; i < m_nx - 1; i += order == 3 ? 1 : sx[i].degree) {
                sil::exterior::PatchGradient const patch {sx[i], sy[j]};
                int const cell = sx[i].index + m_columns * sy[j].index;
                for (int sample = 0; sample < (order == 3 ? 4 : patch.count()); ++sample) {
                    int const a = patch.i(sample) - i, b = patch.j(sample) - j;
                    auto const gauss = [](int k) { return .5 + (k - .5) / std::sqrt(3.); };
                    auto const data
                            = order == 3 ? patch.rectilinear(
                                                   i,
                                                   j,
                                                   x(i + 1) - x(i),
                                                   y(j + 1) - y(j),
                                                   gauss(sample % 2),
                                                   gauss(sample / 2))
                                         : patch(
                                                   [&](int u, int v) {
                                                       return std::array<double, 2> {x(u), y(v)};
                                                   },
                                                   double(a) / patch.x.degree,
                                                   double(b) / patch.y.degree);
                    measures(cell, sample)
                            = data.measure
                              * (order == 3 ? .25 : patch.x.integral(a) * patch.y.integral(b));
                    for (int basis = 0; basis < patch.count(); ++basis)
                        for (int axis = 0; axis < 2; ++axis)
                            gradients(cell, sample, basis, axis) = data.gradient[basis][axis];
                }
            }
        Kokkos::deep_copy(m_gradients, gradients);
        Kokkos::deep_copy(m_measures, measures);
    }

    int order() const
    {
        return m_order;
    }
    [[nodiscard]] KOKKOS_FUNCTION std::size_t size() const
    {
        return m_nx * m_ny;
    }
    [[nodiscard]] KOKKOS_FUNCTION bool is_boundary_node(std::size_t i, std::size_t j) const
    {
        return i == 0 || j == 0 || i + 1 == m_nx || j + 1 == m_ny;
    }
    [[nodiscard]] KOKKOS_FUNCTION auto x_coords() const
    {
        return m_x_coords;
    }
    [[nodiscard]] KOKKOS_FUNCTION auto y_coords() const
    {
        return m_y_coords;
    }

    // Reduce H along dual edges or pair it with the reconstructed test curl.
    // Boundary values are homogeneous. Eliminate both
    // rows and columns, retaining identity only on constrained unknowns.
    template <bool Tangent, class StateView, class InputView>
    [[nodiscard]] KOKKOS_FUNCTION double row_action(
            std::size_t row,
            StateView const& state,
            InputView const& input,
            std::size_t basis_column = static_cast<std::size_t>(-1)) const
    {
        std::size_t const i = row % m_nx, j = row / m_nx;
        bool const basis_input = basis_column != static_cast<std::size_t>(-1);
        if (is_boundary_node(i, j))
            return basis_input ? double(row == basis_column) : input(row, 0);
        double result = 0.0;
        // A cubic coefficient influences four adjacent knot spans.
        bool const spline = m_order == 3;
        int const x0 = !m_galerkin ? int(i) - 1
                       : spline    ? Kokkos::max(0, int(i) - 3)
                                   : m_sx(i - 1).first;
        int const y0 = !m_galerkin ? int(j) - 1
                       : spline    ? Kokkos::max(0, int(j) - 3)
                                   : m_sy(j - 1).first;
        int const x1 = m_galerkin && spline ? Kokkos::min(int(m_nx) - 2, int(i) + 2) : int(i);
        int const y1 = m_galerkin && spline ? Kokkos::min(int(m_ny) - 2, int(j) + 2) : int(j);
        for (int cj = y0; cj <= y1; cj += !m_galerkin || spline ? 1 : m_sy(cj).degree)
            for (int ci = x0; ci <= x1; ci += !m_galerkin || spline ? 1 : m_sx(ci).degree) {
                auto const sx = m_sx(ci), sy = m_sy(cj);
                if (int(i) < sx.first || int(i) > sx.first + sx.degree || int(j) < sy.first
                    || int(j) > sy.first + sy.degree)
                    continue;
                if (basis_input) {
                    int const u = basis_column % m_nx, v = basis_column / m_nx;
                    if (u < sx.first || u > sx.first + sx.degree || v < sy.first
                        || v > sy.first + sy.degree)
                        continue;
                }
                int const cell = m_galerkin ? sx.index + m_columns * sy.index : ci + m_columns * cj;
                int const width = sx.degree + 1, count = width * (sy.degree + 1);
                int const corner = m_galerkin ? i - sx.first + width * (j - sy.first)
                                              : i - ci + 2 * (j - cj);
                for (int sample = 0;
                     sample < (m_galerkin ? (spline ? 4 : count) : sil::exterior::DualFlux::count);
                     ++sample) {
                    auto const& test = m_galerkin ? m_gradients : m_flux;
                    if (test(cell, sample, corner, 0) == 0. && test(cell, sample, corner, 1) == 0.)
                        continue;
                    MagneticMoments induction {0.0, 0.0, 0.0};
                    MagneticMoments variation {0.0, 0.0, 0.0};
                    for (int basis = 0; basis < count; ++basis) {
                        std::size_t const ni = sx.first + basis % width,
                                          nj = sy.first + basis / width;
                        if (is_boundary_node(ni, nj))
                            continue;
                        std::size_t const column = ni + m_nx * nj;
                        double const value
                                = basis_input ? double(column == basis_column) : input(column, 0);
                        induction.x += m_gradients(cell, sample, basis, 1) * state(column, 0);
                        induction.y -= m_gradients(cell, sample, basis, 0) * state(column, 0);
                        variation.x += m_gradients(cell, sample, basis, 1) * value;
                        variation.y -= m_gradients(cell, sample, basis, 0) * value;
                    }
                    // Spline Gauss points lie inside this cell. Only nodal FEEC
                    // quadrature samples material values at shared nodes.
                    bool const nodal = m_galerkin && !spline;
                    ddc::DiscreteElement<DDimX, DDimY> const
                            element(nodal ? ci + sample % width : ci,
                                    nodal ? cj + sample / width : cj);
                    double hx, hy;
                    if constexpr (Tangent) {
                        hx = jacobian_component<X, X>(m_equations, induction, element) * variation.x
                             + jacobian_component<X, Y>(m_equations, induction, element)
                                       * variation.y;
                        hy = jacobian_component<Y, X>(m_equations, induction, element) * variation.x
                             + jacobian_component<Y, Y>(m_equations, induction, element)
                                       * variation.y;
                    } else {
                        hx = dpotential_dt_component<X>(m_equations, induction, element);
                        hy = dpotential_dt_component<Y>(m_equations, induction, element);
                    }
                    result += (m_galerkin ? m_measures(cell, sample) : 1.)
                              * (test(cell, sample, corner, 1) * hx
                                 - test(cell, sample, corner, 0) * hy);
                }
            }
        return (m_criterion == solvers::Criterion::PotentialAndMomentsTemporalDerivative ? 2.0
                                                                                         : 1.0)
               * result;
    }

    template <class ExecSpace, class InputView, class OutputView>
    void apply(ExecSpace const& exec_space, InputView input, OutputView output) const
    {
        MagnetostaticsOperator2D const operation = *this;
        Kokkos::parallel_for(
                "similie_magnetic_virtual_work",
                Kokkos::RangePolicy<ExecSpace>(exec_space, 0, size()),
                KOKKOS_LAMBDA(std::size_t row) {
                    output(row, 0) = operation.template row_action<false>(row, input, input);
                });
    }
};

// A spanning tree on the solid cylinder consists of all radial spokes
// and the single axial line. Only the solver eliminates these unknowns.
KOKKOS_FUNCTION inline bool free_potential(sil::exterior::StructuredComplex3D const& grid, int row)
{
    if (!grid.active<1>(row))
        return false;
    return !grid.cylindrical() || (row % 3 != 0 && !(row % 3 == 1 && row / 3 % grid.nx == 0));
}

template <class MemorySpace, class PotentialCoboundary = PotentialCoboundary3D>
auto potential_coboundary(sil::exterior::StructuredComplex3D const& grid, bool gauge = true)
{
    return sil::exterior::StructuredCoboundary<MemorySpace>(
            grid,
            [](int axis) {
                ddc::DiscreteElement<DDimX, DDimY, DDimZ> const origin(0, 0, 0);
                if (axis == 0)
                    return magnetic_induction_stencil<X, PotentialCoboundary>(origin);
                if (axis == 1)
                    return magnetic_induction_stencil<Y, PotentialCoboundary>(origin);
                return magnetic_induction_stencil<Z, PotentialCoboundary>(origin);
            },
            [&](int row) { return !gauge || free_potential(grid, row); });
}

template <class MemorySpace, class Equations, class PotentialCoboundary>
class MagnetostaticsOperator3D
{
public:
    using coord_view_type = detail::coord_view_type<MemorySpace>;
    using Reconstruction = sil::exterior::StructuredFormReconstruction<2>;
    using Field = sil::exterior::MapSample3D::Field;
    // At most p(p+1)^2 edges per direction for p <= 3.
    using Stencil = sil::exterior::
            QuadratureStencil<MemorySpace, sil::exterior::StructuredFormWeights<2>, 3 * 3 * 4 * 4>;
    using Response = physics::magnetostatics::MagneticFormResponse<X, Y, Z>;
    static constexpr bool IS_LINEAR = Equations::IS_LINEAR;
    KOKKOS_FUNCTION bool is_symmetric() const
    {
        return m_galerkin;
    }
    static constexpr int CODIFFERENTIAL_STENCIL_MAX_SIZE = 6;

private:
    Equations m_equations;
    coord_view_type m_x_coords, m_y_coords, m_z_coords;
    double m_gauge_penalty;
    sil::exterior::LumpedHodge3D m_hodge;
    int m_nx, m_ny, m_nz;
    sil::exterior::FormQuadrature3D<MemorySpace> m_quadrature;
    bool m_galerkin;
    sil::exterior::StructuredCoboundary<MemorySpace> m_d;
    Stencil m_stencil;

    void stage()
    {
        int const p = m_hodge.order;
        m_stencil.build(m_quadrature, m_d, 3 * p * (p + 1) * (p + 1));
    }
    Kokkos::View<int* [CODIFFERENTIAL_STENCIL_MAX_SIZE], MemorySpace> m_codifferential_columns;
    Kokkos::View<double* [CODIFFERENTIAL_STENCIL_MAX_SIZE], MemorySpace>
            m_codifferential_coefficients;
    Kokkos::View<int*, MemorySpace> m_codifferential_counts;
    Kokkos::View<double*, MemorySpace> m_codifferential_weights;

public:
    MagnetostaticsOperator3D(
            Equations equations,
            coord_view_type x_coords,
            coord_view_type y_coords,
            coord_view_type z_coords,
            double gauge_penalty,
            bool precompute_stencils = true,
            sil::basis_function::TensorProductBasis<3> const& basis = 1,
            std::array<std::vector<bool>, 3> const& cuts = {},
            std::vector<sil::exterior::MappedCell3D> const& geometry = {},
            sil::exterior::GridTopology3D topology = sil::exterior::GridTopology3D::Open,
            int quadrature_points = 0,
            sil::exterior::Formulation formulation = sil::exterior::Formulation::StrongFormulation)
        : m_equations(std::move(equations))
        , m_x_coords(x_coords)
        , m_y_coords(y_coords)
        , m_z_coords(z_coords)
        , m_gauge_penalty(gauge_penalty)
        , m_hodge(basis, x_coords, y_coords, z_coords, cuts)
        , m_nx(x_coords.extent(0))
        , m_ny(y_coords.extent(0))
        , m_nz(z_coords.extent(0))
        , m_quadrature(
                  basis,
                  x_coords,
                  y_coords,
                  z_coords,
                  cuts,
                  geometry,
                  topology,
                  quadrature_points)
        , m_galerkin(formulation == sil::exterior::Formulation::FEEC)
        , m_d(potential_coboundary<MemorySpace, PotentialCoboundary>(m_quadrature.grid()))
    {
        if (precompute_stencils)
            stage();
        initialize_divergence();
    }
    void initialize_divergence()
    {
        Kokkos::DefaultExecutionSpace exec_space;
        m_codifferential_columns
                = decltype(m_codifferential_columns)("divergence columns", size() / 3);
        m_codifferential_coefficients
                = decltype(m_codifferential_coefficients)("divergence coefficients", size() / 3);
        m_codifferential_counts
                = decltype(m_codifferential_counts)("divergence counts", size() / 3);
        m_codifferential_weights
                = decltype(m_codifferential_weights)("divergence weights", size() / 3);
        if (m_quadrature.grid().cylindrical())
            return;
        // Coulomb gauge: G^T M1 A at all vertices, squared in the
        // inverse lumped vertex mass. G is the oriented vertex-edge incidence.
        auto const op = *this;
        Kokkos::parallel_for(
                "Coulomb gauge",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec_space, 0, size() / 3),
                KOKKOS_LAMBDA(int n) {
                    int const i = n % op.m_nx, j = n / op.m_nx % op.m_ny,
                              k = n / (op.m_nx * op.m_ny);
                    int count = 0;
                    int const extent[] = {op.m_nx, op.m_ny, op.m_nz};
                    int const strides[] = {1, op.m_nx, op.m_nx * op.m_ny};
                    int const node[] = {i, j, k};
                    double width[]
                            = {local_spacing(op.m_x_coords, i),
                               local_spacing(op.m_y_coords, j),
                               local_spacing(op.m_z_coords, k)};
                    for (int d = 0; d < 3; ++d)
                        if (!node[d] || node[d] + 1 == extent[d])
                            width[d] *= .5;
                    op.m_codifferential_weights(n)
                            = 1. / (op.m_hodge.volume(i, j, k) * width[0] * width[1] * width[2]);
                    for (int d = 0; d < 3; ++d) {
                        auto const& x = d == 0   ? op.m_x_coords
                                        : d == 1 ? op.m_y_coords
                                                 : op.m_z_coords;
                        double const area = width[(d + 1) % 3] * width[(d + 2) % 3]
                                            * op.m_hodge.edge(d, i, j, k);
                        for (int back = 0; back < 2; ++back) {
                            int const l = node[d] - back;
                            if (l < 0 || l + 1 == extent[d])
                                continue;
                            int const a = count++;
                            op.m_codifferential_columns(n, a) = 3 * (n - back * strides[d]) + d;
                            op.m_codifferential_coefficients(n, a)
                                    = (back ? area : -area) / (x(l + 1) - x(l));
                        }
                    }
                    op.m_codifferential_counts(n) = count;
                });
        exec_space.fence();
    }
    KOKKOS_FUNCTION int size() const
    {
        return 3 * m_nx * m_ny * m_nz;
    }
    bool has_precomputed_stencils() const
    {
        return m_stencil.cached();
    }
    KOKKOS_FUNCTION double diagonal(int row) const
    {
        return free_potential(m_quadrature.grid(), row) ? 0. : 1.;
    }

    template <class Exec, class State>
    auto linearization(Exec const& exec, State const& state) const
    {
        if constexpr (IS_LINEAR)
            return Kokkos::View<double**, MemorySpace>();
        else
            return m_d(exec, state);
    }

    template <class View>
    KOKKOS_FUNCTION auto tangent(int q, View const& state) const
    {
        typename Equations::State s {};
        if constexpr (!IS_LINEAR)
            s.moments = Reconstruction {}(m_quadrature.point(q), state);
        auto const point = m_quadrature.point(q);
        return Response::euclidean().jacobian(
                m_equations,
                s,
                ddc::DiscreteElement<DDimX, DDimY, DDimZ>(point.i, point.j, point.k));
    }

    KOKKOS_FUNCTION Field
    field(typename sil::exterior::FormQuadrature3D<MemorySpace>::Point const& point,
          Field const& b) const
    {
        typename Equations::State s {};
        s.moments = b;
        return Response::euclidean()
                .field(m_equations,
                       s,
                       ddc::DiscreteElement<DDimX, DDimY, DDimZ>(point.i, point.j, point.k));
    }

    // GetDP's 3D secant inductance uses integral B.H, which differs from
    // twice the stored energy for a nonlinear constitutive law.
    template <class View>
    double induction_field_integral(View const& state) const
    {
        auto const op = *this;
        double integral = 0.;
        auto const faces = m_d(typename MemorySpace::execution_space(), state);
        Kokkos::parallel_reduce(
                "B dot H",
                m_quadrature.size(),
                KOKKOS_LAMBDA(int q, double& sum) {
                    auto const b = Reconstruction {}(op.m_quadrature.point(q), faces);
                    auto const h = op.field(op.m_quadrature.point(q), b);
                    for (int d = 0; d < 3; ++d)
                        sum += op.m_quadrature.point(q).weight() * b[d] * h[d];
                },
                integral);
        return integral;
    }

    template <class ExecSpace, class InputView, class OutputView>
    void apply(ExecSpace const& exec, InputView input, OutputView output) const
    {
        action<false>(exec, input, input, output);
    }

    // Differentiate the selected reduction of the material response.
    // Only the material response changes between residual and tangent.
    template <bool Tangent, class ExecSpace, class State, class InputView, class OutputView>
    void action(ExecSpace const& exec, State const& state, InputView input, OutputView output) const
    {
        auto const op = *this;
        Kokkos::parallel_for(
                "gauge diagonal",
                Kokkos::RangePolicy<ExecSpace>(exec, 0, size()),
                KOKKOS_LAMBDA(int row) { output(row, 0) = op.diagonal(row) * input(row, 0); });
        Kokkos::parallel_for(
                "divergence gauge",
                Kokkos::RangePolicy<ExecSpace>(exec, 0, size() / 3),
                KOKKOS_LAMBDA(int n) {
                    double div = 0.;
                    for (int a = 0; a < op.m_codifferential_counts(n); ++a)
                        div += op.m_codifferential_coefficients(n, a)
                               * input(op.m_codifferential_columns(n, a), 0);
                    div *= op.m_gauge_penalty * op.m_codifferential_weights(n);
                    for (int a = 0; a < op.m_codifferential_counts(n); ++a)
                        Kokkos::atomic_add(
                                &output(op.m_codifferential_columns(n, a), 0),
                                div * op.m_codifferential_coefficients(n, a));
                });
        // The transpose incidence is the oriented dual coboundary.
        auto const faces = m_d(exec, input);
        auto const base
                = Tangent ? linearization(exec, state) : Kokkos::View<double**, MemorySpace>();
        bool const galerkin = m_galerkin;
        auto const dual = sil::exterior::quadrature_hodge(
                exec,
                m_quadrature,
                Reconstruction {},
                faces,
                KOKKOS_LAMBDA(int q, Field const& b) {
                    static_cast<void>(op);
                    static_cast<void>(base);
                    if constexpr (Tangent) {
                        auto const jac = op.tangent(q, base);
                        Field h {};
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j)
                                h[i] += jac[3 * i + j] * b[j];
                        return h;
                    } else
                        return op.field(op.m_quadrature.point(q), b);
                },
                KOKKOS_LAMBDA(
                        Reconstruction const& evaluator,
                        Kokkos::View<double**, MemorySpace> const& output,
                        typename sil::exterior::FormQuadrature3D<MemorySpace>::Point const& point,
                        Field const& value) {
                    if (!galerkin)
                        sil::exterior::reduce_dual_edges(output, point, value);
                    else
                        sil::feec::integrate_test_form(evaluator, output, point, value);
                });
        m_d.adjoint(exec, output, dual);
    }

    template <class Action>
    KOKKOS_FUNCTION void dual_rows(int q, Action const& action) const
    {
        sil::exterior::
                for_each_dual_edge(m_quadrature.point(q), [&](int face, Field const& weight) {
                    m_d.for_each(face, [&](int row, double sign) {
                        Field w = weight;
                        for (double& v : w)
                            v *= sign;
                        action(row, w);
                    });
                });
    }

    // Scalar Jacobi only needs the diagonal of the material tangent.
    // Avoid materializing either the curl table or the full tangent.
    template <class State>
    gko::matrix_data<double, gko::int32> assemble_diagonal(State const& state) const
    {
        auto const op = *this;
        auto const base = linearization(typename MemorySpace::execution_space(), state);
        Kokkos::View<double*, MemorySpace> values("Jacobi diagonal", size());
        Kokkos::parallel_for(
                "gauge diagonal",
                size() / 3,
                KOKKOS_LAMBDA(int n) {
                    double const factor = op.m_gauge_penalty * op.m_codifferential_weights(n);
                    for (int a = 0; a < op.m_codifferential_counts(n); ++a) {
                        double const v = op.m_codifferential_coefficients(n, a);
                        Kokkos::atomic_add(
                                &values(op.m_codifferential_columns(n, a)),
                                factor * v * v);
                    }
                });
        m_stencil.for_each_batch(
                m_quadrature,
                m_d,
                [&](Stencil const& stencil, int begin, int length) {
                    Kokkos::parallel_for(
                            "magnetic diagonal",
                            Kokkos::RangePolicy<
                                    typename MemorySpace::execution_space>(begin, begin + length),
                            KOKKOS_LAMBDA(int q) {
                                auto const jac = op.tangent(q, base);
                                double const w
                                        = op.m_galerkin ? op.m_quadrature.point(q).weight() : 1.;
                                stencil.for_each(
                                        q,
                                        op.m_quadrature,
                                        op.m_d,
                                        [&](typename Stencil::Entry const& e) {
                                            auto const accumulate = [&](int row,
                                                                        Field const& test) {
                                                if (row != e.row)
                                                    return;
                                                double v = 0.;
                                                for (int i = 0; i < 3; ++i)
                                                    for (int j = 0; j < 3; ++j)
                                                        v += test[i] * jac[3 * i + j] * e.weight[j];
                                                Kokkos::atomic_add(&values(row), w * v);
                                            };
                                            if (op.m_galerkin)
                                                accumulate(e.row, e.weight);
                                            else
                                                op.dual_rows(q, accumulate);
                                        });
                            });
                });
        auto const host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), values);
        gko::matrix_data<double, gko::int32> matrix(gko::dim<2>(size(), size()));
        matrix.nonzeros.reserve(size());
        for (int row = 0; row < size(); ++row)
            matrix.nonzeros.emplace_back(row, row, host(row) + diagonal(row));
        return matrix;
    }

    template <class State>
    gko::matrix_data<double, gko::int32> assemble(State const& state) const
    {
        auto op = *this;
        op.stage();
        auto const base = linearization(typename MemorySpace::execution_space(), state);
        int const radius = m_hodge.order;
        int const width = 2 * radius + 1;
        int const depth = m_quadrature.global(2) ? m_nz - 1 : width;
        int const slots = 3 * width * width * depth;
        int const nx = m_nx, ny = m_ny;
        Kokkos::View<double**, Kokkos::LayoutRight, MemorySpace>
                entries("magnetic tangent", size(), slots);
        int const period = m_quadrature.grid().cylindrical() ? m_nz - 1 : 0;
        auto const add = KOKKOS_LAMBDA(int row, int col, double value)
        {
            if ((op.is_symmetric() && col < row) || value == 0.)
                return;
            int const u = row / 3, v = col / 3;
            int const dx = v % nx - u % nx + radius, dy = v / nx % ny - u / nx % ny + radius;
            int dz = v / (nx * ny) - u / (nx * ny) + radius;
            if (period && dz >= depth)
                dz -= period;
            if (period && dz < 0)
                dz += period;
            KOKKOS_ASSERT(dx >= 0 && dx < width && dy >= 0 && dy < width && dz >= 0 && dz < depth);
            Kokkos::atomic_add(
                    &entries(row, 3 * (dx + width * (dy + width * dz)) + col % 3),
                    value);
        };
        Kokkos::parallel_for(
                "gauge matrix",
                size(),
                KOKKOS_LAMBDA(int row) {
                    add(row, row, op.diagonal(row));
                    if (row % 3 == 0) {
                        int const n = row / 3;
                        double const factor = op.m_gauge_penalty * op.m_codifferential_weights(n);
                        for (int a = 0; a < op.m_codifferential_counts(n); ++a)
                            for (int b = 0; b < op.m_codifferential_counts(n); ++b)
                                add(op.m_codifferential_columns(n, a),
                                    op.m_codifferential_columns(n, b),
                                    factor * op.m_codifferential_coefficients(n, a)
                                            * op.m_codifferential_coefficients(n, b));
                    }
                });
        Kokkos::View<double* [9], MemorySpace> jac("material tangent", m_quadrature.size());
        Kokkos::parallel_for(
                "material tangent",
                m_quadrature.size(),
                KOKKOS_LAMBDA(int q) {
                    auto const t = op.tangent(q, base);
                    double const w = op.m_galerkin ? op.m_quadrature.point(q).weight() : 1.;
                    for (int i = 0; i < 9; ++i)
                        jac(q, i) = w * t[i];
                });
        op.m_stencil
                .for_each_batch(m_quadrature, m_d, [&](Stencil const& stencil, int begin, int nq) {
                    Kokkos::parallel_for(
                            "magnetic tangent assembly",
                            nq * stencil.capacity(),
                            KOKKOS_LAMBDA(int index) {
                                int const q = begin + index % nq, a = index / nq;
                                if (a >= stencil.count(q))
                                    return;
                                auto const& e = stencil.entry(q, a);
                                if (!op.m_galerkin) {
                                    op.dual_rows(q, [&](int row, Field const& test) {
                                        double value = 0.;
                                        for (int i = 0; i < 3; ++i)
                                            for (int j = 0; j < 3; ++j)
                                                value += test[i] * jac(q, 3 * i + j) * e.weight[j];
                                        add(row, e.row, value);
                                    });
                                    return;
                                }
                                std::array<double, 3> h {};
                                for (int i = 0; i < 3; ++i)
                                    for (int j = 0; j < 3; ++j)
                                        h[j] += e.weight[i] * jac(q, 3 * i + j);
                                for (int b = 0; b < stencil.count(q); ++b) {
                                    auto const& f = stencil.entry(q, b);
                                    if (f.row < e.row)
                                        continue;
                                    double v = 0.;
                                    for (int j = 0; j < 3; ++j)
                                        v += h[j] * f.weight[j];
                                    add(e.row, f.row, v);
                                }
                            });
                });
        auto const host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), entries);
        gko::matrix_data<double, gko::int32> matrix(gko::dim<2>(size(), size()));
        for (int row = 0; row < size(); ++row)
            for (int slot = 0; slot < slots; ++slot) {
                double const v = host(row, slot);
                if (v == 0.)
                    continue;
                int const offset = slot / 3;
                int col = 3
                                  * (row / 3 + offset % width - radius
                                     + nx
                                               * (offset / width % width - radius
                                                  + ny * (offset / (width * width) - radius)))
                          + slot % 3;
                // Keep identity rows on the duplicate seam. Only physical
                // rows wrap their off-diagonal entries across the period.
                if (period && row != col) {
                    int const stride = 3 * period * nx * ny;
                    col = (col + stride) % stride;
                }
                matrix.nonzeros.emplace_back(row, col, v);
                if (is_symmetric() && row != col)
                    matrix.nonzeros.emplace_back(col, row, v);
            }
        return matrix;
    }
};
template <
        class ExecSpace,
        class MemorySpace,
        class Equations,
        class PotentialCoboundary,
        class StateView,
        class InputView,
        class OutputView>
void apply_jacobian(
        ExecSpace const& exec_space,
        MagnetostaticsOperator2D<MemorySpace, Equations, PotentialCoboundary> const& operator_model,
        StateView const& state,
        InputView input,
        OutputView output)
{
    Kokkos::parallel_for(
            "similie_magnetic_virtual_work_tangent",
            Kokkos::RangePolicy<ExecSpace>(exec_space, 0, operator_model.size()),
            KOKKOS_LAMBDA(std::size_t row) {
                output(row, 0) = operator_model.template row_action<true>(row, state, input);
            });
}

template <
        class ExecSpace,
        class MemorySpace,
        class Equations,
        class PotentialCoboundary,
        class StateView,
        class InputView,
        class OutputView>
void apply_jacobian(
        ExecSpace const& exec_space,
        MagnetostaticsOperator3D<MemorySpace, Equations, PotentialCoboundary> const& operator_model,
        StateView const& state,
        InputView input,
        OutputView output)
{
    operator_model.template action<true>(exec_space, state, input, output);
}

template <class MemorySpace, class Equations, class PotentialCoboundary, class State>
gko::matrix_data<double, gko::int32> assemble_matrix_data(
        MagnetostaticsOperator3D<MemorySpace, Equations, PotentialCoboundary> const& op,
        State const& state)
{
    return op.assemble(state);
}

template <class MemorySpace, class Equations, class PotentialCoboundary>
gko::matrix_data<double, gko::int32> assemble_matrix_data(
        MagnetostaticsOperator3D<MemorySpace, Equations, PotentialCoboundary> const& operator_model)
{
    Kokkos::View<double**, MemorySpace> state("similie_3d_linear_state", operator_model.size(), 1);
    Kokkos::deep_copy(state, 0.0);
    return assemble_matrix_data(operator_model, state);
}

template <class MemorySpace, class Equations, class PotentialCoboundary, class StateView>
gko::matrix_data<double, gko::int32> assemble_matrix_data(
        MagnetostaticsOperator2D<MemorySpace, Equations, PotentialCoboundary> const& operator_model,
        StateView const& state)
{
    std::size_t const size = operator_model.size();
    std::size_t const nx = operator_model.x_coords().extent(0);
    std::size_t const ny = operator_model.y_coords().extent(0);
    int const radius = operator_model.order();
    int const width = 2 * radius + 1;
    Kokkos::View<double**, Kokkos::LayoutRight, MemorySpace>
            coefficients("similie_magnetic_tangent_entries", size, width * width);
    Kokkos::parallel_for(
            "similie_assemble_magnetic_virtual_work_tangent",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, size),
            KOKKOS_LAMBDA(std::size_t row) {
                for (int slot = 0; slot < width * width; ++slot) {
                    int const i = static_cast<int>(row % nx) + slot % width - radius;
                    int const j = static_cast<int>(row / nx) + slot / width - radius;
                    coefficients(row, slot)
                            = (i < 0 || j < 0 || i >= nx || j >= ny)
                                      ? 0.0
                                      : operator_model.template row_action<
                                                true>(row, state, state, i + nx * j);
                }
            });
    auto const host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), coefficients);
    gko::matrix_data<double, gko::int32> matrix(gko::dim<2>(size, size));
    matrix.nonzeros.reserve(width * width * size);
    for (std::size_t row = 0; row < size; ++row)
        for (int slot = 0; slot < width * width; ++slot)
            if (host(row, slot) != 0.0)
                matrix.nonzeros.emplace_back(
                        row,
                        static_cast<int>(row % nx) + slot % width - radius
                                + nx * (static_cast<int>(row / nx) + slot / width - radius),
                        host(row, slot));
    return matrix;
}

template <class MemorySpace, class Equations, class PotentialCoboundary>
gko::matrix_data<double, gko::int32> assemble_matrix_data(
        MagnetostaticsOperator2D<MemorySpace, Equations, PotentialCoboundary> const& operator_model)
{
    Kokkos::View<double**> state("similie_2d_linear_state", operator_model.size(), 1);
    Kokkos::deep_copy(state, 0.0);
    return assemble_matrix_data(operator_model, state);
}

} // namespace magnetostatics_local

using magnetostatics_local::X;
using magnetostatics_local::Y;
using magnetostatics_local::Z;

template <class... CDim>
using MetricIndex = sil::tensor::TensorSymmetricIndex<
        sil::tensor::Covariant<sil::tensor::MetricIndex1<CDim...>>,
        sil::tensor::Covariant<sil::tensor::MetricIndex2<CDim...>>>;

using PositionIndex2D = sil::tensor::Contravariant<sil::tensor::TensorNaturalIndex<X, Y>>;

using MetricIndex2D = MetricIndex<X, Y>;

using InPlaneInductionFormIndex = sil::tensor::Covariant<magnetostatics_local::InPlaneIndex>;
using InPlaneInductionIndexSeq = sil::tensor::upper_t<
        ddc::to_type_seq_t<sil::tensor::natural_domain_t<InPlaneInductionFormIndex>>>;

template <class PotentialCoboundary, class Index, class NodeValueGetter>
double magnetic_induction_moment_from_potential_z(
        ddc::DiscreteElement<magnetostatics_local::DDimX, magnetostatics_local::DDimY> elem,
        NodeValueGetter&& node_value_z)
{
    using namespace magnetostatics_local;

    auto apply_stencil = [&](auto stencil) {
        double value = 0.0;
        ddc::host_for_each(stencil.domain(), [&](auto stencil_elem) {
            auto const potential_elem = ddc::DiscreteElement<DDimX, DDimY>(stencil_elem);
            value += stencil.mem(stencil_elem)
                     * node_value_z(
                             static_cast<std::size_t>(
                                     ddc::DiscreteElement<DDimX>(potential_elem).uid()),
                             static_cast<std::size_t>(
                                     ddc::DiscreteElement<DDimY>(potential_elem).uid()));
        });
        return value;
    };

    return apply_stencil(magnetic_induction_stencil<Index, PotentialCoboundary>(elem));
}

template <class Index, class NodeValueGetter>
double magnetic_induction_moment_from_vector_potential_3d(
        ddc::DiscreteElement<
                magnetostatics_local::DDimX,
                magnetostatics_local::DDimY,
                magnetostatics_local::DDimZ> elem,
        NodeValueGetter&& node_value)
{
    using namespace magnetostatics_local;
    using VectorPotentialIndex = typename PotentialCoboundary3D::cochain_tag;

    [[maybe_unused]] sil::tensor::TensorAccessor<VectorPotentialIndex> potential_accessor;
    auto const potential_x = potential_accessor.template access_element<X>();
    auto const potential_y = potential_accessor.template access_element<Y>();

    double value = 0.0;
    auto stencil = magnetic_induction_stencil<Index, PotentialCoboundary3D>(elem);
    ddc::host_for_each(stencil.domain(), [&](auto stencil_elem) {
        // The dense stencil domain extends past the mesh on upper faces.
        if (stencil.mem(stencil_elem) == 0.)
            return;
        auto const potential_elem = ddc::DiscreteElement<DDimX, DDimY, DDimZ>(stencil_elem);
        auto const potential_component = ddc::DiscreteElement<VectorPotentialIndex>(stencil_elem);
        int component = 2;
        if (potential_component == potential_x) {
            component = 0;
        } else if (potential_component == potential_y) {
            component = 1;
        }
        value += stencil.mem(stencil_elem)
                 * node_value(
                         static_cast<std::size_t>(
                                 ddc::DiscreteElement<DDimX>(potential_elem).uid()),
                         static_cast<std::size_t>(
                                 ddc::DiscreteElement<DDimY>(potential_elem).uid()),
                         static_cast<std::size_t>(
                                 ddc::DiscreteElement<DDimZ>(potential_elem).uid()),
                         component);
    });
    return value;
}

template <
        class ReadNodePosition,
        class ReadMu,
        class ReadNonlinearMaterial,
        class NonlinearConstitutiveLaw,
        class NodeValueGetter,
        class WriteCellOutput>
void fill_post_process_fields_on_cell_domain(
        ddc::DiscreteDomain<magnetostatics_local::DDimX, magnetostatics_local::DDimY> const&
                cell_domain,
        ddc::DiscreteDomain<magnetostatics_local::DDimX, magnetostatics_local::DDimY> const&
                node_domain,
        ReadNodePosition&& read_node_position,
        ReadMu&& read_mu,
        ReadNonlinearMaterial&& read_nonlinear_material,
        NonlinearConstitutiveLaw const& nonlinear_constitutive_law,
        NodeValueGetter&& node_value_z,
        WriteCellOutput&& write_cell_output,
        int order = 1)
{
    [[maybe_unused]] sil::tensor::TensorAccessor<PositionIndex2D> position_accessor;
    ddc::DiscreteDomain<magnetostatics_local::DDimX, magnetostatics_local::DDimY, PositionIndex2D>
            position_dom(node_domain, position_accessor.domain());
    ddc::Chunk position_alloc(position_dom, ddc::HostAllocator<double>());
    sil::tensor::Tensor position(position_alloc);

    [[maybe_unused]] sil::tensor::TensorAccessor<MetricIndex2D> metric_accessor;
    ddc::DiscreteDomain<magnetostatics_local::DDimX, magnetostatics_local::DDimY, MetricIndex2D>
            metric_dom(node_domain, metric_accessor.domain());
    ddc::Chunk metric_alloc(metric_dom, ddc::HostAllocator<double>());
    sil::tensor::Tensor metric(metric_alloc);

    using namespace magnetostatics_local;
    auto const sx
            = sil::basis_function::uniform_spans(cell_domain.extent<DDimX>(), order, [&](int i) {
                  return read_node_position(ddc::DiscreteElement<DDimX, DDimY>(i, 0))[0];
              });
    auto const sy
            = sil::basis_function::uniform_spans(cell_domain.extent<DDimY>(), order, [&](int j) {
                  return read_node_position(ddc::DiscreteElement<DDimX, DDimY>(0, j))[1];
              });
    ddc::host_for_each(node_domain, [&](auto node_elem) {
        std::array<double, 2> const coordinates = read_node_position(node_elem);
        position(node_elem, position.accessor().template access_element<X>()) = coordinates[0];
        position(node_elem, position.accessor().template access_element<Y>()) = coordinates[1];

        metric(node_elem, metric.accessor().template access_element<X, X>()) = 1.0;
        metric(node_elem, metric.accessor().template access_element<X, Y>()) = 0.0;
        metric(node_elem, metric.accessor().template access_element<Y, Y>()) = 1.0;
    });

    ddc::host_for_each(cell_domain, [&](auto elem) {
        std::array<double, InPlaneInductionFormIndex::access_size()> reduced_induction_alloc {};
        [[maybe_unused]] sil::tensor::TensorAccessor<InPlaneInductionFormIndex>
                reduced_induction_accessor;
        ddc::ChunkSpan<
                double,
                ddc::DiscreteDomain<InPlaneInductionFormIndex>,
                Kokkos::layout_right,
                Kokkos::HostSpace>
                reduced_induction_span(
                        reduced_induction_alloc.data(),
                        reduced_induction_accessor.domain());
        sil::tensor::Tensor reduced_induction(reduced_induction_span);
        reduced_induction(reduced_induction.accessor().template access_element<X>())
                = magnetic_induction_moment_from_potential_z<
                        magnetostatics_local::PotentialCoboundary2D,
                        Y>(elem, node_value_z);
        reduced_induction(reduced_induction.accessor().template access_element<Y>())
                = magnetic_induction_moment_from_potential_z<
                        magnetostatics_local::PotentialCoboundary2D,
                        X>(elem, node_value_z);

        std::array<double, InPlaneInductionFormIndex::access_size()>
                reconstructed_induction_alloc {};
        [[maybe_unused]] sil::tensor::TensorAccessor<InPlaneInductionFormIndex>
                reconstructed_induction_accessor;
        ddc::ChunkSpan<
                double,
                ddc::DiscreteDomain<InPlaneInductionFormIndex>,
                Kokkos::layout_right,
                Kokkos::HostSpace>
                reconstructed_induction_span(
                        reconstructed_induction_alloc.data(),
                        reconstructed_induction_accessor.domain());
        sil::tensor::Tensor reconstructed_induction(reconstructed_induction_span);
        sil::exterior::Reconstruction<
                InPlaneInductionIndexSeq,
                decltype(position),
                ddc::DiscreteElement<magnetostatics_local::DDimX, magnetostatics_local::DDimY>>::
        operator()(
                sil::exterior::Form(reconstructed_induction),
                sil::exterior::Cochain(reduced_induction),
                position,
                elem);

        std::array<double, 3> magnetic_induction {
                reconstructed_induction(
                        reconstructed_induction.accessor().template access_element<Y>()),
                reconstructed_induction(
                        reconstructed_induction.accessor().template access_element<X>()),
                0.0,
        };
        if (order > 1) {
            int const i = elem.template uid<DDimX>(), j = elem.template uid<DDimY>();
            sil::exterior::PatchGradient const patch {sx[i], sy[j]};
            auto const p = read_node_position(ddc::DiscreteElement<DDimX, DDimY>(i, j));
            auto const q = read_node_position(ddc::DiscreteElement<DDimX, DDimY>(i + 1, j + 1));
            auto const sample = patch.rectilinear(i, j, q[0] - p[0], q[1] - p[1], .5, .5);
            magnetic_induction = {};
            for (int a = 0; a < patch.count(); ++a) {
                double const value = node_value_z(patch.i(a), patch.j(a));
                magnetic_induction[0] += value * sample.gradient[a][1];
                magnetic_induction[1] -= value * sample.gradient[a][0];
            }
        }
        std::array<double, 3> magnetic_field {0.0, 0.0, 0.0};
        if (read_nonlinear_material(elem)) {
            magnetic_field = physics::magnetostatics::MagneticFormResponse<X, Y, Z>::euclidean()
                                     .constitutive_field(
                                             nonlinear_constitutive_law,
                                             physics::magnetostatics::NonlinearMagneticState {
                                                     sil::exterior::Form(magnetic_induction)},
                                             elem);
        } else {
            magnetic_field
                    = physics::magnetostatics::MagneticFormResponse<X, Y, Z>::euclidean()
                              .field(sil::exterior::Form(magnetic_induction), 1.0 / read_mu(elem));
        }

        write_cell_output(elem, magnetic_induction, magnetic_field);
    });
}

template <
        class ReadCellWidths,
        class ReadMu,
        class ReadNonlinearMaterial,
        class NonlinearConstitutiveLaw,
        class NodeValueGetter,
        class WriteCellOutput>
void fill_post_process_fields_on_cell_domain_3d(
        ddc::DiscreteDomain<
                magnetostatics_local::DDimX,
                magnetostatics_local::DDimY,
                magnetostatics_local::DDimZ> const& cell_domain,
        ReadCellWidths&& read_cell_widths,
        ReadMu&& read_mu,
        ReadNonlinearMaterial&& read_nonlinear_material,
        NonlinearConstitutiveLaw const& nonlinear_constitutive_law,
        NodeValueGetter&& node_value,
        WriteCellOutput&& write_cell_output)
{
    ddc::host_for_each(cell_domain, [&](auto elem) {
        std::array<double, 3> const cell_widths = read_cell_widths(elem);

        std::array<double, 3> const magnetic_induction {
                magnetic_induction_moment_from_vector_potential_3d<X>(elem, node_value)
                        / (cell_widths[1] * cell_widths[2]),
                // Sample the positive-y face used for air-gap diagnostics.
                magnetic_induction_moment_from_vector_potential_3d<
                        Y>(elem + ddc::DiscreteVector<magnetostatics_local::DDimY>(1), node_value)
                        / (cell_widths[0] * cell_widths[2]),
                magnetic_induction_moment_from_vector_potential_3d<Z>(elem, node_value)
                        / (cell_widths[0] * cell_widths[1]),
        };
        std::array<double, 3> magnetic_field {0.0, 0.0, 0.0};
        if (read_nonlinear_material(elem)) {
            magnetic_field = physics::magnetostatics::MagneticFormResponse<X, Y, Z>::euclidean()
                                     .constitutive_field(
                                             nonlinear_constitutive_law,
                                             physics::magnetostatics::NonlinearMagneticState {
                                                     sil::exterior::Form(magnetic_induction)},
                                             elem);
        } else {
            magnetic_field
                    = physics::magnetostatics::MagneticFormResponse<X, Y, Z>::euclidean()
                              .field(sil::exterior::Form(magnetic_induction), 1.0 / read_mu(elem));
        }

        write_cell_output(elem, magnetic_induction, magnetic_field);
    });
}

inline CellPostProcessFields make_cell_post_process_fields(
        std::array<double, 3> const& magnetic_induction,
        std::array<double, 3> const& magnetic_field)
{
    CellPostProcessFields cell_output {};
    cell_output.magnetic_induction = magnetic_induction;
    cell_output.magnetic_field = magnetic_field;
    double const half_trace = 0.5
                              * (magnetic_induction[0] * magnetic_field[0]
                                 + magnetic_induction[1] * magnetic_field[1]
                                 + magnetic_induction[2] * magnetic_field[2]);
    cell_output.maxwell_stress = {
            magnetic_induction[0] * magnetic_field[0] - half_trace,
            magnetic_induction[1] * magnetic_field[1] - half_trace,
            magnetic_induction[2] * magnetic_field[2] - half_trace,
            magnetic_induction[0] * magnetic_field[1],
            magnetic_induction[0] * magnetic_field[2],
            magnetic_induction[1] * magnetic_field[2],
    };
    return cell_output;
}

template <class... DDim, class FillStress, class ReadPosition, class WriteForceDensity>
    requires(sizeof...(DDim) == 2 || sizeof...(DDim) == 3)
void fill_force_density_on_cell_domain(
        ddc::DiscreteDomain<DDim...> const& cell_domain,
        FillStress&& fill_stress,
        ReadPosition&& read_position,
        WriteForceDensity&& write_force_density)
{
    using StressRowIndex = sil::tensor::Covariant<
            sil::tensor::TensorNaturalIndex<typename DDim::continuous_dimension_type...>>;
    using StressMetricIndex = MetricIndex<typename DDim::continuous_dimension_type...>;
    using StressPositionIndex = sil::tensor::Contravariant<
            sil::tensor::TensorNaturalIndex<typename DDim::continuous_dimension_type...>>;
    using ForceDensityIndex = physics::magnetostatics::ForceDensityIndex<X, Y, Z>;
    using ScalarIndex = sil::tensor::Covariant<sil::tensor::ScalarIndex>;

    [[maybe_unused]] sil::tensor::TensorAccessor<ForceDensityIndex> force_density_accessor;
    ddc::DiscreteDomain<DDim..., ForceDensityIndex>
            force_density_dom(cell_domain, force_density_accessor.domain());
    ddc::Chunk force_density_alloc(force_density_dom, ddc::HostAllocator<double>());
    sil::tensor::Tensor force_density_tensor(force_density_alloc);

    [[maybe_unused]] sil::tensor::TensorAccessor<StressMetricIndex> metric_accessor;
    ddc::DiscreteDomain<DDim..., StressMetricIndex>
            metric_dom(cell_domain, metric_accessor.domain());
    ddc::Chunk metric_alloc(metric_dom, ddc::HostAllocator<double>());
    sil::tensor::Tensor metric(metric_alloc);

    [[maybe_unused]] sil::tensor::TensorAccessor<StressPositionIndex> position_accessor;
    ddc::DiscreteDomain<DDim..., StressPositionIndex>
            position_dom(cell_domain, position_accessor.domain());
    ddc::Chunk position_alloc(position_dom, ddc::HostAllocator<double>());
    sil::tensor::Tensor position(position_alloc);

    [[maybe_unused]] sil::tensor::TensorAccessor<StressRowIndex> one_form_accessor;
    ddc::DiscreteDomain<DDim..., StressRowIndex>
            one_form_dom(cell_domain, one_form_accessor.domain());
    ddc::Chunk one_form_alloc(one_form_dom, ddc::HostAllocator<double>());
    sil::tensor::Tensor one_form_tensor(one_form_alloc);
    ddc::Chunk stress_form_alloc(one_form_dom, ddc::HostAllocator<double>());
    sil::tensor::Tensor stress_form(stress_form_alloc);

    [[maybe_unused]] sil::tensor::TensorAccessor<ScalarIndex> scalar_accessor;
    ddc::DiscreteDomain<DDim..., ScalarIndex> scalar_dom(cell_domain, scalar_accessor.domain());
    ddc::Chunk scalar_alloc(scalar_dom, ddc::HostAllocator<double>());
    sil::tensor::Tensor scalar_tensor(scalar_alloc);

    ddc::host_for_each(cell_domain, [&](auto elem) {
        std::array<double, sizeof...(DDim)> const coordinates = read_position(elem);
        position(elem, position.accessor().template access_element<X>()) = coordinates[0];
        position(elem, position.accessor().template access_element<Y>()) = coordinates[1];

        metric(elem, metric.accessor().template access_element<X, X>()) = 1.0;
        metric(elem, metric.accessor().template access_element<X, Y>()) = 0.0;
        metric(elem, metric.accessor().template access_element<Y, Y>()) = 1.0;
        if constexpr (sizeof...(DDim) == 3) {
            position(elem, position.accessor().template access_element<Z>()) = coordinates[2];
            metric(elem, metric.accessor().template access_element<X, Z>()) = 0.0;
            metric(elem, metric.accessor().template access_element<Y, Z>()) = 0.0;
            metric(elem, metric.accessor().template access_element<Z, Z>()) = 1.0;
        }
    });

    auto staged_codifferential = sil::exterior::
            make_staged_codifferential<StressMetricIndex, StressRowIndex, StressRowIndex>(
                    Kokkos::DefaultHostExecutionSpace(),
                    sil::exterior::Cochain(one_form_tensor),
                    metric,
                    position);

    sil::exterior::StagedOperator<sil::exterior::Reduction<
            ddc::TypeSeq<StressRowIndex>,
            decltype(position),
            ddc::DiscreteElement<DDim...>>>
            reduce_stress {
                    Kokkos::DefaultHostExecutionSpace(),
                    sil::exterior::Cochain(one_form_tensor),
                    sil::exterior::Form(stress_form),
                    position};

    auto fill_force_component = [&](auto select_components, auto assign_output) {
        ddc::host_for_each(cell_domain, [&](auto elem) {
            std::array<double, 6> const stress = fill_stress(elem);
            std::array<double, sizeof...(DDim)> const one_form = select_components(stress);
            stress_form(elem, stress_form.accessor().template access_element<X>()) = one_form[0];
            stress_form(elem, stress_form.accessor().template access_element<Y>()) = one_form[1];
            if constexpr (sizeof...(DDim) == 3)
                stress_form(elem, stress_form.accessor().template access_element<Z>())
                        = one_form[2];
        });
        reduce_stress(sil::exterior::Cochain(one_form_tensor), sil::exterior::Form(stress_form));
        staged_codifferential(
                sil::exterior::Cochain(scalar_tensor),
                sil::exterior::Cochain(one_form_tensor));
        ddc::host_for_each(cell_domain, [&](auto elem) {
            assign_output(elem, -scalar_tensor(elem, ddc::DiscreteElement<ScalarIndex>(0)));
        });
    };

    fill_force_component(
            [](std::array<double, 6> const& stress) {
                if constexpr (sizeof...(DDim) == 3)
                    return std::array<double, 3> {stress[0], stress[3], stress[4]};
                else
                    return std::array<double, 2> {stress[0], stress[3]};
            },
            [&](auto elem, double value) {
                force_density_tensor(
                        elem,
                        force_density_tensor.accessor().template access_element<X>())
                        = value;
            });
    fill_force_component(
            [](std::array<double, 6> const& stress) {
                if constexpr (sizeof...(DDim) == 3)
                    return std::array<double, 3> {stress[3], stress[1], stress[5]};
                else
                    return std::array<double, 2> {stress[3], stress[1]};
            },
            [&](auto elem, double value) {
                force_density_tensor(
                        elem,
                        force_density_tensor.accessor().template access_element<Y>())
                        = value;
            });
    fill_force_component(
            [](std::array<double, 6> const& stress) {
                if constexpr (sizeof...(DDim) == 3)
                    return std::array<double, 3> {stress[4], stress[5], stress[2]};
                else
                    return std::array<double, 2> {stress[4], stress[5]};
            },
            [&](auto elem, double value) {
                force_density_tensor(
                        elem,
                        force_density_tensor.accessor().template access_element<Z>())
                        = value;
            });

    ddc::host_for_each(cell_domain, [&](auto elem) {
        write_force_density(
                elem,
                std::array<double, 3> {
                        force_density_tensor(
                                elem,
                                force_density_tensor.accessor().template access_element<X>()),
                        force_density_tensor(
                                elem,
                                force_density_tensor.accessor().template access_element<Y>()),
                        force_density_tensor(
                                elem,
                                force_density_tensor.accessor().template access_element<Z>()),
                });
    });
}

inline void fill_force_density_on_quadrilateral_grid(
        sil::onelab_interface::gmsh::StructuredGrid2D const& grid,
        std::vector<CellPostProcessFields>& cell_outputs)
{
    auto const cell_domain = ddc::DiscreteDomain<
            magnetostatics_local::DDimX,
            magnetostatics_local::DDimY>(
            ddc::DiscreteElement<magnetostatics_local::DDimX, magnetostatics_local::DDimY>(0, 0),
            ddc::DiscreteVector<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY>(grid.ncell_x(), grid.ncell_y()));
    fill_force_density_on_cell_domain(
            cell_domain,
            [&](auto elem) {
                std::size_t const i = static_cast<std::size_t>(
                        ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                std::size_t const j = static_cast<std::size_t>(
                        ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                return cell_outputs[grid.cell_index(i, j)].maxwell_stress;
            },
            [&](auto elem) {
                std::size_t const i = static_cast<std::size_t>(
                        ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                std::size_t const j = static_cast<std::size_t>(
                        ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                return std::array<double, 2> {
                        grid.cell_center_x(i),
                        grid.cell_center_y(j),
                };
            },
            [&](auto elem, std::array<double, 3> const& force_density) {
                std::size_t const i = static_cast<std::size_t>(
                        ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                std::size_t const j = static_cast<std::size_t>(
                        ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                cell_outputs[grid.cell_index(i, j)].force_density = force_density;
            });
}

inline void fill_force_density_on_hexahedral_grid(
        sil::onelab_interface::gmsh::StructuredGrid3D const& grid,
        std::vector<CellPostProcessFields>& cell_outputs)
{
    using magnetostatics_local::DDimX;
    using magnetostatics_local::DDimY;
    using magnetostatics_local::DDimZ;
    ddc::DiscreteDomain<DDimX, DDimY, DDimZ> const cell_domain(
            ddc::DiscreteElement<DDimX, DDimY, DDimZ>(0, 0, 0),
            ddc::DiscreteVector<
                    DDimX,
                    DDimY,
                    DDimZ>(grid.ncell_x(), grid.ncell_y(), grid.ncell_z()));
    fill_force_density_on_cell_domain(
            cell_domain,
            [&](ddc::DiscreteElement<DDimX, DDimY, DDimZ> const& elem) {
                return cell_outputs[grid.cell_index(
                                            ddc::DiscreteElement<DDimX>(elem).uid(),
                                            ddc::DiscreteElement<DDimY>(elem).uid(),
                                            ddc::DiscreteElement<DDimZ>(elem).uid())]
                        .maxwell_stress;
            },
            [&](ddc::DiscreteElement<DDimX, DDimY, DDimZ> const& elem) {
                return std::array<double, 3> {
                        grid.cell_center_x(ddc::DiscreteElement<DDimX>(elem).uid()),
                        grid.cell_center_y(ddc::DiscreteElement<DDimY>(elem).uid()),
                        grid.cell_center_z(ddc::DiscreteElement<DDimZ>(elem).uid())};
            },
            [&](ddc::DiscreteElement<DDimX, DDimY, DDimZ> const& elem,
                std::array<double, 3> const& force_density) {
                cell_outputs[grid.cell_index(
                                     ddc::DiscreteElement<DDimX>(elem).uid(),
                                     ddc::DiscreteElement<DDimY>(elem).uid(),
                                     ddc::DiscreteElement<DDimZ>(elem).uid())]
                        .force_density
                        = force_density;
            });
}

// Physical diagnostic densities are reduced on selected oriented grid faces.
// The 2D model is extruded by length_z for surface diagnostics; its current
// remains a cross-section integral, exactly as in the 3D model.
struct DiagnosticQuantity
{
};

template <class Grid>
void integrate_diagnostics(
        Grid const& grid,
        Inputs const& inputs,
        std::vector<CellInputFields> const& cell_inputs,
        std::vector<CellPostProcessFields> const& cell_outputs,
        Result& result,
        std::vector<sil::exterior::MappedCell3D> const& geometry = {})
{
    using DDimX = magnetostatics_local::DDimX;
    using DDimY = magnetostatics_local::DDimY;
    using DDimZ = magnetostatics_local::DDimZ;
    using First = sil::tensor::Covariant<sil::tensor::TensorNaturalIndex<X, Y, Z>>;
    using Second
            = sil::tensor::Covariant<sil::tensor::prime<sil::tensor::TensorNaturalIndex<X, Y, Z>>>;
    using FormIndex = sil::tensor::TensorAntisymmetricIndex<First, Second>;
    using PositionIndex = magnetostatics_local::PositionIndex3D;
    using Face = sil::exterior::Simplex<2, DDimX, DDimY, DDimZ>;
    using Chain = sil::exterior::Chain<Face>;
    constexpr bool planar = std::is_same_v<Grid, sil::onelab_interface::gmsh::StructuredGrid2D>;
    std::vector<double> const z_coords = [&] {
        if constexpr (planar)
            return std::vector<double> {grid.z_value, grid.z_value + inputs.length_z};
        else
            return grid.z_coords;
    }();
    ddc::DiscreteDomain<DDimX, DDimY, DDimZ> const
            nodes(ddc::DiscreteElement<DDimX, DDimY, DDimZ>(0, 0, 0),
                  ddc::DiscreteVector<DDimX, DDimY, DDimZ>(grid.nx(), grid.ny(), z_coords.size()));
    [[maybe_unused]] sil::tensor::TensorAccessor<PositionIndex> position_accessor;
    ddc::Chunk position_alloc(
            ddc::DiscreteDomain<
                    DDimX,
                    DDimY,
                    DDimZ,
                    PositionIndex>(nodes, position_accessor.domain()),
            ddc::HostAllocator<double>());
    sil::tensor::Tensor position(position_alloc);
    ddc::host_for_each(nodes, [&](ddc::DiscreteElement<DDimX, DDimY, DDimZ> elem) {
        position(elem, position.accessor().template access_element<X>())
                = grid.x_coords[elem.uid<DDimX>()];
        position(elem, position.accessor().template access_element<Y>())
                = grid.y_coords[elem.uid<DDimY>()];
        position(elem, position.accessor().template access_element<Z>())
                = z_coords[elem.uid<DDimZ>()];
    });
    // Quantities: current, flux, area, traction x/y/z, traction magnitude.
    ddc::DiscreteDomain<DiagnosticQuantity> const quantities(
            ddc::DiscreteElement<DiagnosticQuantity>(0),
            ddc::DiscreteVector<DiagnosticQuantity>(7));
    [[maybe_unused]] sil::tensor::TensorAccessor<FormIndex> form_accessor;
    ddc::Chunk forms_alloc(
            ddc::DiscreteDomain<
                    DDimX,
                    DDimY,
                    DDimZ,
                    DiagnosticQuantity,
                    FormIndex>(nodes, quantities, form_accessor.domain()),
            ddc::HostAllocator<double>());
    sil::tensor::Tensor forms(forms_alloc);
    ddc::parallel_fill(forms, 0.0);
    Chain
    current(Kokkos::View<
                    Face*,
                    Kokkos::HostSpace>("current_section", grid.ncell_x() * grid.ncell_y()),
            std::size_t(0));
    Chain
    surface(Kokkos::View<Face*, Kokkos::HostSpace>("diagnostic_surface", cell_outputs.size()),
            std::size_t(0));
    std::vector<DiagnosticFaceSample> face_samples;
    std::size_t const current_k = planar ? 0 : (z_coords.size() - 1) / 2;
    for (std::size_t k = 0; k + 1 < z_coords.size(); ++k) {
        for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
            for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                std::size_t const cell = [&] {
                    if constexpr (planar)
                        return grid.cell_index(i, j);
                    else
                        return grid.cell_index(i, j, k);
                }();
                int const tag = grid.ordered_cells[cell].physical_tag;
                // Pull the diagnostic two-forms back to the logical faces.
                double cross_section = 1., surface_scale = 1.;
                double sample_x = grid.cell_center_x(i),
                       sample_z = planar ? z_coords.front() : .5 * (z_coords[k] + z_coords[k + 1]);
                if (!geometry.empty()) {
                    auto const face_map = geometry
                            [cell]({.5, 1., .5}, {1., grid.y_coords[j + 1] - grid.y_coords[j], 1.});
                    sample_x = face_map.position[0];
                    sample_z = face_map.position[2];
                    surface_scale = face_map.cofactor[1][1];
                    cross_section
                            = -geometry
                                       [cell]({.5, .5, 0.},
                                              {1., grid.y_coords[j + 1] - grid.y_coords[j], 1.})
                                               .cofactor[2][2];
                }
                ddc::DiscreteElement<DDimX, DDimY, DDimZ> const origin(i, j, k);
                if (k == current_k && has_tag(inputs.positive_electrical_conductor_tags, tag)) {
                    current += Face(origin, ddc::DiscreteVector<DDimX, DDimY, DDimZ>(1, 1, 0));
                    forms(origin,
                          ddc::DiscreteElement<DiagnosticQuantity>(0),
                          forms.accessor().template access_element<X, Y>())
                            = cross_section * cell_inputs[cell].current_density[2];
                }
                if (!has_tag(inputs.diagnostic_region_tags, tag))
                    continue;
                if (j + 1 < grid.ncell_y()) {
                    std::size_t const neighbor = [&] {
                        if constexpr (planar)
                            return grid.cell_index(i, j + 1);
                        else
                            return grid.cell_index(i, j + 1, k);
                    }();
                    if (has_tag(inputs.diagnostic_region_tags,
                                grid.ordered_cells[neighbor].physical_tag))
                        continue;
                }
                ddc::DiscreteElement<DDimX, DDimY, DDimZ> const upper(i, j + 1, k);
                // dz ^ dx has the positive-y normal, opposite to dx ^ dz.
                Face const face(upper, ddc::DiscreteVector<DDimX, DDimY, DDimZ>(1, 0, 1), true);
                surface += face;
                std::array<double, 3> const traction = traction_on_positive_y_face(
                        cell_outputs[cell].magnetic_induction,
                        cell_outputs[cell].magnetic_field);
                auto set_density = [&](std::size_t quantity, double value) {
                    // Store the canonical dx ^ dz coefficient of value dz ^ dx.
                    forms(upper,
                          ddc::DiscreteElement<DiagnosticQuantity>(quantity),
                          forms.accessor().template access_element<X, Z>())
                            = -surface_scale * value;
                };
                set_density(1, cell_outputs[cell].magnetic_induction[1]);
                set_density(2, 1.0);
                set_density(3, traction[0]);
                set_density(4, traction[1]);
                set_density(5, traction[2]);
                set_density(
                        6,
                        std::sqrt(
                                traction[0] * traction[0] + traction[1] * traction[1]
                                + traction[2] * traction[2]));
                face_samples.push_back(
                        DiagnosticFaceSample {
                                .x = sample_x,
                                .z = sample_z,
                                .measure = sil::exterior::integrate<ddc::TypeSeq<First, Second>>(
                                        sil::exterior::Form(
                                                forms[ddc::DiscreteElement<DiagnosticQuantity>(2)]),
                                        position,
                                        face),
                                .traction = traction});
            }
        }
    }
    auto integral = [&](std::size_t quantity, Chain const& chain) {
        return sil::exterior::integrate<ddc::TypeSeq<First, Second>>(
                Kokkos::DefaultHostExecutionSpace(),
                sil::exterior::Form(forms[ddc::DiscreteElement<DiagnosticQuantity>(quantity)]),
                position,
                chain);
    };
    result.num_current_cells = current.size();
    result.num_diagnostic_faces = surface.size();
    result.diagnostic_current_integral = integral(0, current);
    result.diagnostic_flux_integral = integral(1, surface);
    result.diagnostic_surface_measure = integral(2, surface);
    result.diagnostic_traction_integral
            = {integral(3, surface), integral(4, surface), integral(5, surface)};
    result.diagnostic_traction_magnitude_integral = integral(6, surface);
    apply_x_mirror_symmetry_projection_to_traction_integral(face_samples, result);
}

inline void write_results_view(
        std::filesystem::path const& output_view_file,
        sil::onelab_interface::gmsh::StructuredGrid2D const& grid,
        std::vector<CellInputFields> const& cell_inputs,
        std::vector<CellPostProcessFields> const& cell_outputs,
        std::vector<double> const& magnetic_vector_potential)
{
    std::ofstream stream(output_view_file);
    if (!stream.is_open()) {
        throw std::runtime_error("failed to open output view file: " + output_view_file.string());
    }

    stream << "View \"SimiLie linear magnetostatics permeability\" {\n";
    for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
        for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
            auto const& cell_input = cell_inputs[grid.cell_index(i, j)];
            stream << "SP(" << grid.cell_center_x(i) << "," << grid.cell_center_y(j) << ","
                   << grid.z_value << "){" << cell_input.mu << "};\n";
        }
    }
    stream << "};\n";

    stream << "View \"SimiLie linear magnetostatics current density\" {\n";
    for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
        for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
            auto const& cell_input = cell_inputs[grid.cell_index(i, j)];
            stream << "VP(" << grid.cell_center_x(i) << "," << grid.cell_center_y(j) << ","
                   << grid.z_value << "){" << cell_input.current_density[0] << ","
                   << cell_input.current_density[1] << "," << cell_input.current_density[2]
                   << "};\n";
        }
    }
    stream << "};\n";

    stream << "View \"SimiLie linear magnetostatics magnetic induction\" {\n";
    for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
        for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
            auto const& cell_output = cell_outputs[grid.cell_index(i, j)];
            stream << "VP(" << grid.cell_center_x(i) << "," << grid.cell_center_y(j) << ","
                   << grid.z_value << "){" << cell_output.magnetic_induction[0] << ","
                   << cell_output.magnetic_induction[1] << "," << cell_output.magnetic_induction[2]
                   << "};\n";
        }
    }
    stream << "};\n";

    stream << "View \"SimiLie linear magnetostatics magnetic field\" {\n";
    for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
        for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
            auto const& cell_output = cell_outputs[grid.cell_index(i, j)];
            stream << "VP(" << grid.cell_center_x(i) << "," << grid.cell_center_y(j) << ","
                   << grid.z_value << "){" << cell_output.magnetic_field[0] << ","
                   << cell_output.magnetic_field[1] << "," << cell_output.magnetic_field[2]
                   << "};\n";
        }
    }
    stream << "};\n";

    auto write_stress_view = [&](std::string_view view_name, std::size_t component) {
        stream << "View \"" << view_name << "\" {\n";
        for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
            for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                auto const& cell_output = cell_outputs[grid.cell_index(i, j)];
                stream << "SP(" << grid.cell_center_x(i) << "," << grid.cell_center_y(j) << ","
                       << grid.z_value << "){" << cell_output.maxwell_stress[component] << "};\n";
            }
        }
        stream << "};\n";
    };
    write_stress_view("SimiLie linear magnetostatics Maxwell stress xx", 0);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress yy", 1);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress zz", 2);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress xy", 3);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress xz", 4);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress yz", 5);

    stream << "View \"SimiLie linear magnetostatics force density\" {\n";
    for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
        for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
            auto const& cell_output = cell_outputs[grid.cell_index(i, j)];
            stream << "VP(" << grid.cell_center_x(i) << "," << grid.cell_center_y(j) << ","
                   << grid.z_value << "){" << cell_output.force_density[0] << ","
                   << cell_output.force_density[1] << "," << cell_output.force_density[2] << "};\n";
        }
    }
    stream << "};\n";

    stream << "View \"SimiLie linear magnetostatics magnetic vector potential\" {\n";
    for (std::size_t j = 0; j < grid.ny(); ++j) {
        for (std::size_t i = 0; i < grid.nx(); ++i) {
            std::size_t const node_index = grid.node_index(i, j);
            stream << "VP(" << grid.x_coords[i] << "," << grid.y_coords[j] << "," << grid.z_value
                   << "){0,0," << magnetic_vector_potential[3 * node_index + 2] << "};\n";
        }
    }
    stream << "};\n";
}

// Signed integral of J_z against each trial function. Pairing these weights
// with the potential coefficients gives the winding integral for either formulation.
inline std::vector<double> winding_load(
        sil::onelab_interface::gmsh::StructuredGrid2D const& grid,
        std::vector<CellInputFields> const& cell_inputs,
        std::vector<sil::basis_function::IndexedSpan> const& sx,
        std::vector<sil::basis_function::IndexedSpan> const& sy)
{
    std::vector<double> load(grid.nx() * grid.ny(), 0.);
    for (int j = 0; j < grid.ncell_y(); ++j)
        for (int i = 0; i < grid.ncell_x(); ++i) {
            double const current = cell_inputs[grid.cell_index(i, j)].current_density[2];
            if (current == 0.)
                continue;
            double const area = (grid.x_coords[i + 1] - grid.x_coords[i])
                                * (grid.y_coords[j + 1] - grid.y_coords[j]);
            auto const wx = sx[i].mean(i), wy = sy[j].mean(j);
            for (int b = 0; b <= sy[j].degree; ++b)
                for (int a = 0; a <= sx[i].degree; ++a) {
                    int const u = sx[i].first + a, v = sy[j].first + b;
                    load[grid.node_index(u, v)] += area * current * wx[a] * wy[b];
                }
        }
    return load;
}

template <class Logger>
Result run_on_quadrilateral_grid(
        std::filesystem::path const& output_view_file,
        Inputs const& inputs,
        solvers::StrongFormulationSolverSettings const& solver_settings,
        sil::onelab_interface::gmsh::QuadrilateralMesh const& mesh,
        Logger&& logger)
{
    SIMILIE_DEBUG_LOG("similie_onelab_linear_magnetostatics_run_on_quadrilateral_grid");
    sil::onelab_interface::gmsh::StructuredGrid2D const grid
            = sil::onelab_interface::gmsh::build_structured_grid(mesh);
    log_info(
            logger,
            "SimiLie structured rectilinear quadrilateral mesh validated ("
                    + std::to_string(grid.ordered_nodes.size()) + " nodes, dimensions="
                    + std::to_string(grid.nx()) + "x" + std::to_string(grid.ny()) + ")");

    Result result;
    result.topology = "quadrilateral";
    result.node_count = grid.ordered_nodes.size();
    result.mesh_dimensions = {grid.nx(), grid.ny(), 1};
    result.num_cells = grid.ncell_x() * grid.ncell_y();

    std::vector<CellInputFields> cell_inputs(result.num_cells);
    for (std::size_t cell_index = 0; cell_index < result.num_cells; ++cell_index) {
        CellInputFields field {
                .mu = inputs.mu0,
                .current_density = {0.0, 0.0, 0.0},
                .nonlinear_material = false,
        };
        int const physical_tag = grid.ordered_cells[cell_index].physical_tag;
        if (has_tag(inputs.magnetic_material_tags, physical_tag)) {
            field.mu = inputs.core_mu;
            field.nonlinear_material = inputs.use_nonlinear_magnetic_material;
            ++result.num_core_cells;
        } else if (has_tag(inputs.positive_electrical_conductor_tags, physical_tag)) {
            field.current_density[2] = inputs.current_density_magnitude_z;
            ++result.num_coil_cells;
        } else if (has_tag(inputs.negative_electrical_conductor_tags, physical_tag)) {
            field.current_density[2] = -inputs.current_density_magnitude_z;
            ++result.num_coil_cells;
        } else {
            ++result.num_air_cells;
        }
        cell_inputs[cell_index] = field;
    }

    Kokkos::View<double*> x_coords("similie_x_coords", grid.nx());
    Kokkos::View<double*> y_coords("similie_y_coords", grid.ny());
    auto x_coords_host = Kokkos::create_mirror_view(x_coords);
    auto y_coords_host = Kokkos::create_mirror_view(y_coords);
    for (std::size_t i = 0; i < grid.nx(); ++i) {
        x_coords_host(i) = grid.x_coords[i];
    }
    for (std::size_t j = 0; j < grid.ny(); ++j) {
        y_coords_host(j) = grid.y_coords[j];
    }
    Kokkos::deep_copy(x_coords, x_coords_host);
    Kokkos::deep_copy(y_coords, y_coords_host);

    std::size_t const num_nodes = grid.nx() * grid.ny();
    Kokkos::View<double**> rhs("similie_rhs", num_nodes, 1);
    Kokkos::View<double**> magnetic_vector_potential_z_view("similie_Az", num_nodes, 1);
    int const order = sil::basis_function::degree(inputs.reconstruction);
    auto const sx = sil::basis_function::uniform_spans(grid.ncell_x(), order, x_coords_host);
    auto const sy = sil::basis_function::uniform_spans(grid.ncell_y(), order, y_coords_host);
    std::vector<double> const load = winding_load(grid, cell_inputs, sx, sy);
    auto rhs_host = Kokkos::create_mirror_view(rhs);
    if (solver_settings.criterion != solvers::Criterion::PotentialTemporalDerivative) {
        if (inputs.formulation == sil::exterior::Formulation::StrongFormulation) {
            for (int j = 0; j < grid.ncell_y(); ++j)
                for (int i = 0; i < grid.ncell_x(); ++i) {
                    double const current = cell_inputs[grid.cell_index(i, j)].current_density[2];
                    if (current == 0.)
                        continue;
                    double const area = (grid.x_coords[i + 1] - grid.x_coords[i])
                                        * (grid.y_coords[j + 1] - grid.y_coords[j]);
                    for (int v = j; v <= j + 1; ++v)
                        for (int u = i; u <= i + 1; ++u)
                            if (u > 0 && u < grid.ncell_x() && v > 0 && v < grid.ncell_y())
                                rhs_host(grid.node_index(u, v), 0) += .25 * area * current;
                }
        } else {
            for (int j = 1; j < grid.ncell_y(); ++j)
                for (int i = 1; i < grid.ncell_x(); ++i) {
                    std::size_t const node = grid.node_index(i, j);
                    rhs_host(node, 0) = load[node];
                }
        }
    }
    Kokkos::deep_copy(rhs, rhs_host);
    log_info(logger, "SimiLie right-hand side assembled");

    using memory_space = typename Kokkos::DefaultExecutionSpace::memory_space;
    magnetostatics_local::scalar_tensor_alloc_type<memory_space> mu_alloc(
            ddc::DiscreteDomain<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY,
                    magnetostatics_local::ScalarPotentialIndex>(
                    ddc::DiscreteDomain<magnetostatics_local::DDimX, magnetostatics_local::DDimY>(
                            ddc::DiscreteElement<
                                    magnetostatics_local::DDimX,
                                    magnetostatics_local::DDimY>(0, 0),
                            ddc::DiscreteVector<
                                    magnetostatics_local::DDimX,
                                    magnetostatics_local::DDimY>(grid.nx(), grid.ny())),
                    sil::tensor::TensorAccessor<magnetostatics_local::ScalarPotentialIndex>()
                            .domain()),
            ddc::KokkosAllocator<double, memory_space>());
    magnetostatics_local::ScalarPotentialTensor2D<memory_space> mu_tensor(mu_alloc);
    magnetostatics_local::scalar_tensor_alloc_type<memory_space> ferromagnetic_material_alloc(
            ddc::DiscreteDomain<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY,
                    magnetostatics_local::ScalarPotentialIndex>(
                    ddc::DiscreteDomain<magnetostatics_local::DDimX, magnetostatics_local::DDimY>(
                            ddc::DiscreteElement<
                                    magnetostatics_local::DDimX,
                                    magnetostatics_local::DDimY>(0, 0),
                            ddc::DiscreteVector<
                                    magnetostatics_local::DDimX,
                                    magnetostatics_local::DDimY>(grid.nx(), grid.ny())),
                    sil::tensor::TensorAccessor<magnetostatics_local::ScalarPotentialIndex>()
                            .domain()),
            ddc::KokkosAllocator<double, memory_space>());
    magnetostatics_local::ScalarPotentialTensor2D<memory_space> ferromagnetic_material_tensor(
            ferromagnetic_material_alloc);
    auto mu_host = Kokkos::create_mirror_view(mu_alloc.allocation_kokkos_view());
    auto ferromagnetic_material_host
            = Kokkos::create_mirror_view(ferromagnetic_material_alloc.allocation_kokkos_view());
    for (std::size_t j = 0; j < grid.ny(); ++j) {
        for (std::size_t i = 0; i < grid.nx(); ++i) {
            if (inputs.formulation == sil::exterior::Formulation::StrongFormulation || order == 3) {
                auto const& cell = cell_inputs
                        [grid.cell_index(std::min(i, grid.nx() - 2), std::min(j, grid.ny() - 2))];
                mu_host(i, j, 0) = cell.mu;
                ferromagnetic_material_host(i, j, 0) = cell.nonlinear_material ? 1. : 0.;
                continue;
            }
            double accumulated_mu = 0.0;
            double accumulated_ferromagnetic_material = 0.0;
            std::size_t count = 0;
            for (int dj = -1; dj <= 0; ++dj) {
                for (int di = -1; di <= 0; ++di) {
                    std::ptrdiff_t const ci = static_cast<std::ptrdiff_t>(i) + di;
                    std::ptrdiff_t const cj = static_cast<std::ptrdiff_t>(j) + dj;
                    if (ci < 0 || cj < 0 || ci >= static_cast<std::ptrdiff_t>(grid.ncell_x())
                        || cj >= static_cast<std::ptrdiff_t>(grid.ncell_y())) {
                        continue;
                    }
                    CellInputFields const& cell_input = cell_inputs[grid.cell_index(
                            static_cast<std::size_t>(ci),
                            static_cast<std::size_t>(cj))];
                    accumulated_mu += cell_input.mu;
                    accumulated_ferromagnetic_material
                            += (cell_input.nonlinear_material ? 1.0 : 0.0);
                    ++count;
                }
            }
            mu_host(i, j, 0)
                    = count == 0 ? inputs.mu0 : accumulated_mu / static_cast<double>(count);
            ferromagnetic_material_host(i, j, 0)
                    = count == 0 ? 0.0
                                 : accumulated_ferromagnetic_material / static_cast<double>(count);
        }
    }
    Kokkos::deep_copy(mu_alloc.allocation_kokkos_view(), mu_host);
    Kokkos::deep_copy(
            ferromagnetic_material_alloc.allocation_kokkos_view(),
            ferromagnetic_material_host);

    auto solve_with_equations = [&](auto equations) {
        SIMILIE_DEBUG_LOG("similie_onelab_linear_magnetostatics_build_operator_2d");
        auto const operator_model = magnetostatics_local::MagnetostaticsOperator2D<
                memory_space,
                decltype(equations),
                magnetostatics_local::PotentialCoboundary2D>(
                equations,
                x_coords,
                y_coords,
                solver_settings.criterion,
                order,
                inputs.formulation);
        log_info(logger, solve_start_message(solver_settings.use_matrix_free));
        auto settings = solver_settings;
        // Higher-degree stiffness matrices have a wider normalized spectrum.
        if (order > 1)
            settings.multigrid_relaxation_factor = 0.4;
        result.solver_diagnostics = solvers::minimize_strong_formulation_residual(
                Kokkos::DefaultExecutionSpace(),
                operator_model,
                rhs,
                magnetic_vector_potential_z_view,
                settings);
        log_info(
                logger,
                solve_finished_message(
                        solver_settings.use_matrix_free,
                        result.solver_diagnostics.duration));
    };
    if (inputs.use_nonlinear_magnetic_material) {
        validate_nonlinear_bh_curve(inputs.nonlinear_bh_curve);
        using curve_type = physics::magnetostatics::InterpolatedNonlinearBHCurve<64>;
        auto const nonlinear_bh_curve = curve_type(
                magnetostatics_local::to_padded_std_array<64>(inputs.nonlinear_b_samples),
                magnetostatics_local::to_padded_std_array<64>(inputs.nonlinear_h_samples),
                inputs.nonlinear_b_samples.size());
        auto const hamiltonian = magnetostatics_local::MaterialMagnetostaticsHamiltonian(
                mu_tensor,
                ferromagnetic_material_tensor,
                nonlinear_bh_curve);
        solve_with_equations(hamiltonian);
    } else {
        auto const hamiltonian
                = magnetostatics_local::LinearMagnetostaticsHamiltonian<decltype(mu_tensor)>(
                        mu_tensor);
        solve_with_equations(physics::HamiltonEquations {hamiltonian});
    }

    auto magnetic_vector_potential_z_host = Kokkos::
            create_mirror_view_and_copy(Kokkos::HostSpace(), magnetic_vector_potential_z_view);
    std::vector<double> magnetic_vector_potential(3 * num_nodes, 0.0);
    for (std::size_t j = 0; j < grid.ny(); ++j) {
        for (std::size_t i = 0; i < grid.nx(); ++i) {
            std::size_t const node_index = grid.node_index(i, j);
            result.potential_current_integral += inputs.length_z * load[node_index]
                                                 * magnetic_vector_potential_z_host(node_index, 0);
            int const u = std::min(i, grid.ncell_x() - 1), v = std::min(j, grid.ncell_y() - 1);
            sil::exterior::PatchGradient const patch {sx[u], sy[v]};
            magnetic_vector_potential[3 * node_index + 2] = patch.interpolate(
                    [&](int a, int b) {
                        return magnetic_vector_potential_z_host(grid.node_index(a, b), 0);
                    },
                    u,
                    v,
                    i - u,
                    j - v);
        }
    }

    for (double value : magnetic_vector_potential) {
        result.max_abs_potential = std::max(result.max_abs_potential, std::abs(value));
    }
    log_info(logger, "SimiLie starting magnetostatics post-processing");

    auto node_value_z = [&](std::size_t i, std::size_t j) {
        return magnetic_vector_potential_z_host(grid.node_index(i, j), 0);
    };

    auto const node_domain = ddc::DiscreteDomain<
            magnetostatics_local::DDimX,
            magnetostatics_local::DDimY>(
            ddc::DiscreteElement<magnetostatics_local::DDimX, magnetostatics_local::DDimY>(0, 0),
            ddc::DiscreteVector<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY>(grid.nx(), grid.ny()));
    auto const cell_domain = ddc::DiscreteDomain<
            magnetostatics_local::DDimX,
            magnetostatics_local::DDimY>(
            ddc::DiscreteElement<magnetostatics_local::DDimX, magnetostatics_local::DDimY>(0, 0),
            ddc::DiscreteVector<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY>(grid.ncell_x(), grid.ncell_y()));
    std::vector<CellPostProcessFields> cell_outputs(result.num_cells);
    auto fill_cell_outputs = [&](auto const& nonlinear_constitutive_law) {
        fill_post_process_fields_on_cell_domain(
                cell_domain,
                node_domain,
                [&](auto node_elem) {
                    std::size_t const i = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimX>(node_elem).uid());
                    std::size_t const j = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimY>(node_elem).uid());
                    return std::array<double, 2> {
                            grid.x_coords[i],
                            grid.y_coords[j],
                    };
                },
                [&](auto elem) {
                    std::size_t const i = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                    std::size_t const j = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                    return cell_inputs[grid.cell_index(i, j)].mu;
                },
                [&](auto elem) {
                    std::size_t const i = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                    std::size_t const j = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                    return cell_inputs[grid.cell_index(i, j)].nonlinear_material;
                },
                nonlinear_constitutive_law,
                node_value_z,
                [&](auto elem,
                    std::array<double, 3> const& magnetic_induction,
                    std::array<double, 3> const& magnetic_field) {
                    std::size_t const i = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                    std::size_t const j = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                    std::size_t const cell_index = grid.cell_index(i, j);
                    cell_outputs[cell_index]
                            = make_cell_post_process_fields(magnetic_induction, magnetic_field);
                },
                sil::basis_function::degree(inputs.reconstruction));
    };
    if (inputs.use_nonlinear_magnetic_material) {
        auto const nonlinear_constitutive_law
                = physics::magnetostatics::NonlinearMagneticInductionToMagneticField(
                        physics::magnetostatics::InterpolatedNonlinearBHCurve<64>(
                                magnetostatics_local::to_padded_std_array<64>(
                                        inputs.nonlinear_b_samples),
                                magnetostatics_local::to_padded_std_array<64>(
                                        inputs.nonlinear_h_samples),
                                inputs.nonlinear_b_samples.size()));
        fill_cell_outputs(nonlinear_constitutive_law);
    } else {
        auto const dummy_nonlinear_constitutive_law
                = physics::magnetostatics::NonlinearMagneticInductionToMagneticField(
                        physics::magnetostatics::InterpolatedNonlinearBHCurve<2>(
                                std::array<double, 2> {0.0, 1.0},
                                std::array<double, 2> {0.0, 1.0}));
        fill_cell_outputs(dummy_nonlinear_constitutive_law);
    }
    for (CellPostProcessFields const& cell_output : cell_outputs) {
        for (double value : cell_output.magnetic_induction) {
            result.max_abs_induction = std::max(result.max_abs_induction, std::abs(value));
        }
        for (double value : cell_output.magnetic_field) {
            result.max_abs_field = std::max(result.max_abs_field, std::abs(value));
        }
    }
    fill_force_density_on_quadrilateral_grid(grid, cell_outputs);
    integrate_diagnostics(grid, inputs, cell_inputs, cell_outputs, result);

    write_results_view(
            output_view_file,
            grid,
            cell_inputs,
            cell_outputs,
            magnetic_vector_potential);
    log_info(logger, "SimiLie magnetostatics post-processing exported");
    return result;
}

inline void write_results_view(
        std::filesystem::path const& output_view_file,
        sil::onelab_interface::gmsh::StructuredGrid3D const& grid,
        std::vector<CellInputFields> const& cell_inputs,
        std::vector<CellPostProcessFields> const& cell_outputs,
        std::vector<double> const& magnetic_vector_potential)
{
    std::ofstream stream(output_view_file);
    if (!stream.is_open()) {
        throw std::runtime_error("failed to open output view file: " + output_view_file.string());
    }

    if (grid.cylindrical)
        stream << std::setprecision(16) << "// Cylindrical grid " << grid.nx() << " " << grid.ny()
               << " " << grid.nz() << "\n";
    stream << "View \"SimiLie linear magnetostatics permeability\" {\n";
    for (std::size_t k = 0; k < grid.ncell_z(); ++k) {
        for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
            for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                auto const& cell_input = cell_inputs[grid.cell_index(i, j, k)];
                auto const p = grid.center(i, j, k);
                stream << "SP(" << p.x << "," << p.y << "," << p.z << "){" << cell_input.mu
                       << "};\n";
            }
        }
    }
    stream << "};\n";

    stream << "View \"SimiLie linear magnetostatics current density\" {\n";
    for (std::size_t k = 0; k < grid.ncell_z(); ++k) {
        for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
            for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                auto const& cell_input = cell_inputs[grid.cell_index(i, j, k)];
                auto const p = grid.center(i, j, k);
                stream << "VP(" << p.x << "," << p.y << "," << p.z << "){"
                       << cell_input.current_density[0] << "," << cell_input.current_density[1]
                       << "," << cell_input.current_density[2] << "};\n";
            }
        }
    }
    stream << "};\n";

    stream << "View \"SimiLie linear magnetostatics magnetic induction\" {\n";
    for (std::size_t k = 0; k < grid.ncell_z(); ++k) {
        for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
            for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                auto const& cell_output = cell_outputs[grid.cell_index(i, j, k)];
                auto const p = grid.center(i, j, k);
                stream << "VP(" << p.x << "," << p.y << "," << p.z << "){"
                       << cell_output.magnetic_induction[0] << ","
                       << cell_output.magnetic_induction[1] << ","
                       << cell_output.magnetic_induction[2] << "};\n";
            }
        }
    }
    stream << "};\n";

    stream << "View \"SimiLie linear magnetostatics magnetic field\" {\n";
    for (std::size_t k = 0; k < grid.ncell_z(); ++k) {
        for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
            for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                auto const& cell_output = cell_outputs[grid.cell_index(i, j, k)];
                auto const p = grid.center(i, j, k);
                stream << "VP(" << p.x << "," << p.y << "," << p.z << "){"
                       << cell_output.magnetic_field[0] << "," << cell_output.magnetic_field[1]
                       << "," << cell_output.magnetic_field[2] << "};\n";
            }
        }
    }
    stream << "};\n";

    auto write_stress_view = [&](std::string_view view_name, std::size_t component) {
        stream << "View \"" << view_name << "\" {\n";
        for (std::size_t k = 0; k < grid.ncell_z(); ++k) {
            for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
                for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                    auto const& cell_output = cell_outputs[grid.cell_index(i, j, k)];
                    auto const p = grid.center(i, j, k);
                    stream << "SP(" << p.x << "," << p.y << "," << p.z << "){"
                           << cell_output.maxwell_stress[component] << "};\n";
                }
            }
        }
        stream << "};\n";
    };
    write_stress_view("SimiLie linear magnetostatics Maxwell stress xx", 0);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress yy", 1);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress zz", 2);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress xy", 3);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress xz", 4);
    write_stress_view("SimiLie linear magnetostatics Maxwell stress yz", 5);

    stream << "View \"SimiLie linear magnetostatics force density\" {\n";
    for (std::size_t k = 0; k < grid.ncell_z(); ++k) {
        for (std::size_t j = 0; j < grid.ncell_y(); ++j) {
            for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                auto const& cell_output = cell_outputs[grid.cell_index(i, j, k)];
                auto const p = grid.center(i, j, k);
                stream << "VP(" << p.x << "," << p.y << "," << p.z << "){"
                       << cell_output.force_density[0] << "," << cell_output.force_density[1] << ","
                       << cell_output.force_density[2] << "};\n";
            }
        }
    }
    stream << "};\n";

    stream << "View \"SimiLie linear magnetostatics magnetic vector potential\" {\n";
    for (std::size_t k = 0; k < grid.nz(); ++k) {
        for (std::size_t j = 0; j < grid.ny(); ++j) {
            for (std::size_t i = 0; i < grid.nx(); ++i) {
                std::size_t const node_index = grid.node_index(i, j, k);
                auto const& p = grid.ordered_nodes[node_index];
                stream << "VP(" << p.x << "," << p.y << "," << p.z << "){"
                       << magnetic_vector_potential[3 * node_index] << ","
                       << magnetic_vector_potential[3 * node_index + 1] << ","
                       << magnetic_vector_potential[3 * node_index + 2] << "};\n";
            }
        }
    }
    stream << "};\n";
}

template <class Logger>
Result run_on_hexahedral_grid(
        std::filesystem::path const& output_view_file,
        Inputs const& inputs,
        solvers::StrongFormulationSolverSettings const& solver_settings,
        sil::onelab_interface::gmsh::HexahedralMesh const& mesh,
        Logger&& logger)
{
    SIMILIE_DEBUG_LOG("similie_onelab_linear_magnetostatics_run_on_hexahedral_grid");
    sil::onelab_interface::gmsh::StructuredGrid3D const grid
            = sil::onelab_interface::gmsh::build_structured_grid(mesh);
    log_info(
            logger,
            std::string(
                    grid.cylindrical ? "SimiLie cylindrical mesh validated ("
                                     : "SimiLie structured rectilinear hexahedral mesh validated (")
                    + std::to_string(mesh.nodes.size())
                    + " nodes, dimensions=" + std::to_string(grid.nx()) + "x"
                    + std::to_string(grid.ny()) + "x" + std::to_string(grid.nz()) + ")");

    Result result;
    result.topology = grid.cylindrical ? "cylindrical" : "hexahedral";
    result.node_count = mesh.nodes.size();
    result.mesh_dimensions = {grid.nx(), grid.ny(), grid.nz()};
    result.num_cells = grid.ncell_x() * grid.ncell_y() * grid.ncell_z();

    std::vector<CellInputFields> cell_inputs_3d(result.num_cells);
    for (std::size_t cell_index = 0; cell_index < result.num_cells; ++cell_index) {
        CellInputFields field {
                .mu = inputs.mu0,
                .current_density = {0.0, 0.0, 0.0},
                .nonlinear_material = false,
        };
        int const physical_tag = grid.ordered_cells[cell_index].physical_tag;
        if (has_tag(inputs.magnetic_material_tags, physical_tag)) {
            field.mu = inputs.core_mu;
            field.nonlinear_material = inputs.use_nonlinear_magnetic_material;
            ++result.num_core_cells;
        } else if (has_tag(inputs.positive_electrical_conductor_x_tags, physical_tag)) {
            field.current_density[0] = inputs.current_density_magnitude_x;
            ++result.num_coil_cells;
        } else if (has_tag(inputs.negative_electrical_conductor_x_tags, physical_tag)) {
            field.current_density[0] = -inputs.current_density_magnitude_x;
            ++result.num_coil_cells;
        } else if (has_tag(inputs.positive_electrical_conductor_tags, physical_tag)) {
            field.current_density[2] = inputs.current_density_magnitude_z;
            ++result.num_coil_cells;
        } else if (has_tag(inputs.negative_electrical_conductor_tags, physical_tag)) {
            field.current_density[2] = -inputs.current_density_magnitude_z;
            ++result.num_coil_cells;
        } else {
            ++result.num_air_cells;
        }
        cell_inputs_3d[cell_index] = field;
    }

    Kokkos::View<double*> x_coords("similie_x_coords", grid.nx());
    Kokkos::View<double*> y_coords("similie_y_coords", grid.ny());
    Kokkos::View<double*> z_coords("similie_z_coords", grid.nz());
    auto x_coords_host = Kokkos::create_mirror_view(x_coords);
    auto y_coords_host = Kokkos::create_mirror_view(y_coords);
    auto z_coords_host = Kokkos::create_mirror_view(z_coords);
    for (std::size_t i = 0; i < grid.nx(); ++i) {
        x_coords_host(i) = grid.x_coords[i];
    }
    for (std::size_t j = 0; j < grid.ny(); ++j) {
        y_coords_host(j) = grid.y_coords[j];
    }
    for (std::size_t k = 0; k < grid.nz(); ++k) {
        z_coords_host(k) = grid.z_coords[k];
    }
    Kokkos::deep_copy(x_coords, x_coords_host);
    Kokkos::deep_copy(y_coords, y_coords_host);
    Kokkos::deep_copy(z_coords, z_coords_host);

    std::size_t const num_nodes = grid.nx() * grid.ny() * grid.nz();
    Kokkos::View<double**> rhs("similie_rhs", 3 * num_nodes, 1);
    Kokkos::View<double**> magnetic_vector_potential_view("similie_A", 3 * num_nodes, 1);
    sil::basis_function::TensorProductBasis<3> basis_methods(1);
    for (int axis = 0; axis < 3; ++axis)
        basis_methods.axes[axis] = inputs.reconstruction_axes[axis].value_or(inputs.reconstruction);
    std::string methods = "SimiLie 3D reconstruction (r, y, theta):";
    for (auto method : basis_methods.axes)
        methods += " "
                   + std::string(
                           std::
                                   array {"cell-local-constant-form",
                                          "lagrange-1",
                                          "lagrange-2",
                                          "splines-1",
                                          "splines-3",
                                          "fourier"}[static_cast<int>(method)]);
    log_info(logger, methods);
    // Break the tensor basis at permeability jumps. Normal flux stays
    // continuous while the tangential induction may jump across a material.
    std::array<std::vector<bool>, 3> cuts;
    std::size_t const cells[] = {grid.nx() - 1, grid.ny() - 1, grid.nz() - 1};
    for (int d = 0; d < 3; ++d)
        cuts[d].resize(cells[d]);
    for (std::size_t k = 0; k < cells[2]; ++k)
        for (std::size_t j = 0; j < cells[1]; ++j)
            for (std::size_t i = 0; i < cells[0]; ++i) {
                auto const& cell = cell_inputs_3d[grid.cell_index(i, j, k)];
                for (int d = 0; d < 3; ++d) {
                    std::size_t const n = d == 0 ? i : d == 1 ? j : k;
                    if (!n && !(grid.cylindrical && d == 2))
                        continue;
                    auto const& prev = cell_inputs_3d[grid.cell_index(
                            i - (d == 0),
                            j - (d == 1),
                            d == 2 ? (k + cells[2] - 1) % cells[2] : k)];
                    if (cell.mu != prev.mu || cell.nonlinear_material != prev.nonlinear_material)
                        cuts[d][n] = true;
                }
            }
    std::vector<sil::exterior::MappedCell3D> geometry;
    auto const topology = grid.cylindrical ? sil::exterior::GridTopology3D::Cylindrical
                                           : sil::exterior::GridTopology3D::Open;
    physics::magnetostatics::RoundedWinding winding {};
    if (grid.cylindrical) {
        geometry.resize(result.num_cells);
        double inner = std::numeric_limits<double>::max(), outer = 0., back = 0.,
               bottom = grid.y_coords.back(), top = grid.y_coords.front();
        for (std::size_t k = 0; k < cells[2]; ++k)
            for (std::size_t j = 0; j < cells[1]; ++j)
                for (std::size_t i = 0; i < cells[0]; ++i) {
                    auto const index = grid.cell_index(i, j, k);
                    for (int n = 0; n < 8; ++n) {
                        auto const& p = grid.ordered_nodes[grid.node_index(
                                i + (n & 1),
                                j + ((n >> 1) & 1),
                                k + (n >> 2))];
                        geometry[index].vertices[n] = {p.x, p.y, p.z};
                        if (has_tag(inputs.positive_electrical_conductor_tags,
                                    grid.ordered_cells[index].physical_tag)) {
                            inner = std::min(inner, std::abs(p.x));
                            outer = std::max(outer, std::abs(p.x));
                            back = std::max(back, std::abs(p.z));
                            bottom = std::min(bottom, p.y);
                            top = std::max(top, p.y);
                        }
                    }
                }
        if (!(outer > inner && top > bottom && back > 0.)
            || inputs.current_density_magnitude_x != inputs.current_density_magnitude_z)
            throw std::invalid_argument(
                    "Rounded winding requires a tagged straight leg and equal x and z current "
                    "magnitudes");
        winding = {inner, back, outer - inner, bottom, top, inputs.current_density_magnitude_z};
        for (std::size_t c = 0; c < geometry.size(); ++c)
            cell_inputs_3d[c].current_density
                    = winding.current(geometry[c]({.5, .5, .5}, {1., 1., 1.}).position);
    }
    using Quadrature = sil::exterior::FormQuadrature3D<Kokkos::HostSpace>;
    using Faces = sil::exterior::StructuredFormReconstruction<2>;
    using Edges = sil::exterior::StructuredFormReconstruction<1>;
    Quadrature const
            basis(basis_methods,
                  x_coords_host,
                  y_coords_host,
                  z_coords_host,
                  cuts,
                  geometry,
                  topology,
                  inputs.quadrature_points);
    log_info(
            logger,
            "SimiLie 3D Gauss-Legendre quadrature: " + std::to_string(basis.points_per_cell())
                    + " points per cell");
    auto const d = magnetostatics_local::potential_coboundary<Kokkos::HostSpace>(basis.grid());
    if (solver_settings.criterion != solvers::Criterion::PotentialTemporalDerivative) {
        auto rhs_host = Kokkos::create_mirror_view(rhs);
        Kokkos::View<double**, Kokkos::HostSpace>
                stream("dual face load", grid.cylindrical ? 3 * num_nodes : 0, 1);
        if (inputs.formulation == sil::exterior::Formulation::StrongFormulation) {
            if (grid.cylindrical) {
                for (int q = 0; q < basis.size(); ++q) {
                    auto const point = basis.point(q);
                    sil::exterior::
                            reduce_dual_edges(stream, point, winding.stream(point.map->position));
                }
            } else {
                for (int q = 0; q < basis.size(); q += basis.points_per_cell()) {
                    auto const point = basis.point(q);
                    sil::exterior::reduce_dual_faces(
                            rhs_host,
                            point,
                            sil::exterior::MapSample3D::Field(
                                    cell_inputs_3d[grid.cell_index(point.i, point.j, point.k)]
                                            .current_density));
                }
            }
        } else {
            for (int q = 0; q < basis.size(); ++q) {
                auto const point = basis.point(q);
                if (grid.cylindrical)
                    sil::feec::integrate_test_form(
                            Faces {},
                            stream,
                            point,
                            winding.stream(point.map->position));
                else
                    sil::feec::integrate_test_form(
                            Edges {},
                            rhs_host,
                            point,
                            sil::exterior::MapSample3D::Field(
                                    cell_inputs_3d[grid.cell_index(point.i, point.j, point.k)]
                                            .current_density));
            }
        }
        if (grid.cylindrical)
            d.adjoint(Kokkos::DefaultHostExecutionSpace(), rhs_host, stream);
        Kokkos::deep_copy(rhs, rhs_host);
    }
    log_info(logger, "SimiLie right-hand side assembled");

    auto const material_preparation_start = std::chrono::steady_clock::now();
    log_info(logger, "SimiLie starting 3D material field preparation");
    using memory_space = typename Kokkos::DefaultExecutionSpace::memory_space;
    magnetostatics_local::scalar_tensor_alloc_type_3d<memory_space> mu_alloc(
            ddc::DiscreteDomain<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY,
                    magnetostatics_local::DDimZ,
                    magnetostatics_local::ScalarPotentialIndex>(
                    ddc::DiscreteDomain<
                            magnetostatics_local::DDimX,
                            magnetostatics_local::DDimY,
                            magnetostatics_local::DDimZ>(
                            ddc::DiscreteElement<
                                    magnetostatics_local::DDimX,
                                    magnetostatics_local::DDimY,
                                    magnetostatics_local::DDimZ>(0, 0, 0),
                            ddc::DiscreteVector<
                                    magnetostatics_local::DDimX,
                                    magnetostatics_local::DDimY,
                                    magnetostatics_local::DDimZ>(grid.nx(), grid.ny(), grid.nz())),
                    sil::tensor::TensorAccessor<magnetostatics_local::ScalarPotentialIndex>()
                            .domain()),
            ddc::KokkosAllocator<double, memory_space>());
    magnetostatics_local::ScalarPotentialTensor3D<memory_space> mu_tensor(mu_alloc);
    magnetostatics_local::scalar_tensor_alloc_type_3d<memory_space> ferromagnetic_material_alloc(
            ddc::DiscreteDomain<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY,
                    magnetostatics_local::DDimZ,
                    magnetostatics_local::ScalarPotentialIndex>(
                    ddc::DiscreteDomain<
                            magnetostatics_local::DDimX,
                            magnetostatics_local::DDimY,
                            magnetostatics_local::DDimZ>(
                            ddc::DiscreteElement<
                                    magnetostatics_local::DDimX,
                                    magnetostatics_local::DDimY,
                                    magnetostatics_local::DDimZ>(0, 0, 0),
                            ddc::DiscreteVector<
                                    magnetostatics_local::DDimX,
                                    magnetostatics_local::DDimY,
                                    magnetostatics_local::DDimZ>(grid.nx(), grid.ny(), grid.nz())),
                    sil::tensor::TensorAccessor<magnetostatics_local::ScalarPotentialIndex>()
                            .domain()),
            ddc::KokkosAllocator<double, memory_space>());
    magnetostatics_local::ScalarPotentialTensor3D<memory_space> ferromagnetic_material_tensor(
            ferromagnetic_material_alloc);
    auto mu_host = Kokkos::create_mirror_view(mu_alloc.allocation_kokkos_view());
    auto ferromagnetic_material_host
            = Kokkos::create_mirror_view(ferromagnetic_material_alloc.allocation_kokkos_view());
    // Material laws are cell-local. A quadrature point never straddles an interface.
    for (std::size_t k = 0; k < grid.ncell_z(); ++k)
        for (std::size_t j = 0; j < grid.ncell_y(); ++j)
            for (std::size_t i = 0; i < grid.ncell_x(); ++i) {
                auto const& cell = cell_inputs_3d[grid.cell_index(i, j, k)];
                mu_host(i, j, k, 0) = cell.mu;
                ferromagnetic_material_host(i, j, k, 0) = cell.nonlinear_material ? 1. : 0.;
            }
    Kokkos::deep_copy(mu_alloc.allocation_kokkos_view(), mu_host);
    Kokkos::deep_copy(
            ferromagnetic_material_alloc.allocation_kokkos_view(),
            ferromagnetic_material_host);
    auto const material_preparation_duration = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - material_preparation_start);
    log_info(
            logger,
            phase_finished_message(
                    "3D material field preparation",
                    material_preparation_duration.count()));

    auto solve_with_equations = [&](auto equations) {
        SIMILIE_DEBUG_LOG("similie_onelab_linear_magnetostatics_build_operator_3d");
        auto const operator_setup_start = std::chrono::steady_clock::now();
        log_info(logger, "SimiLie starting 3D operator setup");
        auto const operator_model = magnetostatics_local::MagnetostaticsOperator3D<
                memory_space,
                decltype(equations),
                magnetostatics_local::PotentialCoboundary3D>(
                equations,
                x_coords,
                y_coords,
                z_coords,
                solver_settings.vector_potential_gauge_penalty,
                !solver_settings.use_matrix_free,
                basis_methods,
                cuts,
                geometry,
                topology,
                inputs.quadrature_points,
                inputs.formulation);
        auto const operator_setup_duration = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - operator_setup_start);
        log_info(
                logger,
                phase_finished_message("3D operator setup", operator_setup_duration.count()));
        log_info(logger, solve_start_message(solver_settings.use_matrix_free));
        result.solver_diagnostics = solvers::minimize_strong_formulation_residual(
                Kokkos::DefaultExecutionSpace(),
                operator_model,
                rhs,
                magnetic_vector_potential_view,
                solver_settings);
        result.induction_field_integral
                = operator_model.induction_field_integral(magnetic_vector_potential_view);
        log_info(
                logger,
                solve_finished_message(
                        solver_settings.use_matrix_free,
                        result.solver_diagnostics.duration));
    };
    if (inputs.use_nonlinear_magnetic_material) {
        validate_nonlinear_bh_curve(inputs.nonlinear_bh_curve);
        using curve_type = physics::magnetostatics::InterpolatedNonlinearBHCurve<64>;
        auto const nonlinear_bh_curve = curve_type(
                magnetostatics_local::to_padded_std_array<64>(inputs.nonlinear_b_samples),
                magnetostatics_local::to_padded_std_array<64>(inputs.nonlinear_h_samples),
                inputs.nonlinear_b_samples.size());
        auto const hamiltonian = magnetostatics_local::MaterialMagnetostaticsHamiltonian(
                mu_tensor,
                ferromagnetic_material_tensor,
                nonlinear_bh_curve);
        solve_with_equations(hamiltonian);
    } else {
        auto const hamiltonian
                = magnetostatics_local::LinearMagnetostaticsHamiltonian<decltype(mu_tensor)>(
                        mu_tensor);
        solve_with_equations(physics::HamiltonEquations {hamiltonian});
    }

    auto magnetic_vector_potential_host = Kokkos::
            create_mirror_view_and_copy(Kokkos::HostSpace(), magnetic_vector_potential_view);
    if (!grid.cylindrical && basis_methods.radius() == 3)
        sil::exterior::transform_edges(
                magnetic_vector_potential_host,
                x_coords_host,
                y_coords_host,
                z_coords_host,
                false,
                cuts,
                basis_methods);
    std::vector<double> magnetic_vector_potential(3 * grid.ordered_nodes.size(), 0.0);
    if (!grid.cylindrical)
        for (std::size_t k = 0; k < grid.nz(); ++k) {
            for (std::size_t j = 0; j < grid.ny(); ++j) {
                for (std::size_t i = 0; i < grid.nx(); ++i) {
                    std::size_t const solver_node_index = i + grid.nx() * (j + grid.ny() * k);
                    std::size_t const grid_node_index = grid.node_index(i, j, k);
                    for (int component = 0; component < 3; ++component) {
                        magnetic_vector_potential
                                [3 * grid_node_index + static_cast<std::size_t>(component)]
                                = magnetic_vector_potential_host(
                                        3 * solver_node_index + static_cast<std::size_t>(component),
                                        0);
                    }
                }
            }
        }

    log_info(logger, "SimiLie starting magnetostatics post-processing");

    auto const cell_domain = ddc::DiscreteDomain<
            magnetostatics_local::DDimX,
            magnetostatics_local::DDimY,
            magnetostatics_local::DDimZ>(
            ddc::DiscreteElement<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY,
                    magnetostatics_local::DDimZ>(0, 0, 0),
            ddc::DiscreteVector<
                    magnetostatics_local::DDimX,
                    magnetostatics_local::DDimY,
                    magnetostatics_local::DDimZ>(grid.ncell_x(), grid.ncell_y(), grid.ncell_z()));
    std::vector<CellPostProcessFields> cell_outputs(result.num_cells);
    auto fill_cell_outputs = [&](auto const& nonlinear_constitutive_law) {
        if (grid.cylindrical) {
            using namespace magnetostatics_local;
            auto const response
                    = physics::magnetostatics::MagneticFormResponse<X, Y, Z>::euclidean();
            auto const fluxes
                    = d(Kokkos::DefaultHostExecutionSpace(), magnetic_vector_potential_host);
            std::vector<double> volume(result.num_cells);
            std::map<std::size_t, std::array<double, 4>> potentials;
            for (int q = 0; q < basis.size(); ++q) {
                auto const point = basis.point(q);
                auto const c = grid.cell_index(point.i, point.j, point.k);
                auto const b = Faces {}(point, fluxes);
                auto const h
                        = cell_inputs_3d[c].nonlinear_material
                                  ? response.constitutive_field(
                                            nonlinear_constitutive_law,
                                            physics::magnetostatics::NonlinearMagneticState {b},
                                            ddc::DiscreteElement<
                                                    DDimX,
                                                    DDimY,
                                                    DDimZ>(point.i, point.j, point.k))
                                  : response.field(b, 1. / cell_inputs_3d[c].mu);
                auto const physical = Edges {}(point, magnetic_vector_potential_host);
                auto const u = basis.reference_point(q);
                for (int n = 0; n < 8; ++n) {
                    auto const tag = grid.ordered_nodes[grid.node_index(
                                                                point.i + (n & 1),
                                                                point.j + ((n >> 1) & 1),
                                                                point.k + (n >> 2))]
                                             .tag;
                    double w = point.weight();
                    for (int d = 0; d < 3; ++d)
                        w *= n & (1 << d) ? u[d] : 1. - u[d];
                    auto& sample = potentials[tag];
                    for (int d = 0; d < 3; ++d)
                        sample[d] += w * physical[d];
                    sample[3] += w;
                }
                volume[c] += point.weight();
                for (int d = 0; d < 3; ++d) {
                    cell_outputs[c].magnetic_induction[d] += point.weight() * b[d];
                    cell_outputs[c].magnetic_field[d] += point.weight() * h[d];
                }
            }
            for (std::size_t c = 0; c < result.num_cells; ++c) {
                auto& fields = cell_outputs[c];
                for (int d = 0; d < 3; ++d) {
                    fields.magnetic_induction[d] /= volume[c];
                    fields.magnetic_field[d] /= volume[c];
                }
                fields = make_cell_post_process_fields(
                        fields.magnetic_induction,
                        fields.magnetic_field);
            }
            for (std::size_t i = 0; i < grid.ordered_nodes.size(); ++i) {
                auto const& a = potentials.at(grid.ordered_nodes[i].tag);
                for (int d = 0; d < 3; ++d)
                    magnetic_vector_potential[3 * i + d] = a[d] / a[3];
            }
            return;
        }
        auto node_value
                = [&](std::size_t node_i, std::size_t node_j, std::size_t node_k, int component) {
                      return magnetic_vector_potential
                              [3 * grid.node_index(node_i, node_j, node_k)
                               + static_cast<std::size_t>(component)];
                  };
        fill_post_process_fields_on_cell_domain_3d(
                cell_domain,
                [&](auto elem) {
                    std::size_t const i = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                    std::size_t const j = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                    std::size_t const k = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimZ>(elem).uid());
                    return std::array<double, 3> {
                            grid.x_coords[i + 1] - grid.x_coords[i],
                            grid.y_coords[j + 1] - grid.y_coords[j],
                            grid.z_coords[k + 1] - grid.z_coords[k],
                    };
                },
                [&](auto elem) {
                    std::size_t const i = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                    std::size_t const j = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                    std::size_t const k = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimZ>(elem).uid());
                    return cell_inputs_3d[grid.cell_index(i, j, k)].mu;
                },
                [&](auto elem) {
                    std::size_t const i = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                    std::size_t const j = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                    std::size_t const k = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimZ>(elem).uid());
                    return cell_inputs_3d[grid.cell_index(i, j, k)].nonlinear_material;
                },
                nonlinear_constitutive_law,
                node_value,
                [&](auto elem,
                    std::array<double, 3> const& magnetic_induction,
                    std::array<double, 3> const& magnetic_field) {
                    std::size_t const i = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimX>(elem).uid());
                    std::size_t const j = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimY>(elem).uid());
                    std::size_t const k = static_cast<std::size_t>(
                            ddc::DiscreteElement<magnetostatics_local::DDimZ>(elem).uid());
                    std::size_t const cell_index = grid.cell_index(i, j, k);
                    cell_outputs[cell_index]
                            = make_cell_post_process_fields(magnetic_induction, magnetic_field);
                });
    };
    if (inputs.use_nonlinear_magnetic_material) {
        auto const nonlinear_constitutive_law
                = physics::magnetostatics::NonlinearMagneticInductionToMagneticField(
                        physics::magnetostatics::InterpolatedNonlinearBHCurve<64>(
                                magnetostatics_local::to_padded_std_array<64>(
                                        inputs.nonlinear_b_samples),
                                magnetostatics_local::to_padded_std_array<64>(
                                        inputs.nonlinear_h_samples),
                                inputs.nonlinear_b_samples.size()));
        fill_cell_outputs(nonlinear_constitutive_law);
    } else {
        auto const dummy_nonlinear_constitutive_law
                = physics::magnetostatics::NonlinearMagneticInductionToMagneticField(
                        physics::magnetostatics::InterpolatedNonlinearBHCurve<2>(
                                std::array<double, 2> {0.0, 1.0},
                                std::array<double, 2> {0.0, 1.0}));
        fill_cell_outputs(dummy_nonlinear_constitutive_law);
    }
    for (double value : magnetic_vector_potential) {
        result.max_abs_potential = std::max(result.max_abs_potential, std::abs(value));
    }
    for (CellPostProcessFields const& cell_output : cell_outputs) {
        for (double value : cell_output.magnetic_induction) {
            result.max_abs_induction = std::max(result.max_abs_induction, std::abs(value));
        }
        for (double value : cell_output.magnetic_field) {
            result.max_abs_field = std::max(result.max_abs_field, std::abs(value));
        }
    }
    if (grid.cylindrical) {
        for (std::size_t k = 0; k < cells[2]; ++k)
            for (std::size_t j = 0; j < cells[1]; ++j)
                for (std::size_t i = 0; i < cells[0]; ++i) {
                    auto const c = grid.cell_index(i, j, k);
                    cell_outputs[c].force_density = sil::exterior::cylindrical_divergence(
                            geometry[c],
                            {i, j, k},
                            {cells[0], cells[1], cells[2]},
                            [&](auto const& index) -> auto const& {
                                return cell_outputs[grid.cell_index(index[0], index[1], index[2])]
                                        .maxwell_stress;
                            });
                }
    } else
        fill_force_density_on_hexahedral_grid(grid, cell_outputs);
    integrate_diagnostics(grid, inputs, cell_inputs_3d, cell_outputs, result, geometry);

    write_results_view(
            output_view_file,
            grid,
            cell_inputs_3d,
            cell_outputs,
            magnetic_vector_potential);
    log_info(logger, "SimiLie magnetostatics post-processing exported");
    return result;
}

} // namespace detail

struct Run
{
    template <class Logger>
    Result operator()(
            std::filesystem::path const& mesh_file,
            std::filesystem::path const& output_view_file,
            Inputs const& inputs,
            solvers::StrongFormulationSolverSettings const& solver_settings,
            Logger&& logger) const
    {
        auto const mesh = sil::onelab_interface::gmsh::parse_supported_msh2_mesh(mesh_file);
        if (std::holds_alternative<sil::onelab_interface::gmsh::QuadrilateralMesh>(mesh)) {
            return detail::run_on_quadrilateral_grid(
                    output_view_file,
                    inputs,
                    solver_settings,
                    std::get<sil::onelab_interface::gmsh::QuadrilateralMesh>(mesh),
                    std::forward<Logger>(logger));
        }
        return detail::run_on_hexahedral_grid(
                output_view_file,
                inputs,
                solver_settings,
                std::get<sil::onelab_interface::gmsh::HexahedralMesh>(mesh),
                std::forward<Logger>(logger));
    }
};

inline constexpr Run run {};

} // namespace similie::onelab_interface::magnetostatics_onelab
