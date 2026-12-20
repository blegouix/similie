// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include <similie/exterior/reduction_and_reconstruction/mapped_vertex_derivative.hpp>
#include <similie/feec/hodge_laplacian.hpp>
#include <similie/feec/mixed_hodge.hpp>
#include <similie/physics/fluid/incompressible_navier_stokes.hpp>
#include <similie/solvers/minimize_strong_formulation_residual.hpp>

#include <KokkosBlas1_axpby.hpp>
#include <KokkosBlas1_scal.hpp>

#include "parameters.hpp"
#include "poisson_solver.hpp"
#include "vorticity_dec.hpp"

namespace taylor_green_vortex {
// Field columns are mesh points. Multivector BLAS may launch a separate
// kernel per eight columns, so use one vector for entrywise operations.
inline auto field_entries(Field const& field)
{
    if (!field.span_is_contiguous())
        throw std::invalid_argument("Expected a contiguous TGV field");
    return Kokkos::View<
            double*,
            Field::memory_space,
            Kokkos::MemoryTraits<Kokkos::Unmanaged>>(field.data(), field.size());
}

/** Pair symmetric transport fluxes with the skew vertex derivative.
 * Stress and heat conduction use collocated face traces followed by
 * reduction and the discrete codifferential.
 * \important This operator and documentation is fully AI-generated.
 */
class CompressibleSolver
{
    StructuredGrid& m_dec;
    CompressiblePhysics const m_physics;
    sil::exterior::MappedVertexDerivative const m_derivative;
    Field m_primitive, m_gradient, m_temperature_gradient, m_flux, m_divergence, m_face_gradient;

public:
    explicit CompressibleSolver(StructuredGrid& dec)
        : m_dec(dec)
        , m_physics(Reference::model())
        , m_derivative(
                  sil::exterior::PeriodicVertexDerivative(
                          dec.n,
                          dec.h,
                          StructuredGrid::basis_method(dec.configuration)),
                  dec.mapping,
                  dec.volume)
        , m_primitive("primitive", 5, dec.cells)
        , m_gradient("gradient", 9, dec.cells)
        , m_temperature_gradient("temperature_gradient", 3, dec.cells)
        , m_flux("flux", 5, dec.cells)
        , m_divergence("flux_divergence", 5, dec.cells)
        , m_face_gradient("collocated_velocity_gradient", 9, dec.cells)
    {
    }
    void primitives(Field const& state)
    {
        Field const primitive = m_primitive;
        CompressiblePhysics const physics = m_physics;
        Kokkos::parallel_for(
                "thermodynamic_closure",
                m_dec.cells,
                KOKKOS_LAMBDA(int i) {
                    CompressiblePhysics::PrimitiveVariables const values = physics.primitives(
                            {CompressiblePhysics::Scalar(state(0, i)),
                             {state(1, i), state(2, i), state(3, i)},
                             CompressiblePhysics::Scalar(state(4, i))});
                    primitive(0, i) = values.density;
                    for (int a = 0; a < 3; ++a)
                        primitive(a + 1, i) = values.velocity[a];
                    primitive(4, i) = values.temperature;
                });
    }
    void rhs(Field const& state, Field const& result)
    {
        ProfilingRegion const region("equations/compressible-conservation");
        primitives(state);
        m_dec.velocity_gradient(m_primitive, m_gradient, 1);
        m_dec.gradient(m_primitive, m_temperature_gradient, 4);
        Kokkos::deep_copy(result, 0.0);
        // On a mapped grid all physical components are observed together
        // at a vertex. The dual load transfers the complete physical flux
        // to the logical edges, including off-diagonal metric terms.
        bool const mapped = bool(m_dec.mapped_hodge);
        Field const gradient = mapped ? m_gradient : m_face_gradient,
                    normal = m_temperature_gradient, flux = m_flux, divergence = m_divergence,
                    face = mapped ? state : m_primitive;
        auto const derivative = m_derivative;
        CompressiblePhysics const physics = m_physics;
        for (int axis = 0; axis < 3; ++axis) {
            ProfilingRegion const axis_region("flux");
            if (!mapped)
                m_dec.face_traces(state, m_gradient, axis, face, gradient);
            Kokkos::parallel_for(
                    "navier_stokes_face_flux",
                    m_dec.cells,
                    KOKKOS_LAMBDA(int i) {
                        CompressiblePhysics::VelocityGradient strain {};
                        for (int a = 0; a < 3; ++a)
                            for (int b = 0; b < 3; ++b)
                                strain[a][b] = gradient(3 * a + b, i);
                        // Only the normal component enters isotropic Fourier conduction.
                        sil::exterior::Form<std::array<double, 3>> temperature_gradient {};
                        temperature_gradient[axis] = normal(axis, i);
                        auto const values = similie::physics::fluid::diffusive_flux(
                                physics,
                                Reference::state(face, i),
                                strain,
                                temperature_gradient,
                                axis);
                        for (int a = 0; a < 3; ++a)
                            flux(a + 1, i) = values.momentum[a];
                        flux(4, i) = values.total_energy;
                    });
            std::array<char const*, 5> const
                    equations {"mass", "momentum-x", "momentum-y", "momentum-z", "total-energy"};
            for (int c = 1; c < 5; ++c) {
                ProfilingRegion const equation_region(std::string("equation/") + equations[c]);
                m_dec.negative_face_codifferential(flux, c, divergence, c, axis);
            }
            ProfilingRegion const assembly_region("shared-conservation-assembly");
            Kokkos::parallel_for(
                    "navier_stokes_conservation_laws",
                    m_dec.cells,
                    KOKKOS_LAMBDA(int i) {
                        auto total = similie::physics::fluid::transport_divergence(
                                physics,
                                derivative,
                                [&](int j) { return Reference::state(state, j); },
                                i,
                                axis);
                        for (int a = 0; a < 3; ++a)
                            total.momentum[a] += divergence(a + 1, i);
                        total.total_energy = CompressiblePhysics::Scalar(
                                total.total_energy + divergence(4, i));
                        CompressiblePhysics::State const rate = physics(total);
                        result(0, i) += rate.density;
                        for (int a = 0; a < 3; ++a)
                            result(a + 1, i) += rate.momentum[a];
                        result(4, i) += rate.total_energy;
                    });
        }
    }
};

/** Matrix-free positive scalar Hodge Laplacian, with periodic constant gauge.
 * \important This operator and documentation is fully AI-generated.
 */
class ScalarPoissonOperator
{
    StructuredGrid& m_grid;
    Field m_input, m_output;
    std::optional<sil::feec::MixedHodgeSystem<0, 3, VorticityDEC, Field::memory_space>> m_mixed;
    std::optional<sil::feec::HodgeLaplacian<0, 3, VorticityDEC, Field::memory_space>> m_direct;

public:
    static constexpr bool IS_LINEAR = true, IS_SYMMETRIC = true;
    bool is_symmetric() const
    {
        return m_grid.configuration.feec || !m_grid.mapped_hodge;
    }
    ScalarPoissonOperator(StructuredGrid& grid, VorticityDEC& forms, bool active = true)
        : m_grid(grid)
    {
        if (grid.configuration.direct_feec() && active)
            m_direct.emplace(forms, grid.cells, 0, 3 * grid.cells);
        else if (grid.configuration.feec && active)
            m_mixed.emplace(forms, grid.cells, 0, 3 * grid.cells);
        else if (active) {
            m_input = Field("scalar_poisson_input", 1, grid.cells);
            m_output = Field("scalar_poisson_output", 1, grid.cells);
        }
    }
    auto const& mixed_system() const
    {
        return m_mixed;
    }
    std::size_t size() const
    {
        return m_mixed ? m_mixed->size() : m_grid.cells;
    }
    template <class Input, class Output>
    void apply(Kokkos::DefaultExecutionSpace const& exec, Input const& source, Output const& target)
            const
    {
        if (m_direct) {
            m_direct->apply(exec, source, target);
            return;
        }
        if (m_mixed) {
            m_mixed->apply(exec, source, target);
            return;
        }
        Field const input = m_input, output = m_output;
        Kokkos::parallel_for(
                "unpack_scalar_poisson",
                Kokkos::RangePolicy<>(exec, 0, m_grid.cells),
                KOKKOS_LAMBDA(int i) { input(0, i) = source(i, 0); });
        m_grid.laplacian(input, 0, output, 0);
        Kokkos::parallel_for(
                "pack_scalar_poisson",
                Kokkos::RangePolicy<>(exec, 0, m_grid.cells),
                KOKKOS_LAMBDA(int i) { target(i, 0) = -output(0, i); });
    }
};

/** Bernoulli pressure from the native scalar Hodge Laplacian.
 * Use the same transport and external force cochain F as the vorticity
 * update. The viscous term drops out since delta delta W = 0. Solve
 * delta d Pi = delta F. This is a diagnostic
 * solve; velocity remains delta B plus its harmonic component. The warm-start
 * library Krylov solve retains the previous potential, then pressure is
 * p=rho(Pi-|u|^2/2), shifted to the requested mean.
 * \important This operator and documentation is fully AI-generated.
 */
class PressureReconstruction
{
    StructuredGrid& m_dec;
    VorticityDEC& m_forms;
    ScalarPoissonOperator m_poisson;
    PoissonSolver m_solver;
    similie::physics::fluid::IncompressibleNavierStokes const m_physics;
    Field m_phi, m_r, m_rhs, m_solution;

public:
    void recover_pressure(Field const& velocity, Field const& output, double mean_pressure)
    {
        Field const potential = m_phi;
        similie::physics::fluid::IncompressibleNavierStokes const physics = m_physics;
        Kokkos::parallel_for(
                "recover_hydrodynamic_pressure",
                m_dec.cells,
                KOKKOS_LAMBDA(int i) {
                    output(0, i) = physics.pressure(
                            sil::exterior::Form<double>(potential(0, i)),
                            {velocity(0, i), velocity(1, i), velocity(2, i)});
                });
        auto const weights = m_dec.volume;
        double sum;
        Kokkos::parallel_reduce(
                "pressure_mean",
                m_dec.cells,
                KOKKOS_LAMBDA(int i, double& value) { value += weights(i) * output(0, i); },
                sum);
        double const shift = mean_pressure - sum / m_dec.total_volume;
        Kokkos::parallel_for(
                "fix_pressure_gauge",
                m_dec.cells,
                KOKKOS_LAMBDA(int i) { output(0, i) += shift; });
    }

    Field pressure;
    std::int64_t total_iterations = 0;
    PressureReconstruction(StructuredGrid& dec, VorticityDEC& forms)
        : m_dec(dec)
        , m_forms(forms)
        , m_poisson(dec, forms)
        , m_solver(dec.n, 1, dec.h)
        , m_physics(1.0, Reference::viscosity)
        , m_phi("bernoulli_potential", 1, dec.cells)
        , m_r("pressure_codifferential", 1, dec.cells)
        , m_rhs("pressure_poisson_rhs", m_poisson.size(), 1)
        , m_solution("pressure_poisson_solution", m_poisson.size(), 1)
        , pressure("pressure", 1, dec.cells)
    {
        Kokkos::deep_copy(pressure, 0.0);
    }

    void compute_pressure(
            Field const& velocity,
            Field const& output,
            double mean_pressure,
            Field const& force_cochain)
    {
        ProfilingRegion const region("pressure/reconstruction");
        Field const source = m_rhs;
        if (m_dec.configuration.feec)
            m_forms.pressure_load(force_cochain, source);
        else {
            m_forms.negative_codifferential_one_form(force_cochain, m_r);
            Field const divergence = m_r;
            Kokkos::parallel_for(
                    "pressure_poisson_rhs",
                    m_dec.cells,
                    KOKKOS_LAMBDA(int i) { source(i, 0) = -divergence(0, i); });
        }
        similie::solvers::StrongFormulationSolverSettings const settings
                = m_solver.settings(m_poisson.mixed_system(), m_dec);
        similie::solvers::StrongFormulationSolverDiagnostics const diagnostics
                = profiled_poisson_solve(
                        "pressure",
                        Kokkos::DefaultExecutionSpace(),
                        m_poisson,
                        source,
                        m_solution,
                        settings);
        if (!std::isfinite(diagnostics.final_relative_residual)
            || diagnostics.final_relative_residual > 1e-10)
            throw std::runtime_error("Pressure reconstruction did not converge");
        total_iterations += diagnostics.iterations;
        Field const solution = m_solution, phi = m_phi;
        double sum;
        Kokkos::parallel_reduce(
                "bernoulli_potential_mean",
                m_dec.cells,
                KOKKOS_LAMBDA(int i, double& value) { value += solution(i, 0); },
                sum);
        double const mean = sum / m_dec.cells;
        Kokkos::parallel_for(
                "unpack_bernoulli_potential",
                m_dec.cells,
                KOKKOS_LAMBDA(int i) {
                    solution(i, 0) -= mean;
                    phi(0, i) = solution(i, 0);
                });
        recover_pressure(velocity, output, mean_pressure);
    }
};

/** Matrix-free native two-form Hodge Laplacian; uniform periodic metric makes
 * it symmetric in the cochain Euclidean inner product. Mean-zero right-hand
 * sides and explicit mean removal fix its three harmonic constant modes.
 * \important This operator and documentation is fully AI-generated.
 */
class VorticityPoissonOperator
{
    VorticityDEC& m_dec;
    int const m_cells;
    Field m_input, m_output;
    std::optional<sil::feec::MixedHodgeSystem<2, 3, VorticityDEC, Field::memory_space>> m_mixed;
    std::optional<sil::feec::HodgeLaplacian<2, 3, VorticityDEC, Field::memory_space>> m_direct;

public:
    static constexpr bool IS_LINEAR = true, IS_SYMMETRIC = true;
    bool const symmetric;
    bool is_symmetric() const
    {
        return symmetric;
    }
    VorticityPoissonOperator(VorticityDEC& dec, StructuredGrid const& grid)
        : m_dec(dec)
        , m_cells(grid.cells)
        , symmetric(grid.configuration.feec || !grid.mapped_hodge)
    {
        if (grid.configuration.direct_feec())
            m_direct.emplace(dec, 3 * m_cells, 3 * m_cells, m_cells);
        else if (grid.configuration.feec)
            m_mixed.emplace(dec, 3 * m_cells, 3 * m_cells, m_cells);
        else {
            m_input = Field("poisson_input", 3, m_cells);
            m_output = Field("poisson_output", 3, m_cells);
        }
    }
    auto const& mixed_system() const
    {
        return m_mixed;
    }
    std::size_t size() const
    {
        return m_mixed ? m_mixed->size() : 3 * std::size_t(m_cells);
    }
    template <class Input, class Output>
    void apply(Kokkos::DefaultExecutionSpace const& exec, Input const& source, Output const& target)
            const
    {
        if (m_direct) {
            m_direct->apply(exec, source, target);
            return;
        }
        if (m_mixed) {
            m_mixed->apply(exec, source, target);
            return;
        }
        Field const input = m_input, output = m_output;
        int const cells = m_cells;
        Kokkos::parallel_for(
                "unpack_poisson_vector",
                Kokkos::RangePolicy<>(exec, 0, cells),
                KOKKOS_LAMBDA(int i) {
                    for (int c = 0; c < 3; ++c)
                        input(c, i) = source(c * cells + i, 0);
                });
        m_dec.positive_laplacian(input, output);
        Kokkos::parallel_for(
                "pack_poisson_vector",
                Kokkos::RangePolicy<>(exec, 0, cells),
                KOKKOS_LAMBDA(int i) {
                    for (int c = 0; c < 3; ++c)
                        target(c * cells + i, 0) = output(c, i);
                });
    }
};

/** Evolve W=dU, reconstruct B=*A by Delta_H B=W, and recover U=delta B.
 * The closed two-cochain gauge dB=0 is the Coulomb gauge div A=0.
 * Harmonic velocity is evolved separately when an external force has nonzero
 * mean.
 * \important This operator and documentation is fully AI-generated.
 */
class IncompressibleSolver
{
    StructuredGrid& m_grid;
    VorticityDEC& m_dec;
    VorticityPoissonOperator m_poisson;
    PoissonSolver m_solver;
    PressureReconstruction m_pressure;
    similie::physics::fluid::IncompressibleNavierStokes const m_physics;
    Field m_potential, m_one, m_transport, m_transport_one, m_lap, m_poisson_rhs,
            m_poisson_solution, m_check;

public:
    Field velocity, vorticity, vector_potential, pressure;
    std::int64_t total_iterations = 0;
    double reconstruction_seconds = 0, last_relative_residual = 0;
    double gauge_rms = 0, vorticity_divergence_rms = 0, curl_residual_rms = 0;
    std::array<double, 3> mean_velocity {}, mean_rate {};
    IncompressibleSolver(StructuredGrid& grid, VorticityDEC& forms)
        : m_grid(grid)
        , m_dec(forms)
        , m_poisson(m_dec, grid)
        , m_solver(grid.n, 3, grid.h)
        , m_pressure(grid, m_dec)
        , m_physics(1, Reference::viscosity)
        , m_potential("dual_vector_potential", 3, grid.cells)
        , m_one("velocity_cochain", 3, grid.cells)
        , m_transport("vorticity_transport", 3, grid.cells)
        , m_transport_one("transport_cochain", 3, grid.cells)
        , m_lap("vorticity_hodge_laplacian", 3, grid.cells)
        , m_poisson_rhs("vector_poisson_rhs", m_poisson.size(), 1)
        , m_poisson_solution("vector_poisson_solution", m_poisson.size(), 1)
        , m_check("curl_check", 3, grid.cells)
        , velocity("reconstructed_velocity", 3, grid.cells)
        , vorticity("reconstructed_vorticity", 3, grid.cells)
        , vector_potential("vector_potential", 3, grid.cells)
        , pressure(m_pressure.pressure)
    {
    }

    void initialize(Field const& state)
    {
        // The analytic vector potential A_z=sin(x) sin(y) cos(z) gives the
        // Taylor-Green velocity. Reduce *A, then initialize U=delta(*A) and W=dU.
        // Project the nodal potential over its faces before applying delta
        // and d. This preserves both discrete constraints and cell placement.
        auto const mapping = m_grid.mapping;
        Field const potential = m_transport;
        Kokkos::parallel_for(
                "initial_velocity_potential",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    auto const [x, y, z] = mapping.position(i);
                    potential(0, i) = 0;
                    potential(1, i) = 0;
                    potential(2, i) = sin(x) * sin(y) * cos(z);
                });
        m_dec.reduce_two_form(potential, m_potential, true);
        m_dec.codifferential(m_potential, m_one);
        m_dec.derivative_one_form(m_one, state);
    }
    void reconstruct_velocity(Field const& state, Field const& output)
    {
        ProfilingRegion const region("velocity/reconstruction");
        std::chrono::steady_clock::time_point const start = std::chrono::steady_clock::now();
        // Remove only roundoff-sized harmonic means; a nonzero physical mean
        // vorticity is incompatible with a periodic vector potential.
        Field const rhs = m_poisson_rhs;
        bool const feec = m_grid.configuration.feec;
        int const cells = m_grid.cells;
        for (int c = 0; c < 3; ++c) {
            double sum, norm;
            Kokkos::parallel_reduce(
                    "vorticity_mean",
                    cells,
                    KOKKOS_LAMBDA(int i, double& value) { value += state(c, i); },
                    sum);
            Kokkos::parallel_reduce(
                    "vorticity_component_norm",
                    cells,
                    KOKKOS_LAMBDA(int i, double& value) { value += state(c, i) * state(c, i); },
                    norm);
            double const mean = sum / cells;
            if (std::abs(mean) > 1e-10 * std::max(std::sqrt(norm / cells), m_grid.h * m_grid.h))
                throw std::runtime_error("Periodic vorticity has a nonzero harmonic mean");
            Kokkos::parallel_for(
                    "mean_zero_vorticity_rhs",
                    cells,
                    KOKKOS_LAMBDA(int i) {
                        rhs(feec ? 3 * i + c : c * cells + i, 0) = state(c, i) - mean;
                    });
        }
        if (feec)
            m_dec.mass<2>(rhs);
        similie::solvers::StrongFormulationSolverSettings const settings
                = m_solver.settings(m_poisson.mixed_system(), m_grid);
        Field const solution = m_poisson_solution;
        similie::solvers::StrongFormulationSolverDiagnostics const diagnostics
                = profiled_poisson_solve(
                        "vector-potential",
                        Kokkos::DefaultExecutionSpace(),
                        m_poisson,
                        rhs,
                        solution,
                        settings);
        if (!std::isfinite(diagnostics.final_relative_residual)
            || diagnostics.final_relative_residual > 10 * settings.relative_tolerance)
            throw std::runtime_error("Vector-potential reconstruction did not converge");
        total_iterations += diagnostics.iterations;
        last_relative_residual = diagnostics.final_relative_residual;
        Field const potential = m_potential;
        Kokkos::parallel_for(
                "unpack_vector_potential",
                cells,
                KOKKOS_LAMBDA(int i) {
                    for (int c = 0; c < 3; ++c)
                        potential(c, i) = solution(feec ? 3 * i + c : c * cells + i, 0);
                });
        // Constant two-cochains are harmonic only in the uniform case.
        // On mapped grids retain the representative chosen by the solve.
        for (int c = 0; !m_grid.mapped_hodge && c < 3; ++c) {
            double sum;
            Kokkos::parallel_reduce(
                    "potential_mean",
                    cells,
                    KOKKOS_LAMBDA(int i, double& value) { value += potential(c, i); },
                    sum);
            double const mean = sum / cells;
            Kokkos::parallel_for(
                    "zero_mean_vector_potential",
                    cells,
                    KOKKOS_LAMBDA(int i) {
                        potential(c, i) -= mean;
                        solution(feec ? 3 * i + c : c * cells + i, 0) = potential(c, i);
                    });
        }
        // Check the actual DEC residual, independently of the Krylov logger.
        if (m_poisson.mixed_system()) {
            // The lower unknown is h delta B. For closed vorticity the
            // Coulomb constraint gives dB=0, so dU must reproduce W.
            Field const edges = m_one;
            double const h = m_grid.h;
            Kokkos::parallel_for(
                    "mixed velocity flux",
                    cells,
                    KOKKOS_LAMBDA(int i) {
                        for (int c = 0; c < 3; ++c)
                            edges(c, i) = solution(3 * cells + 3 * i + c, 0) / h;
                    });
            m_dec.derivative_one_form(m_one, m_check);
        } else if (feec) {
            m_dec.codifferential(m_potential, m_one);
            m_dec.derivative_one_form(m_one, m_check);
        } else
            m_dec.positive_laplacian(m_potential, m_check);
        Field const check = m_check;
        double residual_norm, rhs_norm;
        Kokkos::parallel_reduce(
                "vector_potential_true_residual",
                cells,
                KOKKOS_LAMBDA(int i, double& sum) {
                    for (int c = 0; c < 3; ++c) {
                        double const difference
                                = check(c, i) - (feec ? state(c, i) : rhs(c * cells + i, 0));
                        sum += difference * difference;
                    }
                },
                residual_norm);
        Kokkos::parallel_reduce(
                "vector_potential_rhs_norm",
                cells,
                KOKKOS_LAMBDA(int i, double& sum) {
                    for (int c = 0; c < 3; ++c) {
                        double const value = feec ? state(c, i) : rhs(c * cells + i, 0);
                        sum += value * value;
                    }
                },
                rhs_norm);
        last_relative_residual
                = rhs_norm == 0 ? std::sqrt(residual_norm) : std::sqrt(residual_norm / rhs_norm);
        if (!std::isfinite(last_relative_residual)
            || last_relative_residual > 10 * settings.relative_tolerance)
            throw std::runtime_error("Vector-potential true DEC residual is too large");
        if (!feec)
            m_dec.codifferential(m_potential, m_one);
        reconstruct_velocity_form(output, mean_velocity, FormSampling::Vertex);
        Kokkos::fence("vector_potential_reconstruction");
        reconstruction_seconds
                += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    void reconstruct_velocity_form(
            Field const& output,
            std::array<double, 3> harmonic,
            FormSampling sampling)
    {
        // The mean and its dual use logical components. Include the
        // physical constant in the cochain before applying the metric.
        if (sampling != FormSampling::Vertex) {
            m_dec.reconstruct_one_form(m_one, output, sampling, harmonic);
            return;
        }
        m_dec.reconstruct_one_form(m_one, output, sampling);
        Kokkos::parallel_for(
                "velocity_harmonic",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    for (int a = 0; a < 3; ++a)
                        output(a, i) += harmonic[a];
                });
    }

    void monitor_quadratic_forms(
            Field const& state,
            Field const& rhs,
            Field const& speed2,
            Field const& omega2,
            Field const& rate)
    {
        // Pair each mean with its mass-weighted dual. The normalized
        // mass preserves the harmonic velocity.
        m_dec.reconstruct_two_form(state, m_transport, FormSampling::Mean);
        m_dec.reconstruct_two_form(state, m_lap, FormSampling::WeightedMean);
        KokkosBlas::dot(Kokkos::subview(omega2, 0, Kokkos::ALL), m_transport, m_lap);
        reconstruct_velocity_form(m_transport, mean_velocity, FormSampling::Mean);
        reconstruct_velocity_form(m_lap, mean_velocity, FormSampling::WeightedMean);
        KokkosBlas::dot(Kokkos::subview(speed2, 0, Kokkos::ALL), m_transport, m_lap);
        // Periodic adjointness gives <delta B, U_t>_1 = <B, W_t>_2.
        // Only the harmonic part of U needs to be paired separately.
        m_dec.reconstruct_two_form(rhs, m_transport, FormSampling::Mean);
        m_dec.reconstruct_two_form(m_potential, m_lap, FormSampling::WeightedMean);
        KokkosBlas::dot(Kokkos::subview(rate, 0, Kokkos::ALL), m_transport, m_lap);
    }
    Field const& velocity_cochain() const
    {
        return m_one;
    }
    void assemble_transport(Field const& state, Field const& acceleration, Field const& rate = {})
    {
        // W_t = -L_u W + d(force) before viscosity. Pressure needs the
        // corresponding momentum source, even outside a time step.
        if (rate.data()) {
            m_dec.lie_derivative_closed(m_one, state, rate, m_transport_one, mean_velocity);
            KokkosBlas::scal(field_entries(rate), -1., field_entries(rate));
        } else
            m_dec.interior_product(m_one, state, m_transport_one, mean_velocity);
        KokkosBlas::scal(field_entries(m_transport_one), -1., field_entries(m_transport_one));
        if (acceleration.data()) {
            m_dec.project_one_form(acceleration, m_transport);
            KokkosBlas::axpby(1.0, field_entries(m_transport), 1.0, field_entries(m_transport_one));
            if (rate.data()) {
                m_dec.derivative_one_form(m_transport, m_check);
                KokkosBlas::axpby(1., field_entries(m_check), 1., field_entries(rate));
            }
        }
    }
    void rhs(
            Field const& state,
            Field const& result,
            bool reconstruct_pressure = false,
            Field const& acceleration = Field(),
            bool velocity_reconstructed = false)
    {
        ProfilingRegion const region("equations/incompressible-vorticity");
        if (!velocity_reconstructed)
            reconstruct_velocity(state, velocity);
        m_dec.reconstruct_two_form(state, vorticity, FormSampling::Vertex);
        similie::physics::fluid::IncompressibleNavierStokes const physics = m_physics;
        assemble_transport(state, acceleration, result);
        if (m_grid.configuration.feec) {
            // W = dU is closed, hence its viscous flux is delta W and
            // only d(delta W) contributes. Keep the flux as a one-cochain.
            m_dec.codifferential(state, m_transport);
            m_dec.derivative_one_form(m_transport, m_lap);
        } else
            m_dec.positive_laplacian(state, m_lap);
        m_dec.reconstruct_two_form(result, m_transport);
        m_dec.reconstruct_two_form(m_lap, m_check);
        Field const lap = m_check, curl = m_transport;
        Kokkos::parallel_for(
                "vorticity_evolution",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    sil::exterior::Form<std::array<double, 3>> const
                            transport {curl(0, i), curl(1, i), curl(2, i)};
                    sil::exterior::Form<std::array<double, 3>> const
                            diffusion {-lap(0, i), -lap(1, i), -lap(2, i)};
                    sil::exterior::Form<std::array<double, 3>> const rate
                            = physics(transport, diffusion);
                    for (int c = 0; c < 3; ++c)
                        curl(c, i) = rate[c];
                });
        m_dec.reduce_two_form(m_transport, result);
        if (reconstruct_pressure) {
            m_pressure.compute_pressure(velocity, pressure, 0.0, m_transport_one);
            monitor_constraints(state);
        }
    }
    void compute_pressure(
            Field const& state,
            Field const& output,
            double mean_pressure = 0,
            Field const& acceleration = Field(),
            bool velocity_reconstructed = false)
    {
        if (!velocity_reconstructed)
            reconstruct_velocity(state, velocity);
        m_dec.reconstruct_two_form(state, vorticity, FormSampling::Vertex);
        assemble_transport(state, acceleration);
        m_pressure.compute_pressure(velocity, output, mean_pressure, m_transport_one);
    }
    void divergence(Field const& output)
    {
        m_dec.negative_codifferential_one_form(m_one, output);
    }
    void observe_fields(
            Field const& state,
            Field const& observed_velocity,
            Field const& observed_vorticity,
            Field const& observed_potential)
    {
        m_dec.reconstruct_one_form(m_one, observed_velocity, FormSampling::Vertex);
        m_dec.reconstruct_two_form(state, observed_vorticity, FormSampling::Vertex);
        m_dec.reconstruct_two_form(m_potential, observed_potential, FormSampling::Vertex);
        std::array<double, 3> const harmonic = mean_velocity;
        Kokkos::parallel_for(
                "observed_velocity_harmonic",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    for (int a = 0; a < 3; ++a)
                        observed_velocity(a, i) += harmonic[a];
                });
    }
    void monitor_constraints(Field const& state)
    {
        vorticity_divergence_rms = m_dec.closure_rms(state);
        gauge_rms = m_dec.closure_rms(m_potential);
        m_dec.reconstruct_two_form(m_potential, vector_potential);
        m_dec.derivative_one_form(m_one, m_check);
        Field const check = m_check;
        double sum;
        Kokkos::parallel_reduce(
                "velocity_curl_residual",
                m_grid.cells,
                KOKKOS_LAMBDA(int i, double& value) {
                    for (int c = 0; c < 3; ++c) {
                        double const error = check(c, i) - state(c, i);
                        value += error * error;
                    }
                },
                sum);
        curl_residual_rms = std::sqrt(sum / m_grid.cells) / (m_grid.h * m_grid.h);
        if (vorticity_divergence_rms > 1e-8 || gauge_rms > 1e-8 || curl_residual_rms > 1e-8)
            throw std::runtime_error(
                    "Vorticity/vector-potential DEC constraints are not satisfied");
    }
};

} // namespace taylor_green_vortex
