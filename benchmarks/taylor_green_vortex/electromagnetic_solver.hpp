// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <similie/physics/coupled_fluid_electromagnetism.hpp>
#include <similie/physics/electrodynamics/resistive_electrodynamics.hpp>
#include <similie/physics/electromagnetism/resistive_electromagnetism.hpp>
#include <similie/physics/magnetodynamics/resistive_magnetodynamics.hpp>

#include <KokkosBlas1_axpby.hpp>
#include <KokkosBlas1_dot.hpp>
#include <KokkosBlas1_scal.hpp>

#include "configuration.hpp"
#include "solvers.hpp"

namespace taylor_green_vortex {
/** Fixed nondimensional extension parameters, independent of resolution.
 * \important This documentation is fully AI-generated.
 */
struct ElectromagneticReference
{
    static constexpr double permittivity = 1, permeability = 1;
    static constexpr double guide_field = 0.25, magnetic_amplitude = 0.15;
    static constexpr double potential_amplitude = 0.1;
    static constexpr double magnetic_resistivity = 0.001;
    static constexpr double electric_resistivity = 10;
};

/** EHD: evolve charge and reconstruct electrostatic D by a periodic Gauss
 * solve. MHD: evolve closed primal magnetic two-cochains. FMHD: also evolve
 * electric one-cochains and charge, using the same current in Ampere and
 * continuity. Native d and delta give d B_t=0 and (div D-charge)_t=0 in FMHD.
 * Fluid energy is evolved separately with J.E, paired on the same edges as
 * Ampere/Ohm. The library assembly's Fluid energy convention applies here.
 * \important This operator and documentation is fully AI-generated.
 */
class ElectromagneticSolver
{
    StructuredGrid& m_grid;
    VorticityDEC& m_dec;
    ScalarPoissonOperator m_poisson;
    PoissonSolver m_solver;
    Configuration const& m_configuration;
    Field m_initial, m_stage, m_rate, m_b, m_d, m_j, m_e, m_curl, m_ampere, m_work, m_motional,
            m_edges, m_current_edges, m_electric_edges, m_motional_edges, m_displacement_edges,
            m_magnetic_faces, m_poisson_rhs, m_poisson_solution;

public:
    // NVCC requires methods enclosing extended device lambdas to be public.
    void potential_displacement()
    {
        // D = -epsilon d phi is already an edge cochain. A vertex
        // observation followed by projection would discard modes.
        m_dec.derivative_scalar(potential, m_d);
        KokkosBlas::
                scal(field_entries(m_d),
                     -ElectromagneticReference::permittivity,
                     field_entries(m_d));
    }
    void reconstruct_electrostatic()
    {
        ProfilingRegion const region("electric-potential/reconstruction");
        Field const charge = charge_density, source = m_poisson_rhs;
        auto const weights = m_grid.volume;
        double mean, square;
        Kokkos::parallel_reduce(
                "net_charge",
                m_grid.cells,
                KOKKOS_LAMBDA(int i, double& sum) { sum += weights(i) * charge(0, i); },
                mean);
        Kokkos::parallel_reduce(
                "charge_norm",
                m_grid.cells,
                KOKKOS_LAMBDA(int i, double& sum) {
                    sum += weights(i) * charge(0, i) * charge(0, i);
                },
                square);
        mean /= m_grid.total_volume;
        if (std::abs(mean) > 1e-10 * std::max(std::sqrt(square / m_grid.total_volume), 1e-12))
            throw std::runtime_error("Periodic EHD requires zero net charge");
        Kokkos::parallel_for(
                "electric_poisson_source",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    source(i, 0) = (charge(0, i) - mean) / ElectromagneticReference::permittivity;
                });
        if (m_configuration.feec)
            m_dec.mass<0>(source);
        similie::solvers::StrongFormulationSolverSettings const settings
                = m_solver.settings(m_poisson.mixed_system(), m_grid);
        similie::solvers::StrongFormulationSolverDiagnostics const result = profiled_poisson_solve(
                "electric-potential",
                Kokkos::DefaultExecutionSpace(),
                m_poisson,
                source,
                m_poisson_solution,
                settings);
        if (!std::isfinite(result.final_relative_residual)
            || result.final_relative_residual > 1e-10)
            throw std::runtime_error("Electrostatic reconstruction did not converge");
        poisson_iterations += result.iterations;
        Field const phi = potential, solution = m_poisson_solution;
        Kokkos::parallel_for(
                "unpack_electric_potential",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) { phi(0, i) = solution(i, 0); });
        double sum;
        Kokkos::parallel_reduce(
                "electric_potential_mean",
                m_grid.cells,
                KOKKOS_LAMBDA(int i, double& value) { value += weights(i) * phi(0, i); },
                sum);
        double const shift = sum / m_grid.total_volume;
        Kokkos::parallel_for(
                "electric_potential_gauge",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    phi(0, i) -= shift;
                    solution(i, 0) = phi(0, i);
                });
        if (m_poisson.mixed_system()) {
            Field const displacement_cochain = m_d;
            int const cells = m_grid.cells;
            double const scale = -m_grid.h * ElectromagneticReference::permittivity;
            Kokkos::parallel_for(
                    "mixed electric flux",
                    cells,
                    KOKKOS_LAMBDA(int i) {
                        for (int c = 0; c < 3; ++c)
                            displacement_cochain(c, i) = scale * solution(cells + 3 * i + c, 0);
                    });
        } else
            potential_displacement();
    }

    // State slots: charge, D(one-cochain)[3], B(two-cochain)[3]. Inactive slots stay zero.
    Field state, induction, displacement, electric_field, current, charge_density, potential, force,
            fluid_power, joule_heating, gauss_error;
    std::int64_t poisson_iterations = 0;
    double evaluation_seconds = 0;
    ElectromagneticSolver(StructuredGrid& grid, VorticityDEC& forms)
        : m_grid(grid)
        , m_dec(forms)
        , m_poisson(grid, forms, grid.configuration.coupling == Coupling::EHD)
        , m_solver(grid.n, 1, grid.h)
        , m_configuration(grid.configuration)
        , m_initial("initial_em", 7, grid.cells)
        , m_stage("stage_em", 7, grid.cells)
        , m_rate("rate_em", 7, grid.cells)
        , m_b("induction_cochain", 3, grid.cells)
        , m_d("displacement_cochain", 3, grid.cells)
        , m_j("current_cochain", 3, grid.cells)
        , m_e("electric_cochain", 3, grid.cells)
        , m_curl("faraday_curl", 3, grid.cells)
        , m_ampere("ampere_curl", 3, grid.cells)
        , m_work("em_divergence", 1, grid.cells)
        , m_motional("motional_electric", 3, grid.cells)
        , m_edges("em_edge_values", 3, grid.cells)
        , m_current_edges("current_edges", 3, grid.cells)
        , m_electric_edges("electric_edges", 3, grid.cells)
        , m_motional_edges("motional_edges", 3, grid.cells)
        , m_displacement_edges("displacement_edges", 3, grid.cells)
        , m_magnetic_faces("magnetic_faces", 3, grid.cells)
        , m_poisson_rhs("electric_poisson_rhs", m_poisson.size(), 1)
        , m_poisson_solution("electric_poisson_solution", m_poisson.size(), 1)
        , state("em_state", 7, grid.cells)
        , induction("induction", 3, grid.cells)
        , displacement("displacement", 3, grid.cells)
        , electric_field("electric_field", 3, grid.cells)
        , current("current", 3, grid.cells)
        , charge_density("charge_density", 1, grid.cells)
        , potential("electric_potential", 1, grid.cells)
        , force("lorentz_force", 3, grid.cells)
        , fluid_power("electric_work", 1, grid.cells)
        , joule_heating("joule_heating", 1, grid.cells)
        , gauss_error("gauss_error", 1, grid.cells)
    {
        reset();
    }

    bool magnetic() const
    {
        return m_configuration.coupling != Coupling::EHD;
    }
    bool electric() const
    {
        return m_configuration.coupling != Coupling::MHD;
    }
    void reset()
    {
        Kokkos::deep_copy(state, 0.0);
        Kokkos::deep_copy(m_b, 0.0);
        Kokkos::deep_copy(m_d, 0.0);
        Kokkos::deep_copy(potential, 0.0);
        auto const map = m_grid.mapping;
        Field const faces = m_edges, phi = potential;
        Kokkos::parallel_for(
                "electromagnetic_initial_condition",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    auto const [x, y, z] = map.position(i);
                    double const amplitude = ElectromagneticReference::magnetic_amplitude;
                    faces(0, i) = 0;
                    faces(1, i) = 0;
                    faces(2, i) = amplitude * sin(x) * sin(y) * sin(z);
                    phi(0, i) = ElectromagneticReference::potential_amplitude * cos(x) * cos(y)
                                * cos(z);
                });
        if (magnetic()) {
            m_dec.project_one_form(faces, m_e, false);
            m_dec.derivative_one_form(m_e, m_b);
            Kokkos::parallel_for(
                    "magnetic_harmonic_coefficient",
                    m_grid.cells,
                    KOKKOS_LAMBDA(int i) {
                        faces(0, i) = 0;
                        faces(1, i) = 0;
                        faces(2, i) = ElectromagneticReference::guide_field;
                    });
            // The guide field is closed. Integrate the mapped face with
            // its corner geometry, independently of the interpolation
            // of the periodic potential.
            m_dec.reduce_two_form(faces, m_curl, bool(m_grid.mapped_hodge), true);
            KokkosBlas::axpby(1.0, field_entries(m_curl), 1.0, field_entries(m_b));
        }
        if (electric()) {
            potential_displacement();
            m_dec.negative_codifferential_one_form(m_d, charge_density);
        } else
            Kokkos::deep_copy(charge_density, 0.0);
        Field const q = state, b = m_b, d = m_d, charge = charge_density;
        Kokkos::parallel_for(
                "pack_initial_em_state",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    q(0, i) = charge(0, i);
                    for (int a = 0; a < 3; ++a) {
                        q(a + 1, i) = d(a, i);
                        q(a + 4, i) = b(a, i);
                    }
                });
    }
    // Reconstruct geometry-dependent fields, then evaluate exchange and all EM rates.
    void evaluate(Field const& velocity, IncompressibleSolver const* fluid)
    {
        ProfilingRegion const region("electromagnetic/evaluate");
        std::chrono::steady_clock::time_point const started = std::chrono::steady_clock::now();
        Coupling const coupling = m_configuration.coupling;
        bool const resistive = m_configuration.transport == Transport::Resistive;
        Field const q = state, b = m_b, d = m_d, charge = charge_density;
        Kokkos::parallel_for(
                "unpack_em_state",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    charge(0, i) = q(0, i);
                    for (int a = 0; a < 3; ++a) {
                        d(a, i) = q(a + 1, i);
                        b(a, i) = q(a + 4, i);
                    }
                });
        if (coupling == Coupling::EHD)
            reconstruct_electrostatic();
        m_dec.reconstruct_two_form(b, induction, FormSampling::Vertex);
        m_dec.reconstruct_one_form(d, displacement, FormSampling::Vertex);
        Field const ampere = m_ampere;
        if (magnetic()) {
            ProfilingRegion const equation_region("equation/ampere");
            m_dec.codifferential(b, ampere);
            Kokkos::parallel_for(
                    "magnetic_field_curl",
                    m_grid.cells,
                    KOKKOS_LAMBDA(int i) {
                        for (int a = 0; a < 3; ++a)
                            ampere(a, i) /= ElectromagneticReference::permeability;
                    });
        } else
            Kokkos::deep_copy(ampere, 0.0);
        Field const j = m_j, e = m_e, motion = m_motional, work = m_edges;
        Field const bn = induction, dn = displacement;
        if (coupling == Coupling::MHD) {
            // B_t = -L_u B - d(eta J). The ideal electric field is i_u B.
            // Compressible velocity comes from primitive variables at vertices.
            if (!fluid)
                m_dec.project_one_form(velocity, work, false);
            m_dec.lie_derivative_closed(
                    fluid ? fluid->velocity_cochain() : work,
                    b,
                    m_curl,
                    e,
                    fluid ? fluid->mean_velocity : std::array<double, 3> {});
            Kokkos::deep_copy(j, ampere);
            if (resistive) {
                // Evaluate the material law on reconstructed forms and use
                // the same resistive one-cochain for work and Faraday.
                m_dec.reconstruct_one_form(j, motion);
                Kokkos::parallel_for(
                        "mhd_resistive_field",
                        m_grid.cells,
                        KOKKOS_LAMBDA(int i) {
                            similie::physics::magnetodynamics::ResistiveMagnetodynamics const
                                    model(ElectromagneticReference::permeability,
                                          ElectromagneticReference::magnetic_resistivity);
                            sil::exterior::Form<std::array<double, 3>> const conduction
                                    = model.ohm_electric_field(
                                            {},
                                            {},
                                            {motion(0, i), motion(1, i), motion(2, i)});
                            for (int a = 0; a < 3; ++a)
                                motion(a, i) = conduction[a];
                        });
                m_dec.reduce_one_form(motion, work);
                KokkosBlas::axpby(1., field_entries(work), 1., field_entries(e));
                m_dec.derivative_one_form(work, m_motional_edges);
                KokkosBlas::axpby(1., field_entries(m_motional_edges), 1., field_entries(m_curl));
            }
        } else {
            // Evaluate sector laws on reconstructed coefficient fields.
            Kokkos::parallel_for(
                    "electromagnetic_transport",
                    m_grid.cells,
                    KOKKOS_LAMBDA(int i) {
                        sil::exterior::Form<std::array<double, 3>> const
                                u {velocity(0, i), velocity(1, i), velocity(2, i)};
                        sil::exterior::Form<std::array<double, 3>> const
                                magnetic {bn(0, i), bn(1, i), bn(2, i)};
                        similie::physics::electromagnetism::Electromagnetism const maxwell_model(
                                ElectromagneticReference::permittivity,
                                ElectromagneticReference::permeability);
                        similie::physics::electrodynamics::Electrodynamics const electric_model(
                                ElectromagneticReference::permittivity);
                        sil::exterior::Form<std::array<double, 3>> const motional
                                = maxwell_model.rest_frame_electric_field(u, {}, magnetic);
                        sil::exterior::Form<std::array<double, 3>> const advected
                                = electric_model.current(
                                        sil::exterior::Form<double>(charge(0, i)),
                                        u,
                                        {});
                        for (int a = 0; a < 3; ++a) {
                            motion(a, i) = motional[a];
                            work(a, i) = advected[a];
                        }
                    });
            // Material laws receive pointwise fields; reduce only their results.
            Kokkos::deep_copy(m_motional_edges, motion);
            // E=D/epsilon is a linear map on the same edges. Retain all
            // modes (including Nyquist) for Faraday and electric work.
            m_dec.reconstruct_one_form(d, m_displacement_edges);
            Field const edge_d = m_displacement_edges;
            Field const electric_values = electric_field;
            Kokkos::parallel_for(
                    "electric_ohm_law",
                    m_grid.cells,
                    KOKKOS_LAMBDA(int i) {
                        similie::physics::electrodynamics::ResistiveElectrodynamics const
                                model(ElectromagneticReference::permittivity,
                                      ElectromagneticReference::electric_resistivity);
                        sil::exterior::Form<std::array<double, 3>> effective_displacement {};
                        for (int a = 0; a < 3; ++a)
                            effective_displacement[a]
                                    = dn(a, i)
                                      + (coupling == Coupling::FMHD
                                                 ? model.permittivity * motion(a, i)
                                                 : 0);
                        sil::exterior::Form<std::array<double, 3>> const electric
                                = model.electric_field({edge_d(0, i), edge_d(1, i), edge_d(2, i)});
                        sil::exterior::Form<std::array<double, 3>> const conduction
                                = model.conduction_current(effective_displacement);
                        for (int a = 0; a < 3; ++a) {
                            electric_values(a, i) = electric[a];
                            if (resistive)
                                work(a, i) += conduction[a];
                        }
                    });
            m_dec.reduce_one_form(electric_values, e);
            m_dec.project_one_form(work, j);
        }
        m_dec.reconstruct_one_form(j, current, FormSampling::Vertex);
        m_dec.reconstruct_one_form(e, electric_field, FormSampling::Vertex);
        Field const jn = current, acceleration = force;
        Kokkos::parallel_for(
                "lorentz_force",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    sil::exterior::Form<std::array<double, 3>> const
                            current_value {jn(0, i), jn(1, i), jn(2, i)};
                    sil::exterior::Form<std::array<double, 3>> const
                            magnetic {bn(0, i), bn(1, i), bn(2, i)};
                    sil::exterior::Form<std::array<double, 3>> const
                            electric_displacement {dn(0, i), dn(1, i), dn(2, i)};
                    similie::physics::CoupledFluidElectromagnetism<
                            CompressiblePhysics,
                            similie::physics::electromagnetism::Electromagnetism> const
                            model(Reference::model(),
                                  similie::physics::electromagnetism::Electromagnetism(
                                          ElectromagneticReference::permittivity,
                                          ElectromagneticReference::permeability));
                    sil::exterior::Form<std::array<double, 3>> const force_value
                            = model.coupling_sources(
                                           {{},
                                            {sil::exterior::Form<double>(charge(0, i)),
                                             electric_displacement,
                                             magnetic}},
                                           current_value)
                                      .momentum_source;
                    for (int a = 0; a < 3; ++a)
                        acceleration(a, i) = force_value[a];
                });
        // Pair J and E with the same discrete Hodge mass as Ampere and
        // Faraday. Weight one argument and keep point samples for material laws.
        m_dec.reconstruct_one_form(j, m_current_edges, FormSampling::WeightedMean);
        m_dec.reconstruct_one_form(e, m_electric_edges, FormSampling::Mean);
        Field const je = m_current_edges, ee = m_electric_edges, me = m_motional_edges,
                    power = fluid_power;
        auto const heating = Kokkos::subview(joule_heating, 0, Kokkos::ALL);
        KokkosBlas::dot(Kokkos::subview(power, 0, Kokkos::ALL), je, ee);
        if (!resistive)
            Kokkos::deep_copy(heating, 0.0);
        else if (coupling == Coupling::MHD) {
            KokkosBlas::dot(heating, current, current);
            KokkosBlas::scal(heating, ElectromagneticReference::magnetic_resistivity, heating);
        } else {
            // Joule heating uses the electric field in the material rest frame.
            Kokkos::deep_copy(ee, electric_field);
            KokkosBlas::
                    axpby(coupling == Coupling::FMHD ? 1.0 : 0.0,
                          field_entries(me),
                          1.0,
                          field_entries(ee));
            KokkosBlas::dot(heating, ee, ee);
            KokkosBlas::
                    scal(heating, 1.0 / ElectromagneticReference::electric_resistivity, heating);
        }
        {
            ProfilingRegion const equation_region("equation/charge-continuity");
            m_dec.negative_codifferential_one_form(j, m_work);
        }
        {
            ProfilingRegion const equation_region("equation/faraday");
            // Full Maxwell evolves D independently. Its electric field
            // cannot be inferred from transport of the magnetic flux.
            if (coupling == Coupling::FMHD)
                m_dec.derivative_one_form(e, m_curl);
            else if (coupling == Coupling::EHD)
                Kokkos::deep_copy(m_curl, 0.0);
        }
        ProfilingRegion assembly_region("shared-electromagnetic-assembly");
        // Maxwell evolution combines like components on their native
        // edges/faces. Use the same current cochain as charge continuity.
        m_dec.reconstruct_one_form(j, m_motional_edges);
        Field const edge_current = m_motional_edges;
        m_dec.reconstruct_one_form(ampere, m_current_edges);
        m_dec.reconstruct_two_form(m_curl, m_electric_edges);
        Field const rate = m_rate, div = m_work, curl = m_electric_edges,
                    ampere_value = m_current_edges, electric_rate = m_displacement_edges,
                    magnetic_rate = m_magnetic_faces;
        Kokkos::parallel_for(
                "electromagnetic_evolution",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    similie::physics::electromagnetism::Electromagnetism const
                            model(ElectromagneticReference::permittivity,
                                  ElectromagneticReference::permeability);
                    similie::physics::electromagnetism::Electromagnetism::State const update
                            = model(sil::exterior::Form<double>(div(0, i)),
                                    {ampere_value(0, i), ampere_value(1, i), ampere_value(2, i)},
                                    {curl(0, i), curl(1, i), curl(2, i)},
                                    {edge_current(0, i), edge_current(1, i), edge_current(2, i)});
                    rate(0, i) = coupling == Coupling::MHD
                                         ? 0
                                         : static_cast<double>(update.charge_density);
                    for (int a = 0; a < 3; ++a) {
                        electric_rate(a, i)
                                = coupling == Coupling::FMHD ? update.displacement[a] : 0;
                        magnetic_rate(a, i) = update.induction[a];
                    }
                });
        m_dec.reduce_one_form(electric_rate, m_ampere);
        m_dec.reduce_two_form(magnetic_rate, m_curl);
        Field const reduced_electric_rate = m_ampere, reduced_magnetic_rate = m_curl;
        Kokkos::parallel_for(
                "pack_electromagnetic_rates",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    for (int a = 0; a < 3; ++a) {
                        rate(a + 1, i) = reduced_electric_rate(a, i);
                        rate(a + 4, i) = reduced_magnetic_rate(a, i);
                    }
                });
        assembly_region.end();
        ProfilingRegion const constraint_region("gauss-constraint");
        m_dec.negative_codifferential_one_form(d, gauss_error);
        Field const residual = gauss_error;
        Kokkos::parallel_for(
                "gauss_constraint",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) { residual(0, i) -= charge(0, i); });
        Kokkos::fence("electromagnetic_evaluation_complete");
        evaluation_seconds
                += std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                           .count();
    }
    void begin_step()
    {
        Kokkos::deep_copy(m_initial, state);
    }
    void advance_stage(int step, double dt)
    {
        ProfilingRegion const region("electromagnetic/ssprk3-update");
        Field const q = state, initial = m_initial, rate = m_rate, stage = m_stage;
        double const weight = step == 0 ? 0 : (step == 1 ? 0.75 : 1.0 / 3.0);
        Kokkos::parallel_for(
                "electromagnetic_ssprk3",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    for (int c = 0; c < 7; ++c)
                        stage(c, i) = weight * initial(c, i)
                                      + (1 - weight) * (q(c, i) + dt * rate(c, i));
                });
        Kokkos::deep_copy(state, stage);
    }
    double timestep_limit() const
    {
        double limit = m_configuration.coupling == Coupling::FMHD
                               ? 0.15 * m_grid.spacing
                                         * std::sqrt(
                                                 ElectromagneticReference::permittivity
                                                 * ElectromagneticReference::permeability)
                               : std::numeric_limits<double>::infinity();
        if (m_configuration.transport == Transport::Resistive) {
            if (m_configuration.coupling == Coupling::MHD)
                limit = std::
                        min(limit,
                            0.1 * m_grid.spacing * m_grid.spacing
                                    * ElectromagneticReference::permeability
                                    / ElectromagneticReference::magnetic_resistivity);
            else
                limit = std::
                        min(limit,
                            0.3 * ElectromagneticReference::electric_resistivity
                                    * ElectromagneticReference::permittivity);
        }
        return limit;
    }

    double field_energy_rate()
    {
        Field const rate = m_rate;
        if (m_configuration.coupling == Coupling::EHD) {
            Field const phi = m_work;
            Kokkos::deep_copy(phi, potential);
            m_grid.transpose_scalar_pairing(phi.data());
            double value;
            Kokkos::parallel_reduce(
                    "electrostatic_energy_rate",
                    m_grid.cells,
                    KOKKOS_LAMBDA(int i, double& sum) { sum += phi(0, i) * rate(0, i); },
                    value);
            return value / m_grid.total_volume;
        }
        Field const electric_rate = m_edges, magnetic_rate = m_curl;
        Kokkos::parallel_for(
                "unpack_field_energy_rates",
                m_grid.cells,
                KOKKOS_LAMBDA(int i) {
                    for (int a = 0; a < 3; ++a) {
                        electric_rate(a, i) = rate(a + 1, i);
                        magnetic_rate(a, i) = rate(a + 4, i);
                    }
                });
        m_dec.reconstruct_one_form(electric_rate, m_motional_edges, FormSampling::Mean);
        m_dec.reconstruct_two_form(magnetic_rate, m_current_edges, FormSampling::Mean);
        Field const d = m_displacement_edges, b = m_magnetic_faces, ddot = m_motional_edges,
                    bdot = m_current_edges;
        using FlatField = Kokkos::
                View<double*, Field::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        return (KokkosBlas::dot(FlatField(d.data(), d.size()), FlatField(ddot.data(), ddot.size()))
                        / ElectromagneticReference::permittivity
                + KokkosBlas::
                                  dot(FlatField(b.data(), b.size()),
                                      FlatField(bdot.data(), bdot.size()))
                          / ElectromagneticReference::permeability)
               / m_grid.total_volume;
    }

    // time, magnetic energy, electric energy, J.E, heat, divB, Gauss, charge, energy exchange residual.
    std::array<double, 9> monitor(double time)
    {
        m_dec.reconstruct_one_form(m_d, m_displacement_edges, FormSampling::WeightedMean);
        m_dec.reconstruct_two_form(m_b, m_magnetic_faces, FormSampling::WeightedMean);
        Field const d = m_displacement_edges, b = m_magnetic_faces, power = fluid_power,
                    heat = joule_heating, gauss = gauss_error, charge = charge_density;
        using FlatField = Kokkos::
                View<double*, Field::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        std::array<double, 9> values {time};
        m_dec.reconstruct_one_form(m_d, m_motional_edges, FormSampling::Mean);
        m_dec.reconstruct_two_form(m_b, m_current_edges, FormSampling::Mean);
        values[1] = KokkosBlas::
                            dot(FlatField(b.data(), b.size()),
                                FlatField(m_current_edges.data(), b.size()))
                    / (2 * ElectromagneticReference::permeability * m_grid.total_volume);
        values[2] = KokkosBlas::
                            dot(FlatField(d.data(), d.size()),
                                FlatField(m_motional_edges.data(), d.size()))
                    / (2 * ElectromagneticReference::permittivity * m_grid.total_volume);
        auto const weights = m_grid.volume;
        for (int diagnostic = 3; diagnostic < 8; ++diagnostic) {
            if (diagnostic == 5) {
                values[5] = m_dec.closure_rms(m_b);
                continue;
            }
            double sum;
            Kokkos::parallel_reduce(
                    "electromagnetic_monitors",
                    m_grid.cells,
                    KOKKOS_LAMBDA(int i, double& value) {
                        if (diagnostic == 3)
                            value += power(0, i);
                        else if (diagnostic == 4)
                            value += weights(i) * heat(0, i);
                        else if (diagnostic == 6)
                            value += weights(i) * gauss(0, i) * gauss(0, i);
                        else
                            value += weights(i) * charge(0, i);
                    },
                    sum);
            values[diagnostic] = diagnostic == 6 ? std::sqrt(sum / m_grid.total_volume)
                                                 : sum / m_grid.total_volume;
        }
        values[8] = field_energy_rate() + values[3];
        for (double value : values)
            if (!std::isfinite(value))
                throw std::runtime_error("Nonfinite electromagnetic monitor");
        return values;
    }
};
} // namespace taylor_green_vortex
