// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <cmath>
#include <stdexcept>

#include <similie/exterior/laplacian/composed_laplacian.hpp>

#include <Kokkos_Core.hpp>

namespace sil::feec {

/** Symmetric first-order system for a k-form u and its two fluxes.
 * In block order (u, sigma, tau), with sigma = delta u and tau = d u,
 * the rows are M_k d sigma + d^T M_{k+1} tau, d^T M_k u - M_{k-1} sigma
 * and M_{k+1}(d u - tau). At either end of the complex omit the absent flux.
 * The primal load is M_k f. The caller fixes the harmonic gauge.
 * The complex supplies incidence, its Euclidean transpose and Gram actions
 * in the same coefficient coordinates. No inverse mass or second derivative
 * is needed to apply the mixed operator.
 * \important This operator and documentation is fully AI-generated.
 */
template <int K, int Dimension, class Complex, class Space>
class MixedHodgeSystem
{
    static_assert(K >= 0 && K <= Dimension && Dimension > 0);
    using Block = Kokkos::View<double*, Space>;
    Complex& m_complex;
    Block m_u, m_sigma, m_tau, m_primal, m_lower, m_upper;

public:
    static constexpr int form_degree = K;
    static constexpr bool IS_LINEAR = true, IS_SYMMETRIC = true;

    explicit MixedHodgeSystem(Complex& complex)
        : MixedHodgeSystem(
                  complex,
                  complex.template block_size<K>(),
                  complex.template block_size<K - 1>(),
                  complex.template block_size<K + 1>())
    {
        static_assert(Complex::dimension == Dimension);
    }

    MixedHodgeSystem(Complex& complex, std::size_t primal, std::size_t lower, std::size_t upper)
        : m_complex(complex)
        , m_u("mixed potential", primal)
        , m_sigma("mixed lower flux", lower)
        , m_tau("mixed upper flux", upper)
        , m_primal("mixed balance", primal)
        , m_lower("mixed lower equation", lower)
        , m_upper("mixed upper equation", upper)
    {
        if (!primal || (K > 0) != (lower > 0) || (K < Dimension) != (upper > 0))
            throw std::invalid_argument("Invalid mixed cochain dimensions");
    }

    std::size_t size() const
    {
        return m_u.size() + m_sigma.size() + m_tau.size();
    }

    template <class Exec, class Input, class Output>
    void apply(Exec const& exec, Input const& source, Output const& target) const
    {
        Block const u = m_u, sigma = m_sigma, tau = m_tau;
        Block const balance = m_primal, lower = m_lower, upper = m_upper;
        int const n = u.extent_int(0), offset = n + sigma.extent_int(0);
        Kokkos::parallel_for(
                "mixed cochains",
                Kokkos::RangePolicy<>(exec, 0, size()),
                KOKKOS_LAMBDA(int i) {
                    if (i < n)
                        u(i) = source(i, 0);
                    else if (i < offset)
                        sigma(i - n) = source(i, 0);
                    else
                        tau(i - offset) = source(i, 0);
                });
        if constexpr (K < Dimension) {
            m_complex.template derivative<K>(u, upper);
            Kokkos::parallel_for(
                    "upper flux residual",
                    Kokkos::RangePolicy<>(exec, 0, tau.size()),
                    KOKKOS_LAMBDA(int i) { upper(i) -= tau(i); });
            m_complex.template mass<K + 1>(upper);
            exterior::codifferential_load<K + 1>(m_complex, tau, balance);
        }
        if constexpr (K > 0) {
            exterior::codifferential_load<K>(m_complex, u, lower);
            m_complex.template derivative<K - 1>(sigma, u);
            m_complex.template mass<K>(u);
            m_complex.template mass<K - 1>(sigma);
        }
        Kokkos::parallel_for(
                "mixed equations",
                Kokkos::RangePolicy<>(exec, 0, size()),
                KOKKOS_LAMBDA(int i) {
                    if (i < n)
                        target(i, 0) = (K > 0 ? u(i) : 0.) + (K < Dimension ? balance(i) : 0.);
                    else if (i < offset)
                        target(i, 0) = lower(i - n) - sigma(i - n);
                    else
                        target(i, 0) = upper(i - offset);
                });
    }

    /** Block Riesz map for the mixed system. The potential and lower flux
     * use (M_j + weight D_j^T M_{j+1} D_j)^-1, the upper flux M_{k+1}^-1.
     * Fixed Chebyshev steps from zero give a symmetric positive polynomial
     * in mass-scaled coordinates. The bound is an upper bound on the squared
     * derivative norm in these coordinates. Zero weight gives inverse mass.
     * Lumping assumes unit row sums in the supplied cochain coordinates.
     * The optional triangular variant uses the potential correction to
     * update both flux loads before solving with negative flux blocks.
     * This forward substitution is nonsymmetric and unsuitable for MINRES.
     * This shares scratch with the operator and is applied sequentially.
     * \important This operator and documentation is fully AI-generated.
     */
    class Preconditioner
    {
        MixedHodgeSystem const& m_system;
        int m_steps;
        double m_weight, m_radius;
        bool m_lumped, m_triangular;
        Block m_coupling;

    public:
        Preconditioner(
                MixedHodgeSystem const& system,
                int steps,
                double weight,
                double bound,
                bool lumped = false,
                bool triangular = false)
            : m_system(system)
            , m_steps(steps)
            , m_weight(weight)
            , m_radius(0.5 * weight * bound)
            , m_lumped(lumped)
            , m_triangular(triangular)
            , m_coupling("mixed lower coupling", triangular ? system.m_sigma.size() : 0)
        {
            if (steps < 1 || !(weight >= 0.) || !(bound >= 0.) || !std::isfinite(m_radius))
                throw std::invalid_argument("Invalid mixed graph preconditioner");
        }

        std::size_t size() const
        {
            return m_system.size();
        }

        template <int J, class Exec, class Input, class Output>
        void block(
                Exec const& exec,
                Input const& source,
                Output const& target,
                int offset,
                Block const& x,
                Block const& residual,
                Block const& derivative) const
        {
            auto const range = Kokkos::RangePolicy<>(exec, 0, x.size());
            Complex& complex = m_system.m_complex;
            bool const coupled = m_triangular && J < K;
            Block const coupling = m_coupling;
            Kokkos::parallel_for(
                    "mixed block source",
                    range,
                    KOKKOS_LAMBDA(int i) {
                        x(i) = coupled ? coupling(i) - source(offset + i, 0)
                                       : source(offset + i, 0);
                    });
            if (!m_lumped)
                complex.template inverse_mass<J>(x);
            if constexpr (J < Dimension && J <= K) {
                if (m_radius > 0.) {
                    double const center = 1. + m_radius;
                    double alpha = 1. / center;
                    double const weight = m_weight;
                    Kokkos::parallel_for(
                            "initialize graph inverse",
                            range,
                            KOKKOS_LAMBDA(int i) {
                                x(i) *= alpha;
                                target(offset + i, 0) = 0.;
                            });
                    for (int step = 1; step < m_steps; ++step) {
                        complex.template derivative<J>(x, derivative);
                        if (m_lumped)
                            complex.template transpose<J>(derivative, residual);
                        else
                            exterior::codifferential_load<J + 1>(complex, derivative, residual);
                        Kokkos::parallel_for(
                                "graph load",
                                range,
                                KOKKOS_LAMBDA(int i) {
                                    double const rhs = source(offset + i, 0);
                                    residual(i) = (coupled ? coupling(i) - rhs : rhs)
                                                  - weight * residual(i);
                                });
                        if (!m_lumped)
                            complex.template inverse_mass<J>(residual);
                        double const factor = (step == 1 ? .5 : .25) * m_radius * m_radius * alpha;
                        alpha = 1. / (center - factor);
                        double const beta = factor * alpha;
                        Kokkos::parallel_for(
                                "graph Chebyshev step",
                                range,
                                KOKKOS_LAMBDA(int i) {
                                    double const current = x(i);
                                    x(i) += alpha * (residual(i) - current)
                                            + beta * (current - target(offset + i, 0));
                                    target(offset + i, 0) = current;
                                });
                    }
                }
            }
            Kokkos::parallel_for(
                    "mixed block result",
                    range,
                    KOKKOS_LAMBDA(int i) { target(offset + i, 0) = x(i); });
        }

        template <class Exec, class Input, class Output>
        void apply(Exec const& exec, Input const& source, Output const& target) const
        {
            int const n = m_system.m_u.extent_int(0);
            block<K>(exec, source, target, 0, m_system.m_u, m_system.m_primal, m_system.m_upper);
            if constexpr (K < Dimension)
                block<K + 1>(
                        exec,
                        source,
                        target,
                        n + m_system.m_sigma.extent_int(0),
                        m_system.m_tau,
                        {},
                        {});
            // Forward substitution with negative flux diagonal blocks.
            // Finish the upper flux before reusing the potential workspace.
            if (m_triangular) {
                Complex& complex = m_system.m_complex;
                if constexpr (K < Dimension) {
                    Block const du = m_system.m_upper;
                    complex.template derivative<K>(m_system.m_u, du);
                    int const offset = n + m_system.m_sigma.extent_int(0);
                    Kokkos::parallel_for(
                            "triangular upper flux",
                            Kokkos::RangePolicy<>(exec, 0, du.size()),
                            KOKKOS_LAMBDA(int i) {
                                target(offset + i, 0) = du(i) - target(offset + i, 0);
                            });
                }
                if constexpr (K > 0) {
                    if (m_lumped)
                        complex.template transpose<K - 1>(m_system.m_u, m_coupling);
                    else
                        exterior::codifferential_load<K>(complex, m_system.m_u, m_coupling);
                }
            }
            if constexpr (K > 0)
                block<K - 1>(
                        exec,
                        source,
                        target,
                        n,
                        m_system.m_sigma,
                        m_system.m_lower,
                        m_system.m_u);
        }
    };
};
} // namespace sil::feec
