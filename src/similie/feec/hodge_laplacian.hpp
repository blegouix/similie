// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <stdexcept>

#include <similie/exterior/laplacian/composed_laplacian.hpp>

#include <Kokkos_Core.hpp>

namespace sil::feec {

/** Weak Hodge Laplacian on k-cochains, obtained by eliminating both fluxes
 * of MixedHodgeSystem. With D the incidence and M the Gram operator,
 * M_k (d delta + delta d) = M_k D_{k-1} M_{k-1}^{-1} D_{k-1}^T M_k
 * + D_k^T M_{k+1} D_k. Geometry enters through M alone. Supply a fixed
 * symmetric inverse mass, the load M_k f and a gauge for harmonic forms.
 * The scratch blocks are reused across sequential applications.
 * \important This operator and documentation is fully AI-generated.
 */
template <int K, int Dimension, class Complex, class Space>
class HodgeLaplacian
{
    static_assert(K >= 0 && K <= Dimension && Dimension > 0);
    using Block = Kokkos::View<double*, Space>;
    Complex& m_complex;
    Block m_u, m_lower, m_upper, m_balance;

public:
    static constexpr bool IS_LINEAR = true, IS_SYMMETRIC = true;
    explicit HodgeLaplacian(Complex& complex)
        : HodgeLaplacian(
                  complex,
                  complex.template block_size<K>(),
                  complex.template block_size<K - 1>(),
                  complex.template block_size<K + 1>())
    {
        static_assert(Complex::dimension == Dimension);
    }

    HodgeLaplacian(Complex& complex, std::size_t primal, std::size_t lower, std::size_t upper)
        : m_complex(complex)
        , m_u("potential", primal)
        , m_lower("lower flux", lower)
        , m_upper("upper flux", upper)
        , m_balance("upper balance", K < Dimension ? primal : 0)
    {
        if (!primal || (K > 0) != (lower > 0) || (K < Dimension) != (upper > 0))
            throw std::invalid_argument("Invalid Hodge Laplacian dimensions");
    }

    std::size_t size() const
    {
        return m_u.size();
    }

    template <class Exec, class Input, class Output>
    void apply(Exec const& exec, Input const& source, Output const& target) const
    {
        Block const u = m_u, balance = m_balance;
        Kokkos::parallel_for(
                "primal cochain",
                Kokkos::RangePolicy<>(exec, 0, size()),
                KOKKOS_LAMBDA(int i) { u(i) = source(i, 0); });
        if constexpr (K < Dimension) {
            m_complex.template derivative<K>(u, m_upper);
            exterior::codifferential_load<K + 1>(m_complex, m_upper, balance);
        }
        if constexpr (K > 0) {
            exterior::composed_codifferential<K>(m_complex, u, m_lower);
            m_complex.template derivative<K - 1>(m_lower, u);
            m_complex.template mass<K>(u);
        }
        Kokkos::parallel_for(
                "weak Hodge Laplacian",
                Kokkos::RangePolicy<>(exec, 0, size()),
                KOKKOS_LAMBDA(int i) {
                    target(i, 0) = (K > 0 ? u(i) : 0.) + (K < Dimension ? balance(i) : 0.);
                });
    }
};
} // namespace sil::feec
