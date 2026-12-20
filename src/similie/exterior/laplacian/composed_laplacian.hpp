// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

namespace sil::exterior {

/** Form the lower-degree load D_{k-1}^T M_k u. The input is a
 * disposable work cochain. The forward pairing overwrites it before
 * the transpose writes the result in a distinct lower-degree block.
 * A weak equation can use this load directly, without a mass solve.
 * \important This operator and documentation is fully AI-generated.
 */
template <int K, class Complex, class Block>
void codifferential_load(Complex& complex, Block const& work, Block const& load)
{
    static_assert(K > 0);
    complex.template mass<K>(work);
    complex.template transpose<K - 1>(work, load);
}

/** Apply M_{k-1}^{-1} D_{k-1}^T M_k to a work cochain. The complex
 * supplies both pairings and the lower-degree inverse. In strong DEC
 * the oriented dual incidence and metric factors may be staged together.
 * \important This operator and documentation is fully AI-generated.
 */
template <int K, class Complex, class Block>
void composed_codifferential(Complex& complex, Block const& work, Block const& output)
{
    codifferential_load<K>(complex, work, output);
    complex.template inverse_mass<K - 1>(output);
}

/** Apply the positive Hodge Laplacian d delta + delta d without commuting
 * any geometry factors through incidence. The complex supplies d and delta
 * on consecutive degrees. Lower and upper are scratch cochains of degree
 * k-1 and k+1. The input may be reused after both fluxes have been formed.
 * \important This operator and documentation is fully AI-generated.
 */
template <int K, int Dimension, class Complex, class Block, class Add>
void composed_laplacian(
        Complex& complex,
        Block const& input,
        Block const& output,
        Block const& lower,
        Block const& upper,
        Add const& add)
{
    static_assert(K >= 0 && K <= Dimension && Dimension > 0);
    if constexpr (K < Dimension)
        complex.template derivative<K>(input, upper);
    if constexpr (K > 0) {
        complex.template codifferential<K>(input, lower);
        complex.template derivative<K - 1>(lower, output);
    }
    if constexpr (K < Dimension) {
        complex.template codifferential<K + 1>(upper, K == 0 ? output : input);
        if constexpr (K > 0)
            add(output, input);
    }
}
} // namespace sil::exterior
