// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

namespace sil::exterior {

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
