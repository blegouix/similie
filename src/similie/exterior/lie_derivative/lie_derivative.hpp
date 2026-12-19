// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

namespace sil::exterior {

/** Cartan's identity L_u w = d(i_u w) + i_u(dw).
 * The derivative and insertion act on cochains and write their first
 * argument. Insertion owns the choice of reconstruction and reduction.
 * Supply distinct scratch cochains of degrees k-1, k+1 and k respectively.
 * The sum operation adds its second argument to the first in place.
 * For a closed form only the lower cochain is needed. It retains the
 * contraction, which can also serve as a flux in a conservation law.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Derivative, class Insertion>
struct LieDerivative
{
    Derivative derivative;
    Insertion insert;

    template <class Output, class Velocity, class Input, class Lower>
    void closed(Output& output, Velocity const& velocity, Input const& input, Lower& lower) const
    {
        insert(lower, velocity, input);
        derivative(output, lower);
    }

    template <class Output, class Velocity, class Input, class Upper>
    void scalar(Output& output, Velocity const& velocity, Input const& input, Upper& upper) const
    {
        derivative(upper, input);
        insert(output, velocity, upper);
    }

    template <
            class Output,
            class Velocity,
            class Input,
            class Lower,
            class Upper,
            class Term,
            class Add>
    void operator()(
            Output& output,
            Velocity const& velocity,
            Input const& input,
            Lower& lower,
            Upper& upper,
            Term& term,
            Add const& add) const
    {
        closed(output, velocity, input, lower);
        derivative(upper, input);
        insert(term, velocity, upper);
        add(output, term);
    }
};
} // namespace sil::exterior
