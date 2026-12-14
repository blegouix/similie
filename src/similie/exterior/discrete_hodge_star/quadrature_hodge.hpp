// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <Kokkos_Core.hpp>

namespace sil::exterior {

// The dual pairing is evaluated in a physical frame. The evaluator's
// adjoint is unweighted, so the quadrature measure enters exactly once.
template <class Evaluator, class Output, class Point, class Field>
KOKKOS_FUNCTION void integrate_test_form(
        Evaluator const& evaluator,
        Output const& output,
        Point const& point,
        Field value)
{
    for (auto& coefficient : value)
        coefficient *= point.weight();
    evaluator.adjoint(output, point, value);
}

// Variational discrete Hodge. The pointwise law can be a continuous
// Hodge star, a nonlinear material response, or its linearization.
template <class Exec, class Quadrature, class Evaluator, class Input, class Law>
Kokkos::View<double**, typename Input::memory_space> quadrature_hodge(
        Exec const& exec,
        Quadrature const& quadrature,
        Evaluator const& evaluator,
        Input const& input,
        Law const& law)
{
    Kokkos::View<double**, typename Input::memory_space>
            dual(Kokkos::view_alloc(exec, "dual cochain"), input.extent(0), 1);
    Kokkos::parallel_for(
            "variational discrete Hodge",
            Kokkos::RangePolicy<Exec>(exec, 0, quadrature.size()),
            KOKKOS_LAMBDA(int q) {
                auto const point = quadrature.point(q);
                integrate_test_form(evaluator, dual, point, law(q, evaluator(point, input)));
            });
    return dual;
}
} // namespace sil::exterior
