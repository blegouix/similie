// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/fourier.hpp>

namespace sil::feec {

// Exact L2 Gram symbol of one real cochain component on the flat torus.
// A Nyquist sine or cosine has half the mean square of a complex mode.
template <class... Grid>
KOKKOS_FUNCTION double fourier_mass(
        basis_function::FourierBasis<Grid...> const& basis,
        typename basis_function::FourierBasis<Grid...>::Mode const& k)
{
    double scale = Kokkos::norm(basis.correction(k));
    for (int d = 0; d < basis.dimension; ++d)
        scale *= basis.spacing[d] * (basis.nyquist(k, d) ? .5 : 1.);
    return scale;
}
} // namespace sil::feec
