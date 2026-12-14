// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/fourier.hpp>

namespace sil::exterior {

// The complementary dual cell and primal cell have the same centre.
// Their phase factors cancel. Integrating a mode in a direction gives
// h sinc(theta/2), the reciprocal magnitude of the edge correction.
// The exterior-product orientation is supplied by the caller.
template <class... Grid>
KOKKOS_FUNCTION double fourier_hodge(
        basis_function::FourierBasis<Grid...> const& basis,
        typename basis_function::FourierBasis<Grid...>::Mode const& k)
{
    double scale = 1.;
    for (int d = 0; d < basis.dimension; ++d) {
        double const inverse_length = Kokkos::abs(basis.edge_factor(k, d));
        scale *= basis.integrated[d] ? inverse_length : 1. / inverse_length;
    }
    return scale;
}
} // namespace sil::exterior
