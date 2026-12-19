// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <vector>

#include <Kokkos_Core.hpp>

namespace sil::basis_function::detail {

// A symmetric line row stores the diagonal followed by the sum of each
// pair of opposite entries. All transfer and Hodge rows preserve constants.
struct PeriodicStencil
{
    Kokkos::View<double*> weights;
    PeriodicStencil() = default;
    PeriodicStencil(
            int n,
            std::vector<double> const& numerator,
            std::vector<double> const& denominator,
            bool laplacian = false);

    KOKKOS_FUNCTION double difference(double const* data, int index, int n, int step, int stride)
            const
    {
        int const position = index / step % n;
        double const center = data[index * stride];
        double result = 0.;
        for (int j = 1; j <= int(weights.extent(0)); ++j) {
            int const left = index + (position < j ? n - j : -j) * step;
            int const right = index + (position + j >= n ? j - n : j) * step;
            result += weights(j - 1)
                      * ((data[left * stride] - center) + (data[right * stride] - center));
        }
        return result;
    }
    void apply(double* data, double* buffer, int n, int axis, int stride) const;
};
} // namespace sil::basis_function::detail
