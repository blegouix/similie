// SPDX-FileCopyrightText: 2024 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include <ddc/ddc.hpp>

namespace sil {

namespace misc {

KOKKOS_FUNCTION constexpr inline std::size_t binomial_coefficient(
        std::size_t n,
        std::size_t k) noexcept
{
    if (k > n)
        return 0;
    // Keep tensor indexing stack usage bounded inside CUDA kernels.
    k = Kokkos::min(k, n - k);
    std::size_t result = 1;
    for (std::size_t i = 1; i <= k; ++i)
        result = result * (n - k + i) / i;
    return result;
}

} // namespace misc

} // namespace sil
