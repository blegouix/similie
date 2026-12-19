// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>

#include <Kokkos_Core.hpp>

namespace sil::exterior {
enum class GridTopology3D { Open, Cylindrical };

// Edges use their direction as component. Faces use the cyclic normal
// convention (yz,zx,xy). A negative row denotes a collapsed or absent cell.
struct StructuredComplex3D
{
    int nx, ny, nz;
    GridTopology3D topology;
    std::array<bool, 3> periodic_axes {};

    KOKKOS_FUNCTION bool periodic(int axis) const
    {
        return periodic_axes[axis] || (axis == 2 && cylindrical());
    }

    KOKKOS_FUNCTION int size() const
    {
        return 3 * nx * ny * nz;
    }
    KOKKOS_FUNCTION bool cylindrical() const
    {
        return topology == GridTopology3D::Cylindrical;
    }

    template <int Degree>
    KOKKOS_FUNCTION int row(int axis, int i, int j, int k) const
    {
        static_assert(Degree == 1 || Degree == 2);
        if (periodic(0))
            i = (i + nx - 1) % (nx - 1);
        if (periodic(1))
            j = (j + ny - 1) % (ny - 1);
        if (periodic(2))
            k = (k + nz - 1) % (nz - 1);
        if (cylindrical()) {
            if (i == 0) {
                if constexpr (Degree == 1) {
                    if (axis == 2)
                        return -1;
                    if (axis == 1)
                        k = 0;
                } else if (axis == 0)
                    return -1;
            }
        }
        int const node[] = {i, j, k}, extent[] = {nx, ny, nz};
        for (int d = 0; d < 3; ++d) {
            bool const spans = Degree == 1 ? axis == d : axis != d;
            if (node[d] + int(spans) >= extent[d])
                return -1;
        }
        return 3 * (i + nx * (j + ny * k)) + axis;
    }
    template <int Degree>
    KOKKOS_FUNCTION bool active(int index) const
    {
        int const n = index / 3;
        return row<Degree>(index % 3, n % nx, n / nx % ny, n / (nx * ny)) == index;
    }
};
} // namespace sil::exterior
