// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

#include <Kokkos_Core.hpp>

namespace sil::exterior {

/** Trilinear periodic mesh given by the displacement at each logical vertex.
 * Take differences of displacement, so cells crossing a seam retain the
 * period vector. Jacobians are relative to the logical spacing. In three
 * dimensions the normalized stars on degrees 0 to 3 are det J,
 * det J (J^T J)^-1, (J^T J)/det J in axial coordinates and 1/det J.
 * \important This operator and documentation is fully AI-generated.
 */
struct PeriodicMapping
{
    using Point = std::array<double, 3>;
    using Vertices = Kokkos::View<double* [3], Kokkos::LayoutRight>;
    Vertices displacement;
    int n;
    double h;

    struct Jacobian
    {
        double j[3][3] {}, inverse[3][3] {}, volume;

        KOKKOS_FUNCTION void factor()
        {
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    inverse[a][b] = j[(b + 1) % 3][(a + 1) % 3] * j[(b + 2) % 3][(a + 2) % 3]
                                    - j[(b + 1) % 3][(a + 2) % 3] * j[(b + 2) % 3][(a + 1) % 3];
            volume = 0.;
            for (int a = 0; a < 3; ++a)
                volume += j[0][a] * inverse[a][0];
            if (volume > 0.)
                for (auto& row : inverse)
                    for (double& value : row)
                        value /= volume;
        }

        template <int K>
        KOKKOS_FUNCTION void star(double* field, bool invert = false) const
        {
            if constexpr (K == 0 || K == 3) {
                *field *= (K == 0) != invert ? volume : 1. / volume;
            } else {
                // Stored two-form components are xy, xz, yz.
                Point const x = K == 1 ? Point {field[0], field[1], field[2]}
                                       : Point {field[2], -field[1], field[0]};
                Point y {};
                bool const dual = (K == 1) != invert;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        for (int c = 0; c < 3; ++c)
                            y[a] += x[b]
                                    * (dual ? volume * inverse[a][c] * inverse[b][c]
                                            : j[c][a] * j[c][b] / volume);
                field[0] = K == 1 ? y[0] : y[2];
                field[1] = K == 1 ? y[1] : -y[1];
                field[2] = K == 1 ? y[2] : y[0];
            }
        }
    };

    KOKKOS_FUNCTION Point position(int i) const
    {
        Point x {};
        for (int a = 0, step = n * n; a < 3; ++a, step /= n)
            x[a] = (i / step % n - .5 * n) * h + (displacement.data() ? displacement(i, a) : 0.);
        return x;
    }

    KOKKOS_FUNCTION Jacobian jacobian(int cell, Point const& point) const
    {
        Jacobian result {};
        for (int a = 0; a < 3; ++a)
            result.j[a][a] = 1.;
        for (int corner = 0; corner < 8; ++corner) {
            int node = cell;
            Point weight {};
            for (int a = 0, step = n * n; a < 3; ++a, step /= n) {
                bool const upper = corner & (1 << a);
                if (upper)
                    node += cell / step % n == n - 1 ? (1 - n) * step : step;
                weight[a] = upper ? point[a] : 1. - point[a];
            }
            for (int a = 0; a < 3; ++a) {
                double const factor = (corner & (1 << a) ? 1. : -1.) * weight[(a + 1) % 3]
                                      * weight[(a + 2) % 3] / h;
                for (int b = 0; b < 3; ++b)
                    result.j[b][a] += factor * displacement(node, b);
            }
        }
        result.factor();
        return result;
    }

    // With cell-local reconstruction the physical components are
    // determined by the oriented edges at the base vertex.
    template <class Index>
    void apply_local_star(double* data) const
    {
        PeriodicMapping const map = *this;
        Kokkos::parallel_for(
                "local metric pairing",
                n * n * n,
                KOKKOS_LAMBDA(int i) {
                    map.jacobian(i, {0., 0., 0.}).star<Index::rank()>(data + Index::mem_size() * i);
                });
    }

    // A constant physical one-form integrates to its pairing with
    // the oriented edge vector, including edges through a periodic seam.
    KOKKOS_FUNCTION void add_constant_one_form(int cell, Point const& form, double* edges) const
    {
        if (!displacement.data()) {
            for (int a = 0; a < 3; ++a)
                edges[a] += h * form[a];
            return;
        }
        Jacobian const local = jacobian(cell, {0., 0., 0.});
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                edges[a] += h * local.j[b][a] * form[b];
    }

    // Check corner Jacobians and bound logical speeds in the one-norm.
    double spacing() const
    {
        if (!displacement.data())
            return h;
        PeriodicMapping const map = *this;
        double scale;
        Kokkos::parallel_reduce(
                "mapped cell spacing",
                n * n * n,
                KOKKOS_LAMBDA(int i, double& value) {
                    for (int corner = 0; corner < 8; ++corner) {
                        Jacobian const jac = map.jacobian(
                                i,
                                {double(corner & 1),
                                 double((corner >> 1) & 1),
                                 double(corner >> 2)});
                        if (!(jac.volume > 0.) || !Kokkos::isfinite(jac.volume))
                            value = HUGE_VAL;
                        for (int a = 0; a < 3; ++a) {
                            double norm = 0.;
                            for (int b = 0; b < 3; ++b)
                                norm += Kokkos::abs(jac.inverse[b][a]);
                            value = Kokkos::max(value, norm);
                        }
                    }
                },
                Kokkos::Max<double>(scale));
        if (!std::isfinite(scale) || !(scale > 0.))
            throw std::invalid_argument("Invalid or inverted periodic mesh");
        return h / scale;
    }
};
} // namespace sil::exterior
