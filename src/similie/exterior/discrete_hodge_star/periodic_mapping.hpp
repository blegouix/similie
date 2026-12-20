// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

#include <similie/exterior/reduction_and_reconstruction/mapped_cell.hpp>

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

    using Jacobian = MapSample3D;

    KOKKOS_FUNCTION Point position(int i) const
    {
        Point x {};
        for (int a = 0, step = n * n; a < 3; ++a, step /= n)
            x[a] = (i / step % n - .5 * n) * h + (displacement.data() ? displacement(i, a) : 0.);
        return x;
    }

    KOKKOS_FUNCTION Jacobian operator()(std::array<int, 3> const& cell, Point const& point) const
    {
        Jacobian result {};
        for (int d = 0; d < 3; ++d) {
            result.tangent[d][d] = 1.;
            result.position[d] = (cell[d] + point[d] - .5 * n) * h;
        }
        if (displacement.data()) {
            for (int corner = 0; corner < 8; ++corner) {
                int node = 0;
                for (int d = 0; d < 3; ++d) {
                    int const i = cell[d] + ((corner >> d) & 1);
                    node = node * n + (i == n ? 0 : i);
                }
                result.add_corner(
                        corner,
                        point,
                        {h, h, h},
                        {displacement(node, 0), displacement(node, 1), displacement(node, 2)});
            }
        }
        result.finish();
        return result;
    }

    KOKKOS_FUNCTION Jacobian jacobian(int cell, Point const& point) const
    {
        return (*this)({cell / (n * n), cell / n % n, cell % n}, point);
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
                edges[a] += h * local.tangent[a][b] * form[b];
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
                        if (!(jac.determinant > 0.) || !Kokkos::isfinite(jac.determinant))
                            value = HUGE_VAL;
                        for (int a = 0; a < 3; ++a) {
                            double norm = 0.;
                            for (int b = 0; b < 3; ++b)
                                norm += Kokkos::abs(jac.inverse_jacobian(b, a));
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
