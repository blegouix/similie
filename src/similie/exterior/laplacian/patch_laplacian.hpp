// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/reduction_and_reconstruction/patch_gradient.hpp>
#include <similie/solvers/stencil_assembly.hpp>

namespace sil::exterior {

// Galerkin Hodge on a mapped strip with identified ends. The jump lives on
// the last trace. Eliminate prescribed vertices in both right-hand sides.
template <class Position, class Index, class Dirichlet>
auto assemble_strip_laplacian(
        std::vector<basis_function::Span> const& spans,
        int ny,
        int order,
        double coefficient,
        Position const& position,
        Index const& index,
        Dirichlet const& prescribed)
{
    int const nx = spans.size();
    int const size = nx * ny;
    gko::matrix_data<double, gko::int32> matrix(gko::dim<2>(size, size));
    Kokkos::View<double**> base("base", size, 1), response("response", size, 1);
    auto b = Kokkos::create_mirror_view(base), r = Kokkos::create_mirror_view(response);
    for (int row = 0; row < size; ++row) {
        b(row, 0) = prescribed(row).value_or(0.);
        r(row, 0) = 0.;
        if (prescribed(row))
            matrix.nonzeros.emplace_back(row, row, 1.);
    }
    for (int i = 0; i < nx; ++i) {
        if (i && spans[i].first == spans[i - 1].first)
            continue;
        for (int j = 0; j < ny - 1; ++j) {
            if (j
                && basis_function::Span::support(j, ny - 1, order).first
                           == basis_function::Span::support(j - 1, ny - 1, order).first)
                continue;
            PatchGradient const patch {spans[i], basis_function::Span::support(j, ny - 1, order)};
            double stiffness[16][16] {};
            patch.integrate(position, [&](auto const& g, double w) {
                for (int a = 0; a < patch.count(); ++a)
                    for (int c = 0; c < patch.count(); ++c)
                        stiffness[a][c]
                                += coefficient * w * (g[a][0] * g[c][0] + g[a][1] * g[c][1]);
            });
            for (int a = 0; a < patch.count(); ++a) {
                int const row = index(patch.i(a), patch.j(a));
                if (prescribed(row))
                    continue;
                for (int c = 0; c < patch.count(); ++c) {
                    int const col = index(patch.i(c), patch.j(c));
                    double const k = stiffness[a][c];
                    if (patch.i(c) == nx)
                        r(row, 0) += k;
                    if (auto const value = prescribed(col))
                        b(row, 0) -= k * *value;
                    else
                        matrix.nonzeros.emplace_back(row, col, k);
                }
            }
        }
    }
    Kokkos::deep_copy(base, b);
    Kokkos::deep_copy(response, r);
    matrix.sum_duplicates();
    auto const executor = gko::ext::kokkos::create_executor(Kokkos::DefaultExecutionSpace());
    return std::
            pair {similie::solvers::AssembledLinearSystem {
                          similie::solvers::detail::csr_from_matrix_data(executor, matrix),
                          base,
                          {}},
                  response};
}
} // namespace sil::exterior
