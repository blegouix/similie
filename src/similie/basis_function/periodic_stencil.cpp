// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <cmath>
#include <limits>
#include <stdexcept>

#include <KokkosBatched_Gesv.hpp>

#include "periodic_stencil.hpp"

namespace sil::basis_function::detail {

// All translates solve the same periodic system. Solve for one impulse
// response once, including wraparound, then reuse it on every mesh line.
PeriodicStencil::PeriodicStencil(
        int n,
        std::vector<double> const& numerator,
        std::vector<double> const& denominator,
        bool laplacian)
{
    if (n < 2 || numerator.empty() || denominator.empty())
        throw std::invalid_argument("Invalid periodic stencil");
    if (numerator == denominator && !laplacian)
        return;
    auto expand = [n](std::vector<double> const& row) {
        Kokkos::View<double*, Kokkos::HostSpace> values("periodic line", n);
        for (int j = 0; j < int(row.size()); ++j) {
            values(j % n) += .5 * row[j];
            values((n - j % n) % n) += .5 * row[j];
        }
        return values;
    };
    auto rhs = expand(numerator);
    if (denominator.size() > 1) {
        auto const row = expand(denominator);
        Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>
                matrix("periodic system", n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                matrix(i, j) = row((n + j - i) % n);
        Kokkos::View<double*, Kokkos::HostSpace> solution("periodic response", n);
        // Collocation and Gram matrices here are symmetric positive definite.
        if (KokkosBatched::SerialGesv<
                    KokkosBatched::Gesv::NoPivoting>::invoke(matrix, solution, rhs, {})
            != 0)
            throw std::runtime_error("Periodic line solve failed");
        rhs = solution;
    } else {
        for (int i = 0; i < n; ++i)
            rhs(i) /= denominator[0];
    }
    std::vector<double> paired(n / 2);
    for (int j = 1; j <= n / 2; ++j) {
        auto value = [&](int i) {
            return laplacian ? 2. * rhs(i) - rhs((i + 1) % n) - rhs(i - 1) : rhs(i);
        };
        paired[j - 1] = .5 * (value(j) + value(n - j));
        if (2 * j == n)
            paired[j - 1] *= .5;
    }
    // Inverse rows can span the whole period. Drop only roundoff tails.
    while (!paired.empty() && std::abs(paired.back()) < std::numeric_limits<double>::epsilon())
        paired.pop_back();
    weights = Kokkos::View<double*>("periodic stencil", paired.size());
    auto host = Kokkos::create_mirror_view(weights);
    for (std::size_t j = 0; j < paired.size(); ++j)
        host(j) = paired[j];
    Kokkos::deep_copy(weights, host);
}

void PeriodicStencil::apply(double* data, double* buffer, int n, int axis, int stride) const
{
    if (!weights.extent(0))
        return;
    int const step = axis == 0 ? n * n : axis == 1 ? n : 1;
    PeriodicStencil const row = *this;
    // For long rows on the GPU keep complete periodic lines in shared
    // memory. Group adjacent columns for coalesced loads on strided axes.
    // Each team owns disjoint lines and can write back in place.
    if constexpr (!Kokkos::SpaceAccessibility<
                          Kokkos::DefaultHostExecutionSpace,
                          Kokkos::DefaultExecutionSpace::memory_space>::accessible) {
        if (n >= 32 && n <= 128 && n % 32 == 0 && weights.extent(0) >= 8) {
            using Policy = Kokkos::TeamPolicy<>;
            using Scratch = Kokkos::View<
                    double*,
                    Policy::member_type::scratch_memory_space,
                    Kokkos::MemoryUnmanaged>;
            int const columns = step == 1 ? 1 : 8;
            int const lines = step == 1 ? 4 : columns;
            int const count = lines * n;
            Policy policy(n * n / lines, 128);
            policy.set_scratch_size(0, Kokkos::PerTeam(Scratch::shmem_size(count)));
            Kokkos::parallel_for(
                    "periodic line stencil (shared)",
                    policy,
                    KOKKOS_LAMBDA(Policy::member_type const& team) {
                        Scratch const tile(team.team_scratch(0), count);
                        int const first = team.league_rank() * lines;
                        int const base = first / step * step * n + first % step;
                        for (int j = team.team_rank(); j < count; j += team.team_size()) {
                            int const i = base + j / columns * step + j % columns;
                            tile(j) = data[i * stride];
                        }
                        team.team_barrier();
                        for (int j = team.team_rank(); j < count; j += team.team_size()) {
                            int const i = base + j / columns * step + j % columns;
                            data[i * stride]
                                    = tile(j) + row.difference(tile.data(), j, n, columns, 1);
                        }
                    });
            return;
        }
    }
    Kokkos::parallel_for(
            "periodic line stencil",
            n * n * n,
            KOKKOS_LAMBDA(int i) {
                buffer[i] = data[i * stride] + row.difference(data, i, n, step, stride);
            });
    Kokkos::parallel_for(
            "store periodic line",
            n * n * n,
            KOKKOS_LAMBDA(int i) { data[i * stride] = buffer[i]; });
}
} // namespace sil::basis_function::detail
