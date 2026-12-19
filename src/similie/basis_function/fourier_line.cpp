// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include "form_basis.hpp"
#include "fourier.hpp"

namespace sil::basis_function {
namespace {
struct LogicalAxis
{
};
struct LogicalGrid : ddc::UniformPointSampling<LogicalAxis>
{
};
} // namespace

// Translation invariance gives all columns from one impulse per form
// degree. Store just one period per quadrature offset.
std::vector<FourierWeight> fourier_weights(int cells, double width, std::span<double const> offsets)
{
    using Exec = Kokkos::DefaultExecutionSpace;
    using Basis = FourierBasis<LogicalGrid>;
    using Node = ddc::DiscreteElement<LogicalGrid>;
    Basis::Mesh const mesh(Node(0), ddc::DiscreteVector<LogicalGrid>(cells));
    Exec const exec;
    std::vector<FourierWeight> result(cells * offsets.size());
    ddc::Chunk impulse(mesh, ddc::DeviceAllocator<double>()),
            samples(mesh, ddc::DeviceAllocator<double>());
    auto const input = impulse.span_view();
    ddc::parallel_for_each(
            exec,
            mesh,
            KOKKOS_LAMBDA(Node i) { input(i) = i.uid() == 0 ? 1. : 0.; });
    for (bool edge : {false, true}) {
        Basis const basis(mesh, {edge}, {0.}, {width});
        ddc::Chunk modes(basis.spectrum, ddc::DeviceAllocator<Basis::Complex>());
        FourierBuilder<Exec, LogicalGrid> const build(exec, basis);
        build(modes.span_view(), impulse.span_cview());
        for (bool dual : {false, true}) {
            if (dual) {
                // Project the pulled-back field onto resolved modes before
                // sampling dual vertices (half steps) or averaging over
                // centered dual edges. sinc removes the primal integral
                // correction or supplies the dual integral, respectively.
                // A real Nyquist sine/cosine has squared mean 1/2.
                auto host
                        = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), modes.span_view());
                ddc::host_for_each(basis.spectrum, [&](Basis::Mode k) {
                    double const x = .5 * basis.angle(k, 0);
                    double const sinc = x == 0. ? 1. : std::sin(x) / x;
                    host(k) *= sinc * (edge ? width : 1.) * (basis.nyquist(k, 0) ? 2. : 1.);
                });
                ddc::parallel_deepcopy(modes.span_view(), host);
            }
            for (std::size_t q = 0; q < offsets.size(); ++q) {
                FourierGridEvaluator<Exec, LogicalGrid> const evaluate(exec, basis, {offsets[q]});
                evaluate(samples.span_view(), modes.span_cview());
                auto const host = ddc::
                        create_mirror_view_and_copy(Kokkos::HostSpace(), samples.span_cview());
                for (int i = 0; i < cells; ++i) {
                    auto& w = result[q * cells + i];
                    if (dual)
                        (edge ? w.dual_node : w.dual_edge) = host(Node(i));
                    else
                        (edge ? w.edge : w.nodal) = host(Node(i));
                }
            }
        }
    }
    return result;
}
} // namespace sil::basis_function
