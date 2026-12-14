// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <functional>
#include <utility>

#include <similie/exterior/discrete_hodge_star/fourier_hodge.hpp>
#include <similie/exterior/formulation.hpp>
#include <similie/feec/fourier_mass.hpp>

namespace sil::exterior {

// Diagonalize d^T H_1 d with the periodic incidence symbol. The inverse
// scalar Hodge (or mass) returns the result to nodal values. Both
// formulations give |k|² on a uniform flat grid, including Nyquist.
template <class... Grid>
KOKKOS_FUNCTION double fourier_laplacian_symbol(
        basis_function::FourierBasis<Grid...> const& nodes,
        typename basis_function::FourierBasis<Grid...>::Mode const& k,
        Formulation formulation)
{
    double result = 0.;
    for (int d = 0; d < nodes.dimension; ++d) {
        auto edge = nodes;
        edge.integrated[d] = true;
        double const difference = 2. * Kokkos::sin(.5 * nodes.angle(k, d));
        double const hodge = formulation == Formulation::FEEC ? feec::fourier_mass(edge, k)
                                                              : fourier_hodge(edge, k);
        result += difference * difference * hodge;
    }
    return result
           / (formulation == Formulation::FEEC ? feec::fourier_mass(nodes, k)
                                               : fourier_hodge(nodes, k));
}

template <class Edge, class Exec, class Input, class Output, class Gradient, class... Grid>
std::move_only_function<void(bool)> make_fourier_scalar_laplacian(
        Exec const& exec,
        ddc::DiscreteDomain<Grid...> const& mesh,
        Input const& samples,
        Output const& result,
        Gradient const& gradient,
        Formulation formulation = Formulation::StrongFormulation)
{
    using Basis = basis_function::FourierBasis<Grid...>;
    using Mode = typename Basis::Mode;
    using Complex = typename Basis::Complex;
    using Space = typename Exec::memory_space;
    Basis const basis(mesh);
    ddc::Chunk values(basis.spectrum, ddc::KokkosAllocator<Complex, Space>());
    ddc::Chunk work(basis.spectrum, ddc::KokkosAllocator<Complex, Space>());
    ddc::Chunk symbol(basis.spectrum, ddc::KokkosAllocator<double, Space>());
    ddc::Chunk component(mesh, ddc::KokkosAllocator<double, Space>());
    auto const multiplier = symbol.span_view();
    ddc::parallel_for_each(
            exec,
            basis.spectrum,
            KOKKOS_LAMBDA(Mode k) {
                multiplier(k) = fourier_laplacian_symbol(basis, k, formulation);
            });
    return [=,
            builder = basis_function::FourierBuilderND<Exec, Grid...>(exec, basis),
            evaluate = basis_function::FourierGridEvaluator<Exec, Grid...>(exec, basis),
            values = std::move(values),
            work = std::move(work),
            symbol = std::move(symbol),
            component = std::move(component)](bool export_gradient) mutable {
        auto const spectrum = values.span_view();
        auto const transformed = work.span_view();
        auto const diagonal = symbol.span_cview();
        builder(spectrum, samples);
        ddc::parallel_for_each(
                exec,
                basis.spectrum,
                KOKKOS_LAMBDA(Mode k) { transformed(k) = diagonal(k) * spectrum(k); });
        evaluate(result, work.span_cview());
        if (!export_gradient)
            return;
        auto const buffer = component.span_view();
        for (int d = 0; d < basis.dimension; ++d) {
            // The Nyquist cosine differentiates to a sine vanishing at
            // vertices. Its second derivative above is still nonzero.
            ddc::parallel_for_each(
                    exec,
                    basis.spectrum,
                    KOKKOS_LAMBDA(Mode k) {
                        double const wave
                                = basis.nyquist(k, d) ? 0. : basis.angle(k, d) / basis.spacing[d];
                        transformed(k) = Complex(0., wave) * spectrum(k);
                    });
            evaluate(buffer, work.span_cview());
            ddc::parallel_for_each(
                    exec,
                    mesh,
                    KOKKOS_LAMBDA(ddc::DiscreteElement<Grid...> node) {
                        gradient.mem(node, ddc::DiscreteElement<Edge>(d)) = buffer(node);
                    });
        }
    };
}
} // namespace sil::exterior
