// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once
#include <similie/basis_function/fourier.hpp>

namespace sil::basis_function::detail {
// Reusable DDC transform buffers for circulant filters on cubic periodic meshes.
struct PeriodicFilter
{
    template <int D>
    struct Axis
    {
    };
    template <int D>
    struct Grid : ddc::UniformPointSampling<Axis<D>>
    {
    };
    using Mesh = ddc::DiscreteDomain<Grid<0>, Grid<1>, Grid<2>>;
    using Spectrum = ddc::DiscreteDomain<
            basis_function::FourierGrid<Grid<0>>,
            basis_function::FourierGrid<Grid<1>>,
            basis_function::FourierGrid<Grid<2>>>;
    using Complex = Kokkos::complex<double>;

    int n;
    Mesh mesh;
    Spectrum spectrum;
    ddc::Chunk<double, Mesh, ddc::DeviceAllocator<double>> samples;
    ddc::Chunk<Complex, Spectrum, ddc::DeviceAllocator<Complex>> modes;

    explicit PeriodicFilter(int size)
        : n(size)
        , mesh(Mesh::discrete_element_type(0, 0, 0), Mesh::discrete_vector_type(n, n, n))
        , spectrum(
                  ddc::fourier_mesh<
                          FourierGrid<Grid<0>>,
                          FourierGrid<Grid<1>>,
                          FourierGrid<Grid<2>>>(mesh, false))
        , samples(mesh, ddc::DeviceAllocator<double>())
        , modes(spectrum, ddc::DeviceAllocator<Complex>())
    {
    }

    template <class Symbol>
    void apply(double const* input, double* output, int stride, Symbol symbol)
    {
        Kokkos::DefaultExecutionSpace const exec;
        auto const values = samples.span_view();
        auto const coefficients = modes.span_view();
        double* const buffer = values.data_handle();
        Kokkos::parallel_for(
                "gather periodic component",
                mesh.size(),
                KOKKOS_LAMBDA(int i) { buffer[i] = input[stride * i]; });
        ddc::fft(exec, coefficients, values, {ddc::FFT_Normalization::FORWARD});
        ddc::parallel_for_each(
                "periodic multiplier",
                exec,
                spectrum,
                KOKKOS_LAMBDA(Spectrum::discrete_element_type k) {
                    auto const ids = ddc::detail::array(k);
                    coefficients(k)
                            *= symbol(std::array<int, 3> {int(ids[0]), int(ids[1]), int(ids[2])});
                });
        ddc::ifft(exec, values, coefficients, {ddc::FFT_Normalization::OFF});
        Kokkos::parallel_for(
                "scatter periodic component",
                mesh.size(),
                KOKKOS_LAMBDA(int i) { output[stride * i] = buffer[i]; });
    }
};
} // namespace sil::basis_function::detail
