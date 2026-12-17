# SPDX-FileCopyrightText: 2024 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later

add_library(similie_basis_function STATIC
    basis_function/periodic_stencil.cpp
    basis_function/spline_line.cpp
    basis_function/fourier_line.cpp
    exterior/reduction_and_reconstruction/periodic_form_transfer.cpp
)
find_package(KokkosKernels 4.7...<6 REQUIRED)
target_link_libraries(similie_basis_function PRIVATE Kokkos::kokkoskernels)
target_link_libraries(similie_basis_function PUBLIC DDC::splines DDC::fft)
if(Kokkos_ENABLE_CUDA)
    target_compile_definitions(similie_basis_function PRIVATE MDSPAN_USE_BRACKET_OPERATOR=0)
endif()

target_compile_features(similie_basis_function PUBLIC cxx_std_23)
target_link_libraries(similie INTERFACE similie_basis_function)

add_subdirectory(csr)
add_subdirectory(exterior)
add_subdirectory(feec)
add_subdirectory(mesher)
add_subdirectory(misc)
add_subdirectory(domain_decomposition)
add_subdirectory(physics)
add_subdirectory(solvers)
add_subdirectory(tensor)
if("${SIMILIE_BUILD_YOUNG_TABLEAU}")
add_subdirectory(young_tableau)
endif()
