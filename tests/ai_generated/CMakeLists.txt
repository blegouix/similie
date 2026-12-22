# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED

configure_file(check_scalar_reconstruction.py check_scalar_reconstruction.py COPYONLY)

add_subdirectory(exterior)
add_subdirectory(domain_decomposition)
add_subdirectory(physics)
add_subdirectory(solvers)
add_subdirectory(tensor)

add_library(check_concepts OBJECT concepts.cpp)
target_link_libraries(check_concepts PRIVATE sil::sil)
add_dependencies(check_concepts similie_physics_generated)

include(GoogleTest)
add_executable(unit_tests_spline_adjoint spline_adjoint.cpp ../main.cpp)
target_link_libraries(unit_tests_spline_adjoint PRIVATE GTest::gtest sil::sil DDC::splines)
gtest_discover_tests(unit_tests_spline_adjoint DISCOVERY_MODE PRE_TEST)
if(Kokkos_ENABLE_CUDA)
    target_compile_definitions(unit_tests_spline_adjoint PRIVATE MDSPAN_USE_BRACKET_OPERATOR=0)
endif()

add_executable(unit_tests_fourier fourier.cpp form_space.cpp ../main.cpp)
target_link_libraries(unit_tests_fourier PRIVATE GTest::gtest sil::sil)
gtest_discover_tests(unit_tests_fourier DISCOVERY_MODE PRE_TEST)

add_executable(unit_tests_mixed_hodge mixed_hodge.cpp ../main.cpp)
target_link_libraries(unit_tests_mixed_hodge PRIVATE GTest::gtest sil::feec)
gtest_discover_tests(unit_tests_mixed_hodge DISCOVERY_MODE PRE_TEST)
