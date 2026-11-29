# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED

include(GoogleTest)
add_executable(unit_tests_domain_decomposition topology.cpp ../../main.cpp)
target_link_libraries(unit_tests_domain_decomposition PRIVATE GTest::gtest sil::domain_decomposition)
gtest_discover_tests(unit_tests_domain_decomposition DISCOVERY_MODE PRE_TEST)

add_executable(unit_tests_domain_decomposition_laplacian laplacian.cpp ../../main.cpp)
target_link_libraries(unit_tests_domain_decomposition_laplacian PRIVATE GTest::gtest sil::sil)
gtest_discover_tests(unit_tests_domain_decomposition_laplacian DISCOVERY_MODE PRE_TEST)
