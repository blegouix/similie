# SPDX-FileCopyrightText: 2024 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later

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
