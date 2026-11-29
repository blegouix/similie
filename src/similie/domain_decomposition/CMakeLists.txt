# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED

add_library(domain_decomposition INTERFACE)
target_link_libraries(domain_decomposition INTERFACE sil::exterior)
add_library(sil::domain_decomposition ALIAS domain_decomposition)
