# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED

add_library(feec INTERFACE)
target_link_libraries(feec INTERFACE sil::exterior)
add_library(sil::feec ALIAS feec)
