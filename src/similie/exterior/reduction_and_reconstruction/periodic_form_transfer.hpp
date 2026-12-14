// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <memory>

#include <similie/basis_function/patch.hpp>

namespace sil::exterior {

// The geometric DEC maps already include the measure of the oriented cell.
// These factors convert point samples to means along each integrated axis.
struct PeriodicFormSymbol
{
    double mean;
    double vertex_projection;
    double vertex_observation;
    static PeriodicFormSymbol evaluate(basis_function::Reconstruction basis, double angle);
};

class PeriodicFormTransfer
{
    struct Workspace;
    std::shared_ptr<Workspace> m_workspace;

public:
    PeriodicFormTransfer(int n, basis_function::Reconstruction basis);

    // NVCC requires public access to the enclosing function of device lambdas.
    void apply(
            double* data,
            std::size_t size,
            int components,
            int component,
            std::array<bool, 3> const& axes,
            bool reduce,
            bool vertices) const;

    // One or more contiguous batches of interleaved tensor components.
    template <class Index, class Tensor>
    void transfer(Tensor const& output, bool reduce, bool vertices = false) const
    {
        if (!m_workspace)
            return;
        auto const view = output.allocation_kokkos_view();
        for (std::size_t c = 0; c < Index::mem_size(); ++c) {
            std::array<bool, 3> axes {};
            for (std::size_t axis : Index::mem_id_to_canonical_natural_ids(c))
                axes[axis] = true;
            apply(view.data(), view.size(), Index::mem_size(), c, axes, reduce, vertices);
        }
    }
};
} // namespace sil::exterior
