// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <similie/basis_function/form_basis.hpp>
#include <similie/basis_function/periodic_filter.hpp>
#include <similie/basis_function/periodic_stencil.hpp>
#include <similie/exterior/cochain.hpp>
#include <similie/exterior/discrete_hodge_star/periodic_hodge.hpp>
#include <similie/exterior/form.hpp>

namespace sil::exterior {

namespace detail {
struct PeriodicFormSample
{
    double offset;
    // A node and its adjacent edge have support in offsets -1 through 2.
    std::array<std::array<double, 4>, 2> row {};
};
} // namespace detail

/** Reconstruct periodic cochains on a uniform cube at reference-cell points.
 * Each operand has its own prepared controls. For splines, C^{-1} converts
 * cochains to controls once per field. Evaluation and its transpose use the
 * same basis weights. The geometric factors h^{-k} apply to each k-form,
 * independently of the pointwise operator.
 * \important This operator and documentation is fully AI-generated.
 */
class PeriodicFormReconstruction
{
    using Filter = basis_function::detail::PeriodicFilter;
    using Buffer = Kokkos::View<double*>;
    int m_n;
    double m_h;
    basis_function::Reconstruction m_method;
    std::unique_ptr<Filter> m_fourier;
    basis_function::detail::PeriodicStencil m_controls;
    std::vector<Buffer> m_inputs;
    Buffer m_temp, m_work;

    template <class Field>
    void check(Field const& field) const
    {
        static_assert(Field::non_indices_domain_t::rank() == 3);
        static_assert(std::is_same_v<typename Field::layout_type, Kokkos::layout_right>);
        for (int d = 0; d < 3; ++d)
            if (ddc::detail::array(field.non_indices_domain().extents())[d] != m_n)
                throw std::invalid_argument("Expected the configured periodic cube");
    }

    template <class Index>
    void controls(double* data) const
    {
        if (!m_controls.weights.size())
            return;
        for (int c = 0; c < int(Index::mem_size()); ++c)
            for (int d = 0; d < 3; ++d)
                m_controls.apply(data + c, m_work.data(), m_n, d, Index::mem_size());
    }

public:
    using Point = std::array<detail::PeriodicFormSample, 3>;

    PeriodicFormReconstruction(int n, double h, basis_function::Reconstruction method)
        : m_n(n)
        , m_h(h)
        , m_method(method)
    {
        using Method = basis_function::Reconstruction;
        if (n < 2 || !(h > 0.) || method == Method::Constant)
            throw std::invalid_argument("Expected a periodic compatible form basis");
        if (method == Method::Fourier)
            m_fourier = std::make_unique<Filter>(n);
        else
            m_controls = {n, {1.}, basis_function::periodic_collocation(method)};
        m_work = Buffer("periodic line", std::size_t(n) * n * n);
    }

    Point tabulate(std::array<double, 3> const& offset, int patch = -1) const
    {
        Point point {};
        for (int d = 0; d < 3; ++d) {
            detail::PeriodicFormSample& sample = point[d];
            sample.offset = offset[d];
            if (!m_fourier) {
                // Observation averages traces. Pairings select one origin
                // for both operands and average the products afterwards.
                int const origins = basis_function::periodic_origins(m_method);
                int const count = patch < 0 ? origins : 1;
                for (int p = 0; p < count; ++p) {
                    int const origin = patch < 0 ? p : patch % origins;
                    auto const line = basis_function::
                            periodic_polynomial_line(m_method, origin, sample.offset);
                    for (int e = 0; e < 2; ++e)
                        for (int j = 0; j < line.count(e); ++j)
                            sample.row[e][line.first + j + 1] += line.value(j, e) / count;
                }
                if (patch >= 0)
                    patch /= origins;
            }
        }
        return point;
    }

    template <CochainType Input>
    std::pair<std::remove_cvref_t<decltype(std::declval<Input const&>().domain())>, Buffer> prepare(
            Kokkos::DefaultExecutionSpace const& exec,
            std::size_t slot,
            Input const& input)
    {
        check(input);
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Input::indices_domain_t>>;
        if (m_inputs.size() <= slot)
            m_inputs.resize(slot + 1);
        Buffer& buffer = m_inputs[slot];
        std::size_t const size = input.domain().size();
        if (buffer.size() != size)
            buffer = Buffer("periodic form controls", size);
        double* const values = buffer.data();
        double const* const source = input.data_handle();
        double const scale = std::pow(m_h, -int(Index::rank()));
        Kokkos::parallel_for(
                "prepare periodic form",
                Kokkos::RangePolicy<>(exec, 0, size),
                KOKKOS_LAMBDA(int i) { values[i] = scale * source[i]; });
        controls<Index>(values);
        return std::pair {input.domain(), buffer};
    }

    template <TensorFormType Field, class Domain>
    void operator()(
            Kokkos::DefaultExecutionSpace const&,
            Field const& field,
            std::pair<Domain, Buffer> const& prepared,
            Point const& point)
    {
        check(field);
        static_assert(std::is_same_v<Domain, std::remove_cvref_t<decltype(field.domain())>>);
        if (field.domain() != prepared.first)
            throw std::invalid_argument("Incompatible periodic form buffer");
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Field::indices_domain_t>>;
        evaluate<Index>(prepared.second.data(), field.data_handle(), point, false);
    }

    // Public for NVCC extended device lambdas.
    template <class Index>
    void evaluate(double const* input, double* output, Point const& point, bool transpose)
    {
        int const n = m_n;
        int constexpr count = Index::mem_size();
        std::size_t const size = std::size_t(n) * n * n * count;
        if (!m_fourier && m_temp.size() < size)
            m_temp = Buffer("periodic form evaluation", size);
        for (int c = 0; c < count; ++c) {
            std::array<bool, 3> axes {};
            for (std::size_t axis : Index::mem_id_to_canonical_natural_ids(c))
                axes[axis] = true;
            if (m_fourier) {
                using Basis = basis_function::
                        FourierBasis<Filter::Grid<0>, Filter::Grid<1>, Filter::Grid<2>>;
                Basis const basis(m_fourier->mesh, axes, {}, {1., 1., 1.});
                Basis::Vector const offset {point[0].offset, point[1].offset, point[2].offset};
                m_fourier->apply(
                        input + c,
                        output + c,
                        count,
                        KOKKOS_LAMBDA(std::array<int, 3> const& ids) {
                            Basis::Mode const k(ids[0], ids[1], ids[2]);
                            Basis::Complex const factor
                                    = basis.phase(k, offset) * basis.correction(k);
                            return transpose ? Kokkos::conj(factor) : factor;
                        });
                continue;
            }
            for (int d = 0; d < 3; ++d) {
                int const step = d == 0 ? n * n : d == 1 ? n : 1;
                double const* const source = d == 0 ? input : d == 1 ? output : m_temp.data();
                double* const dest = d == 1 ? m_temp.data() : output;
                std::array<double, 4> const row = point[d].row[axes[d]];
                Kokkos::parallel_for(
                        "periodic form evaluation",
                        n * n * n,
                        KOKKOS_LAMBDA(int i) {
                            int const pos = i / step % n;
                            double sum = 0.;
                            for (int j = -1; j <= 2; ++j) {
                                int const neighbor = (pos + (transpose ? -j : j) + n) % n;
                                sum += row[j + 1]
                                       * source[count * (i + step * (neighbor - pos)) + c];
                            }
                            dest[count * i + c] = sum;
                        });
            }
        }
    }

    // Accumulate R(q)^T times a weighted sample. Convert controls back
    // to cochain coordinates only after the last sample.
    template <class Index>
    void accumulate(
            Kokkos::DefaultExecutionSpace const& exec,
            double* result,
            double const* value,
            double* load,
            Point const& point,
            double factor)
    {
        evaluate<Index>(value, load, point, true);
        std::size_t const size = std::size_t(m_n) * m_n * m_n * Index::mem_size();
        Kokkos::parallel_for(
                "integrate periodic form",
                Kokkos::RangePolicy<>(exec, 0, size),
                KOKKOS_LAMBDA(int i) { result[i] += factor * load[i]; });
    }

    template <class Index>
    void finish_adjoint(double* data) const
    {
        // The periodic collocation matrix is symmetric.
        controls<Index>(data);
    }

    template <CochainType Output>
    double measure(Output const& output) const
    {
        check(output);
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Output::indices_domain_t>>;
        return std::pow(m_h, int(Index::rank()));
    }
};

/** Project a sampled form onto periodic cochains via the adjoint of
 * reconstruction and the normalized Gram matrix. Each quadrature point
 * contributes R(q)^T W(q) f(q) before the single inverse mass application.
 * \important This operator and documentation is fully AI-generated.
 */
class PeriodicFormProjection
{
    PeriodicFormReconstruction& m_reconstruction;
    PeriodicHodge const& m_mass;
    mutable Kokkos::View<double*> m_load;

public:
    using Point = PeriodicFormReconstruction::Point;
    PeriodicFormProjection(PeriodicFormReconstruction& reconstruction, PeriodicHodge const& mass)
        : m_reconstruction(reconstruction)
        , m_mass(mass)
    {
    }

    Point tabulate(std::array<double, 3> const& offset) const
    {
        return m_reconstruction.tabulate(offset);
    }

    template <CochainType Output>
    void initialize(Kokkos::DefaultExecutionSpace const& exec, Output const& output) const
    {
        std::size_t const size = output.domain().size();
        if (m_load.size() != size)
            m_load = Kokkos::View<double*>("periodic form load", size);
        Kokkos::deep_copy(exec, output.allocation_kokkos_view(), 0.);
    }

    template <CochainType Output, TensorFormType Value>
    void accumulate(
            Kokkos::DefaultExecutionSpace const& exec,
            Output const& output,
            Value const& value,
            Point const& point,
            double weight) const
    {
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Output::indices_domain_t>>;
        static_assert(std::is_same_v<typename Value::layout_type, Kokkos::layout_right>);
        if (value.domain() != output.domain())
            throw std::invalid_argument("Incompatible projection domain");
        m_reconstruction.accumulate<Index>(
                exec,
                output.data_handle(),
                value.data_handle(),
                m_load.data(),
                point,
                m_reconstruction.measure(output) * weight);
    }

    template <CochainType Output>
    void finish(Kokkos::DefaultExecutionSpace const&, Output const& output) const
    {
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Output::indices_domain_t>>;
        m_reconstruction.finish_adjoint<Index>(output.data_handle());
        m_mass.mass<Index>(output.data_handle(), true);
    }
};
} // namespace sil::exterior
