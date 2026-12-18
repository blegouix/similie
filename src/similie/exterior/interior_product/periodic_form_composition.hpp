// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/basis_function/periodic_filter.hpp>
#include <similie/basis_function/periodic_form_basis.hpp>
#include <similie/basis_function/periodic_stencil.hpp>
#include <similie/exterior/discrete_hodge_star/periodic_hodge.hpp>
#include <similie/exterior/form.hpp>

namespace sil::exterior {

namespace detail {
struct PeriodicFormSample
{
    double offset, weight;
    // A node and its adjacent edge have support in offsets -1 through 2.
    std::array<std::array<double, 4>, 2> row {};
};
} // namespace detail

/** Integrate a pointwise bilinear map on compatible forms on a uniform periodic cube.
 * For a test cochain c the result y satisfies
 *   (c, y)_G = integral <R c, op(R a, R b)>.
 * The caller supplies the normalized discrete Hodge G, the pointwise map and
 * the integration rule. In particular, contraction with a metric dual uses
 * InteriorProduct unchanged. Using the same R for the test and velocity
 * makes the contraction of an alternating two-form do zero work.
 *
 * The three fields have interleaved components in canonical tensor order.
 * Evaluation uses unit-cell coordinates, so the powers of the mesh spacing
 * for reconstructing the inputs and reducing the output enter only once.
 * \important This operator and documentation is fully AI-generated.
 */
template <class Left, class Right, class Target>
class PeriodicFormComposition
{
    using Filter = basis_function::detail::PeriodicFilter;
    using Buffer = Kokkos::View<double*>;
    int m_n;
    double m_scale;
    std::vector<detail::PeriodicFormSample> m_samples;
    std::unique_ptr<Filter> m_fourier;
    basis_function::detail::PeriodicStencil m_controls;
    Buffer m_left, m_right, m_temp, m_work;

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
    template <QuadratureConcept Rule>
    PeriodicFormComposition(
            int n,
            double h,
            basis_function::Reconstruction method,
            Rule const& rule)
        : m_n(n)
        , m_scale(std::pow(h, int(Target::rank()) - int(Left::rank()) - int(Right::rank())))
    {
        static_assert(std::tuple_size_v<decltype(rule.point(0))> == 1);
        using Method = basis_function::Reconstruction;
        if (n < 2 || !(h > 0.) || method == Method::Constant)
            throw std::invalid_argument("Expected a periodic compatible form basis");
        if (method == Method::Fourier)
            m_fourier = std::make_unique<Filter>(n);
        if (method == Method::Spline3)
            m_controls = {n, {1.}, {2. / 3., 1. / 3.}};
        for (std::size_t q = 0; q < rule.size; ++q) {
            detail::PeriodicFormSample sample {rule.point(q)[0], rule.weight(q)};
            if (!m_fourier) {
                int patches = 0;
                basis_function::visit_periodic_polynomial_spans(
                        method,
                        [&](basis_function::Span const& span) {
                            ++patches;
                            basis_function::FormBasisLine const line = basis_function::
                                    FormBasisLine::evaluate(span, 0, 1., sample.offset);
                            for (int e = 0; e < 2; ++e)
                                for (int j = 0; j < line.count(e); ++j)
                                    sample.row[e][line.first + j + 1] += line.value(j, e);
                        });
                for (auto& row : sample.row)
                    for (double& x : row)
                        x /= patches;
            }
            m_samples.push_back(sample);
        }
        std::size_t const cells = std::size_t(n) * n * n;
        m_left = Buffer("left controls", cells * Left::mem_size());
        m_right = Buffer("right controls", cells * Right::mem_size());
        m_temp = Buffer(
                "form evaluation",
                cells * std::max({Left::mem_size(), Right::mem_size(), Target::mem_size()}));
        m_work = Buffer("form line", cells);
    }

    // Public for NVCC extended device lambdas.
    template <class Index>
    void evaluate(
            double const* input,
            double* output,
            std::array<detail::PeriodicFormSample, 3> const& point,
            bool transpose) const
    {
        int const n = m_n;
        int constexpr count = Index::mem_size();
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

    template <
            class Operation,
            class Output,
            class A,
            class B,
            class Metric,
            class X,
            class Y,
            class Z>
    void operator()(
            Operation op,
            Output const& output,
            A const& a,
            B const& b,
            Metric const& inverse_metric,
            PeriodicHodge const& hodge,
            Form<X> const& x,
            Form<Y> const& y,
            Form<Z> const& z) const
    {
        auto const domain = x.non_indices_domain();
        static_assert(X::non_indices_domain_t::rank() == 3);
        for (int d = 0; d < 3; ++d)
            if (ddc::detail::array(domain.extents())[d] != m_n)
                throw std::invalid_argument("Periodic form mesh must match the integration cube");
        if (domain != a.non_indices_domain() || domain != b.non_indices_domain()
            || domain != output.non_indices_domain() || domain != y.non_indices_domain()
            || domain != z.non_indices_domain())
            throw std::invalid_argument("Inconsistent periodic form domains");
        auto const left = m_left, right = m_right;
        double const* const u = a.coefficients().data_handle();
        double const* const v = b.coefficients().data_handle();
        double* const result = output.coefficients().data_handle();
        Kokkos::parallel_for(
                "prepare form controls",
                domain.size(),
                KOKKOS_LAMBDA(int i) {
                    for (int j = 0; j < int(Left::mem_size()); ++j)
                        left(i * Left::mem_size() + j) = u[i * Left::mem_size() + j];
                    for (int j = 0; j < int(Right::mem_size()); ++j)
                        right(i * Right::mem_size() + j) = v[i * Right::mem_size() + j];
                    for (int j = 0; j < int(Target::mem_size()); ++j)
                        result[i * Target::mem_size() + j] = 0.;
                });
        controls<Left>(left.data());
        controls<Right>(right.data());
        for (detail::PeriodicFormSample const& i : m_samples)
            for (detail::PeriodicFormSample const& j : m_samples)
                for (detail::PeriodicFormSample const& k : m_samples) {
                    std::array<detail::PeriodicFormSample, 3> const point {i, j, k};
                    evaluate<Left>(left.data(), x.data_handle(), point, false);
                    evaluate<Right>(right.data(), y.data_handle(), point, false);
                    ddc::parallel_for_each(
                            "periodic form composition",
                            Kokkos::DefaultExecutionSpace(),
                            domain,
                            KOKKOS_LAMBDA(
                                    typename X::non_indices_domain_t::discrete_element_type
                                            element) {
                                op(z[element], x[element], y[element], inverse_metric, element);
                            });
                    static_assert(Target::mem_size() <= Left::mem_size());
                    double* const load = x.data_handle();
                    evaluate<Target>(z.data_handle(), load, point, true);
                    double const weight = m_scale * i.weight * j.weight * k.weight;
                    Kokkos::parallel_for(
                            "integrate form load",
                            domain.size() * Target::mem_size(),
                            KOKKOS_LAMBDA(int p) { result[p] += weight * load[p]; });
                }
        controls<Target>(result);
        hodge.mass<Target>(result, true);
    }
};
} // namespace sil::exterior
