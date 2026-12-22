// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/discrete_hodge_star/periodic_mapping.hpp>
#include <similie/exterior/reduction_and_reconstruction/periodic_form_reconstruction.hpp>
#include <similie/misc/binomial_coefficient.hpp>

#include "periodic_hodge.hpp"

namespace sil::feec {

/** Geometry-weighted Gram operator on a periodic logical cube.
 * At each quadrature point reconstruct logical forms R, apply the
 * pullback metric G, and accumulate R^T G R. The separable reference
 * mass is used only as a preconditioner. The inverse uses a fixed
 * Chebyshev polynomial so the outer operator remains symmetric.
 * \important This operator and documentation is fully AI-generated.
 */
class MappedPeriodicHodge
{
    using Map = exterior::PeriodicMapping;
    using Reconstruction = exterior::PeriodicFormReconstruction;
    using Buffer = Kokkos::View<double*>;

public:
    struct Sample
    {
        Reconstruction::Point point;
        Map::Point offset;
        double weight;
    };

private:
    Map m_map;
    PeriodicHodge const& m_reference;
    std::unique_ptr<Reconstruction> m_basis;
    std::vector<Sample> m_samples;
    Buffer m_trial, m_value, m_load, m_rhs, m_step, m_residual;
    double m_bound = 1.;

public:
    template <exterior::QuadratureConcept Rule>
    void tabulate(Rule const& rule, int patches = 1)
    {
        Map const map = m_map;
        for (std::size_t q = 0; q < rule.size; ++q) {
            Map::Point const point = rule.point(q);
            for (int p = 0; p < patches; ++p)
                m_samples.push_back({m_basis->tabulate(point, p), point, rule.weight(q) / patches});
            // G_2 in axial coordinates is G_1^{-1}. Bound both by their
            // maximum absolute row sum, hence 1/b <= G <= b in all degrees.
            double bound;
            Kokkos::parallel_reduce(
                    "mapped metric bounds",
                    map.n * map.n * map.n,
                    KOKKOS_LAMBDA(int i, double& maximum) {
                        Map::Jacobian const j = map.jacobian(i, point);
                        if (!(j.determinant > 0.) || !Kokkos::isfinite(j.determinant)) {
                            maximum = HUGE_VAL;
                            return;
                        }
                        maximum = Kokkos::
                                max(maximum, Kokkos::max(j.determinant, 1. / j.determinant));
                        for (int a = 0; a < 3; ++a) {
                            double x[3] {}, y[3] {};
                            x[a] = y[a] = 1.;
                            j.star<1>(x);
                            j.star<2>(y);
                            double s = 0., t = 0.;
                            for (int b = 0; b < 3; ++b) {
                                s += Kokkos::abs(x[b]);
                                t += Kokkos::abs(y[b]);
                            }
                            maximum = Kokkos::max(maximum, Kokkos::max(s, t));
                        }
                    },
                    Kokkos::Max<double>(bound));
            if (!std::isfinite(bound))
                throw std::invalid_argument("Invalid mapped quadrature Jacobian");
            m_bound = std::max(m_bound, bound);
        }
    }

    MappedPeriodicHodge(
            Map map,
            PeriodicHodge const& reference,
            basis_function::Reconstruction method)
        : m_map(map)
        , m_reference(reference)
    {
        using Method = basis_function::Reconstruction;
        if (method == Method::Constant)
            return;
        int const size = 3 * map.n * map.n * map.n;
        m_basis = std::make_unique<Reconstruction>(map.n, map.h, method);
        m_trial = Buffer("mapped trial", size);
        m_value = Buffer("mapped values", size);
        m_load = Buffer("mapped load", size);
        m_rhs = Buffer("mapped rhs", size);
        m_step = Buffer("mapped step", size);
        m_residual = Buffer("mapped residual", size);
        int const origins = basis_function::periodic_origins(method);
        with_periodic_gram_rule<3>(method, [&](auto const& rule) {
            tabulate(rule, origins * origins * origins);
        });
    }

    template <class Index>
    void prepare_trial(double const* data) const
    {
        Buffer const controls = m_trial;
        int const count = m_map.n * m_map.n * m_map.n * Index::mem_size();
        Kokkos::parallel_for(
                "mapped controls",
                count,
                KOKKOS_LAMBDA(int i) { controls(i) = data[i]; });
        // Periodic collocation is symmetric in cochain coordinates.
        m_basis->finish_adjoint<Index>(controls.data());
    }

    // All sampled operators use the same test space as the Gram matrix.
    // Logical trial values need the full metric pairing. Physical results
    // only need the weighted transpose of the test form pushforward.
    template <class Index, bool Physical>
    void pair_sample(
            Kokkos::DefaultExecutionSpace const& exec,
            Map::Point const& point,
            double const* source) const
    {
        Map const map = m_map;
        int const cells = map.n * map.n * map.n;
        constexpr int count = Index::mem_size();
        static_assert(count == misc::binomial_coefficient(3, Index::rank()));
        double* const value = m_value.data();
        Kokkos::parallel_for(
                "mapped test pairing",
                Kokkos::RangePolicy<>(exec, 0, cells),
                KOKKOS_LAMBDA(int i) {
                    Map::Jacobian const j = map.jacobian(i, point);
                    if (Physical)
                        j.transform<Index::rank(), true>(source + count * i, value + count * i);
                    else
                        j.star<Index::rank()>(value + count * i);
                });
    }

    template <class Index, bool Physical, class SampleField>
    void integrate(
            Kokkos::DefaultExecutionSpace const& exec,
            double* data,
            double measure,
            SampleField const& sample) const
    {
        int const size = m_map.n * m_map.n * m_map.n * Index::mem_size();
        Kokkos::deep_copy(
                exec,
                Kokkos::View<double*, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(data, size),
                0.);
        double* const value = m_value.data();
        for (Sample const& q : m_samples) {
            pair_sample<Index, Physical>(exec, q.offset, sample(q));
            m_basis->accumulate<
                    Index>(exec, data, value, m_load.data(), q.point, measure * q.weight);
        }
        m_basis->finish_adjoint<Index>(data);
    }

    template <class Index>
    void mass(double* data, bool inverse = false) const
    {
        Map const map = m_map;
        int const cells = map.n * map.n * map.n;
        if (!m_basis) {
            Kokkos::parallel_for(
                    "cell-local mapped Hodge",
                    cells,
                    KOKKOS_LAMBDA(int i) {
                        map.jacobian(i, {.5, .5, .5})
                                .star<Index::rank()>(data + i * Index::mem_size(), inverse);
                    });
            return;
        }
        if (!inverse) {
            prepare_trial<Index>(data);
            integrate<
                    Index,
                    false>(Kokkos::DefaultExecutionSpace(), data, 1., [&](Sample const& q) {
                m_basis->evaluate<Index>(m_trial.data(), m_value.data(), q.point, false);
                return m_value.data();
            });
            return;
        }
        // Chebyshev semi-iteration with zero initial guess. Its residual
        // polynomial is bounded by 2*((b-1)/(b+1))^steps on [1/b,b].
        int const size = cells * Index::mem_size();
        Buffer const rhs = m_rhs, step = m_step, residual = m_residual;
        double const b = m_bound, center = .5 * (b + 1. / b), radius = .5 * (b - 1. / b);
        int const steps
                = b == 1. ? 1
                          : std::
                                    max(1,
                                        int(std::ceil(
                                                std::log(2.e14) / std::log((b + 1.) / (b - 1.)))));
        Kokkos::parallel_for(
                "mapped mass rhs",
                size,
                KOKKOS_LAMBDA(int i) {
                    rhs(i) = residual(i) = data[i];
                    data[i] = step(i) = 0.;
                });
        double alpha = 0.;
        for (int k = 0; k < steps; ++k) {
            if (k) {
                Kokkos::parallel_for(
                        "mapped mass iterate",
                        size,
                        KOKKOS_LAMBDA(int i) { residual(i) = data[i]; });
                mass<Index>(residual.data());
                Kokkos::parallel_for(
                        "mapped mass residual",
                        size,
                        KOKKOS_LAMBDA(int i) { residual(i) = rhs(i) - residual(i); });
            }
            m_reference.mass<Index>(residual.data(), true);
            double const beta = (k == 1 ? .5 : .25) * radius * radius * alpha;
            alpha = 1. / (center - beta);
            Kokkos::parallel_for(
                    "mapped inverse mass",
                    size,
                    KOKKOS_LAMBDA(int i) {
                        step(i) = alpha * (residual(i) + beta * step(i));
                        data[i] += step(i);
                    });
        }
    }

    // Reconstruction and reduction for OperatorActingOnCochainInPlaceOfForm.
    // The operator sees physical forms, independently of the logical basis.
    template <exterior::CochainType Input>
    auto prepare(Kokkos::DefaultExecutionSpace const& exec, std::size_t slot, Input const& input)
            const
    {
        if (!m_basis)
            throw std::invalid_argument("Cell-local forms use vertex reconstruction");
        return m_basis->prepare(exec, slot, input);
    }

    template <exterior::TensorFormType Field, class Prepared>
    void operator()(
            Kokkos::DefaultExecutionSpace const& exec,
            Field const& field,
            Prepared const& prepared,
            Sample const& q) const
    {
        (*m_basis)(exec, field, prepared, q.point);
        Map const map = m_map;
        Map::Point const point = q.offset;
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Field::indices_domain_t>>;
        constexpr int count = Index::mem_size();
        static_assert(count == misc::binomial_coefficient(3, Index::rank()));
        double* const data = field.data_handle();
        Kokkos::parallel_for(
                "physical form samples",
                Kokkos::RangePolicy<>(exec, 0, map.n * map.n * map.n),
                KOKKOS_LAMBDA(int i) {
                    map.jacobian(i, point)
                            .transform<Index::rank(), false>(data + i * count, data + i * count);
                });
    }

    template <exterior::CochainType Output, class Evaluate>
    void operator()(
            Kokkos::DefaultExecutionSpace const& exec,
            Output const& output,
            Evaluate const& evaluate) const
    {
        using Index
                = ddc::type_seq_element_t<0, ddc::to_type_seq_t<typename Output::indices_domain_t>>;
        if (!m_basis)
            throw std::invalid_argument("Cell-local forms use vertex reduction");
        integrate<
                Index,
                true>(exec, output.data_handle(), m_basis->measure(output), [&](Sample const& q) {
            auto const value = evaluate(q);
            if (value.domain() != output.domain())
                throw std::invalid_argument("Incompatible mapped projection domain");
            return value.data_handle();
        });
        mass<Index>(output.data_handle(), true);
    }
};
} // namespace sil::feec
