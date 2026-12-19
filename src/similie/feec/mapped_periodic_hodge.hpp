// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <similie/exterior/discrete_hodge_star/periodic_mapping.hpp>
#include <similie/exterior/interior_product/interior_product.hpp>
#include <similie/exterior/reduction_and_reconstruction/periodic_form_reconstruction.hpp>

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
    struct Sample
    {
        Reconstruction::Point point;
        Map::Point offset;
        double weight;
    };
    Map m_map;
    PeriodicHodge const& m_reference;
    std::unique_ptr<Reconstruction> m_basis;
    std::vector<Sample> m_samples;
    Buffer m_trial, m_value, m_load, m_rhs, m_step, m_residual, m_velocity, m_form;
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
                        if (!(j.volume > 0.) || !Kokkos::isfinite(j.volume)) {
                            maximum = HUGE_VAL;
                            return;
                        }
                        maximum = Kokkos::max(maximum, Kokkos::max(j.volume, 1. / j.volume));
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
        m_velocity = Buffer("mapped velocity", size);
        m_form = Buffer("mapped form", size);
        if (method == Method::Fourier)
            tabulate(exterior::PeriodicTrapezoidQuadrature<2, 3>());
        else if (method == Method::Spline3)
            tabulate(exterior::GaussLegendreQuadrature<3, 4>());
        else if (method == Method::Lagrange2)
            tabulate(exterior::GaussLegendreQuadrature<3, 3>(), 8);
        else
            tabulate(exterior::GaussLegendreQuadrature<3, 2>());
    }

    template <class Index>
    void prepare(double const* data, Buffer const& controls) const
    {
        int const count = m_map.n * m_map.n * m_map.n * Index::mem_size();
        Kokkos::parallel_for(
                "mapped controls",
                count,
                KOKKOS_LAMBDA(int i) { controls(i) = data[i]; });
        // Periodic collocation is symmetric in cochain coordinates.
        m_basis->finish_adjoint<Index>(controls.data());
    }

    template <class Index>
    void accumulate(
            exterior::PeriodicFormReconstruction::Point const& basis_point,
            exterior::PeriodicMapping::Point const& point,
            double w,
            double* data) const
    {
        Map const map = m_map;
        int const cells = map.n * map.n * map.n;
        constexpr int count = Index::mem_size();
        double* const value = m_value.data();
        double* const load = m_load.data();
        Kokkos::parallel_for(
                "mapped Hodge star",
                cells,
                KOKKOS_LAMBDA(int i) {
                    map.jacobian(i, point).star<Index::rank()>(value + count * i);
                });
        m_basis->evaluate<Index>(value, load, basis_point, true);
        Kokkos::parallel_for(
                "mapped test functions",
                cells * count,
                KOKKOS_LAMBDA(int i) { data[i] += w * load[i]; });
    }

    template <class Index, class SampleField>
    void integrate(double* data, SampleField const& sample) const
    {
        int const size = m_map.n * m_map.n * m_map.n * Index::mem_size();
        Kokkos::deep_copy(
                Kokkos::View<double*, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(data, size),
                0.);
        for (Sample const& q : m_samples) {
            sample(q, m_value.data());
            accumulate<Index>(q.point, q.offset, q.weight, data);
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
            prepare<Index>(data, m_trial);
            integrate<Index>(data, [&](Sample const& q, double* value) {
                m_basis->evaluate<Index>(m_trial.data(), value, q.point, false);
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

    template <class One, class Two>
    void interior_product(double* output, double const* velocity, double const* form) const
    {
        prepare<One>(velocity, m_trial);
        prepare<Two>(form, m_form);
        Map const map = m_map;
        double* const u = m_velocity.data();
        integrate<One>(output, [&](Sample const& q, double* value) {
            m_basis->evaluate<One>(m_trial.data(), u, q.point, false);
            m_basis->evaluate<Two>(m_form.data(), value, q.point, false);
            Map::Point const point = q.offset;
            Kokkos::parallel_for(
                    "mapped contraction",
                    map.n * map.n * map.n,
                    KOKKOS_LAMBDA(int i) {
                        Map::Jacobian const j = map.jacobian(i, point);
                        double* const v = u + 3 * i;
                        double* const w = value + 3 * i;
                        j.star<1>(v);
                        // Raise the velocity index and restore cochain units.
                        double const scale = 1. / (j.volume * map.h * map.h);
                        auto const result = exterior::interior_product<2>(
                                Map::Point {scale * v[0], scale * v[1], scale * v[2]},
                                exterior::Form<Map::Point> {w[2], -w[1], w[0]});
                        for (int a = 0; a < 3; ++a)
                            w[a] = result[a];
                    });
        });
        mass<One>(output, true);
    }
};
} // namespace sil::feec
