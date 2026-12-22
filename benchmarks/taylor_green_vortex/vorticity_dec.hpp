// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#pragma once

#include <cmath>
#include <tuple>

#include <similie/exterior/laplacian/composed_laplacian.hpp>
#include <similie/exterior/lie_derivative/lie_derivative.hpp>
#include <similie/exterior/operator_representation.hpp>
#include <similie/exterior/reduction_and_reconstruction/periodic_form_reconstruction.hpp>
#include <similie/exterior/reduction_and_reconstruction/quadrature_reduction.hpp>
#include <similie/exterior/reduction_and_reconstruction/vertex_form_transfer.hpp>
#include <similie/tensor/periodic_extrapolation_rule.hpp>

#include <KokkosBlas1_axpby.hpp>
#include <KokkosBlas1_scal.hpp>

#include "structured_grid.hpp"

namespace taylor_green_vortex {
using ThreeForm = sil::tensor::TensorAntisymmetricIndex<
        sil::tensor::Covariant<VolumeDirection>,
        sil::tensor::Covariant<CurlDirection>,
        Vector>;
using ThreeFormTensor = sil::tensor::Tensor<
        double,
        ddc::DiscreteDomain<GridX, GridY, GridZ, ThreeForm>,
        Kokkos::layout_right,
        Field::memory_space>;

/** Compatible vorticity complex. W=d U is a primal two-cochain.
 * B is the primal two-cochain representing the Hodge dual of vector potential
 * A: Delta_H B=W, d B=0 (Coulomb gauge), U=delta B. Thus delta U=0 and d U=W up
 * to the elliptic solve residual. Pointwise fields are reconstructed only for
 * nonlinear transport and output; they never replace these identities.
 * \important This operator and documentation is fully AI-generated.
 */
class VorticityDEC
{
    StructuredGrid& m_grid;
    template <int K>
    using FormIndex = std::tuple_element_t<K, std::tuple<Scalar, Vector, TwoForm, ThreeForm>>;
    template <int K>
    using Axis = std::tuple_element_t<
            K,
            std::tuple<
                    Vector,
                    sil::tensor::Covariant<CurlDirection>,
                    sil::tensor::Covariant<VolumeDirection>>>;
    template <int K, class Tensor>
    using Geometric = sil::exterior::Codifferential<
            MetricIndex,
            Axis<K - 1>,
            FormIndex<K>,
            sil::exterior::Cochain<Tensor>,
            MetricTensor,
            PositionTensor>;
    template <int K, class Tensor>
    using Staged = sil::exterior::StagedOperator<
            Geometric<K, Tensor>,
            typename Geometric<K, Tensor>::staged_storage_type::template rebind<
                    Kokkos::DefaultExecutionSpace>>;
    using TwoCodifferential = Staged<2, TwoFormTensor>;
    using ThreeCodifferential = Staged<3, ThreeFormTensor>;
    using InverseMetric = sil::tensor::relabelize_indices_of_t<
            MetricTensor,
            ddc::to_type_seq_t<typename MetricTensor::accessor_t::natural_domain_t>,
            sil::tensor::upper_t<
                    ddc::to_type_seq_t<typename MetricTensor::accessor_t::natural_domain_t>>>;
    using Product
            = sil::exterior::InteriorProduct<sil::tensor::Contravariant<CurlDirection>, TwoForm>;
    using VertexReconstruction = sil::exterior::StagedVertexTransfer<
            false,
            SpatialDomain,
            Field::memory_space,
            sil::tensor::PeriodicExtrapolationRule,
            Vector,
            TwoForm>;
    using VertexProjection = sil::exterior::StagedVertexTransfer<
            true,
            SpatialDomain,
            Field::memory_space,
            sil::tensor::PeriodicExtrapolationRule,
            Vector>;
    std::unique_ptr<VertexReconstruction> m_vertex_reconstruction;
    std::unique_ptr<VertexProjection> m_vertex_projection;
    std::unique_ptr<sil::exterior::PeriodicHodge> m_projection_mass;
    std::unique_ptr<sil::exterior::PeriodicFormReconstruction> m_reconstruction;
    using Reduction = sil::exterior::QuadratureReduction<sil::exterior::PeriodicFormProjection>;
    std::unique_ptr<Reduction> m_projection;

    InverseMetric inverse_metric() const
    {
        return sil::tensor::relabelize_indices_of<
                ddc::to_type_seq_t<typename MetricTensor::accessor_t::natural_domain_t>,
                sil::tensor::upper_t<
                        ddc::to_type_seq_t<typename MetricTensor::accessor_t::natural_domain_t>>>(
                m_grid.euclidean_metric());
    }

    Field m_one, m_two, m_two_output, m_physical_one, m_physical_two, m_three, m_axial;
    std::unique_ptr<LaplacianOperator<sil::exterior::Cochain<TwoFormTensor>>> m_laplacian;
    std::unique_ptr<TwoCodifferential> m_codifferential;
    std::unique_ptr<ThreeCodifferential> m_three_codifferential;

    template <class Index, class Storage>
    sil::tensor::Tensor<
            double,
            ddc::DiscreteDomain<GridX, GridY, GridZ, Index>,
            Kokkos::layout_right,
            Field::memory_space>
    tensor(Storage const& storage) const
    {
        [[maybe_unused]] sil::tensor::TensorAccessor<Index> accessor;
        ddc::DiscreteDomain<GridX, GridY, GridZ, Index> const
                domain(m_grid.domain(), accessor.domain());
        return sil::tensor::Tensor<
                double,
                ddc::DiscreteDomain<GridX, GridY, GridZ, Index>,
                Kokkos::layout_right,
                Field::memory_space>(ddc::ChunkSpan<
                                     double,
                                     ddc::DiscreteDomain<GridX, GridY, GridZ, Index>,
                                     Kokkos::layout_right,
                                     Field::memory_space>(storage.data(), domain));
    }

public:
    // NVCC requires methods enclosing extended device lambdas to be public.
    void pack(Field const& source, Field const& target)
    {
        Kokkos::parallel_for(
                "pack_cochain",
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {m_grid.cells, 3}),
                KOKKOS_LAMBDA(int i, int component) {
                    target(0, 3 * i + component) = source(component, i);
                });
    }
    void unpack(Field const& source, Field const& target)
    {
        Kokkos::parallel_for(
                "unpack_cochain",
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {m_grid.cells, 3}),
                KOKKOS_LAMBDA(int i, int component) {
                    target(component, i) = source(0, 3 * i + component);
                });
    }

public:
    explicit VorticityDEC(StructuredGrid& grid)
        : m_grid(grid)
        , m_one("compatible_one", 1, 3 * grid.cells)
        , m_two("compatible_two", 1, 3 * grid.cells)
        , m_two_output("compatible_two_output", 1, 3 * grid.cells)
        , m_physical_one("one_form_coefficients", 1, 3 * grid.cells)
        , m_physical_two("two_form_coefficients", 1, 3 * grid.cells)
        , m_three("closure", 1, grid.cells)
        , m_axial("physical_axial_components", 1, 3 * grid.cells)
    {
        m_codifferential = std::make_unique<TwoCodifferential>(
                Kokkos::DefaultExecutionSpace(),
                sil::exterior::Cochain(tensor<TwoForm>(m_two)),
                grid.euclidean_metric(),
                grid.codifferential_geometry(),
                sil::tensor::PeriodicExtrapolationRule {},
                grid.variation());
        if ((grid.configuration.feec || grid.mapped_hodge)
            && grid.configuration.fluid == Physics::Incompressible)
            m_three_codifferential = std::make_unique<ThreeCodifferential>(
                    Kokkos::DefaultExecutionSpace(),
                    sil::exterior::Cochain(tensor<ThreeForm>(m_three)),
                    grid.euclidean_metric(),
                    grid.codifferential_geometry(),
                    sil::tensor::PeriodicExtrapolationRule {},
                    grid.variation());
        auto const method = grid.basis_method(grid.configuration);
        // The product need not belong to the reconstruction space. Project
        // it there before taking its cochains. The Gram matrix belongs to
        // this projection, independently of the Hodge used by delta.
        if (method != sil::basis_function::Reconstruction::Constant) {
            if (grid.mapped_hodge)
                return;
            if (!grid.configuration.feec)
                m_projection_mass = std::make_unique<sil::exterior::PeriodicHodge>(
                        sil::feec::periodic_feec_hodge(grid.h, grid.n, method));
            sil::exterior::PeriodicHodge const& mass
                    = grid.configuration.feec ? grid.hodge : *m_projection_mass;
            m_reconstruction = std::make_unique<
                    sil::exterior::PeriodicFormReconstruction>(grid.n, grid.h, method);
            if (method == sil::basis_function::Reconstruction::Fourier)
                m_projection = std::make_unique<Reduction>(
                        sil::exterior::PeriodicFormProjection(*m_reconstruction, mass),
                        sil::exterior::PeriodicTrapezoidQuadrature<2, 3> {});
            else
                m_projection = std::make_unique<Reduction>(
                        sil::exterior::PeriodicFormProjection(*m_reconstruction, mass),
                        sil::exterior::GaussLegendreQuadrature<3, 2> {});
        } else {
            m_vertex_reconstruction = std::make_unique<VertexReconstruction>(
                    Kokkos::DefaultExecutionSpace(),
                    grid.geometry(),
                    sil::tensor::PeriodicExtrapolationRule {},
                    sil::exterior::Cochain(tensor<Vector>(m_one)),
                    sil::exterior::Cochain(tensor<TwoForm>(m_two)));
            m_vertex_projection = std::make_unique<VertexProjection>(
                    Kokkos::DefaultExecutionSpace(),
                    grid.geometry(),
                    sil::tensor::PeriodicExtrapolationRule {},
                    sil::exterior::Form(tensor<Vector>(m_axial)));
        }
        Kokkos::fence("vorticity_hodge_setup_complete");
    }
    void reduce_one_form(Field const& coefficients, Field const& cochain)
    {
        pack(coefficients, m_physical_one);
        sil::exterior::Form<VectorTensor> const physical(tensor<Vector>(m_physical_one));
        sil::exterior::Cochain<VectorTensor> const reduced(tensor<Vector>(m_one));
        m_grid.reduce(reduced, physical);
        unpack(m_one, cochain);
    }

    // Reduce a source supplied as vertex samples.
    // In FEEC the load is the transpose of observation followed by G1^-1.
    void project_one_form(Field const& values, Field const& cochain, bool load = true)
    {
        pack(values, m_physical_one);
        sil::exterior::Form<VectorTensor> const physical(tensor<Vector>(m_physical_one));
        sil::exterior::Cochain<VectorTensor> const reduced(tensor<Vector>(m_one));
        if (load && m_grid.mapped_hodge && m_grid.configuration.feec) {
            m_grid.vertex_load(reduced, physical);
            unpack(m_one, cochain);
            return;
        }
        sil::exterior::VertexFormProjectionField const
                project(m_grid.geometry(), sil::tensor::PeriodicExtrapolationRule {});
        project(Kokkos::DefaultExecutionSpace(), reduced, physical);
        project_vertex_load(m_one, load);
        unpack(m_one, cochain);
    }

    void project_vertex_load(Field const& field, bool load)
    {
        bool const weak = load && m_grid.configuration.feec;
        m_grid.transfer.transfer<Vector>(tensor<Vector>(field), !weak, true);
        if (weak)
            m_grid.mass<Vector>(field.data(), true);
    }

    void reduce_two_form(
            Field const& values,
            Field const& cochain,
            bool project_vertices = false,
            bool integrated = false)
    {
        pack(values, m_axial);
        sil::exterior::Form<TwoFormTensor> const physical(tensor<TwoForm>(m_physical_two));
        sil::exterior::Cochain<TwoFormTensor> const reduced(tensor<TwoForm>(m_two));
        sil::tensor::Tensor const axial = tensor<sil::tensor::Covariant<VolumeDirection>>(m_axial);
        MetricTensor const metric = m_grid.euclidean_metric();
        ddc::parallel_for_each(
                "axial_to_two_form",
                Kokkos::DefaultExecutionSpace(),
                m_grid.domain(),
                KOKKOS_LAMBDA(SpatialDomain::discrete_element_type element) {
                    sil::exterior::LeviCivitaContinuousHodgeStar<
                            ddc::TypeSeq<sil::tensor::Contravariant<VolumeDirection>>,
                            ddc::TypeSeq<sil::tensor::Covariant<CurlDirection>, Vector>,
                            MetricTensor,
                            SpatialDomain::discrete_element_type>::
                    operator()(
                            physical[element],
                            sil::exterior::Form(axial[element]),
                            metric,
                            element);
                });
        if (project_vertices) {
            PositionTensor const geometry = m_grid.geometry();
            ddc::parallel_for_each(
                    "project_two_form",
                    Kokkos::DefaultExecutionSpace(),
                    m_grid.domain(),
                    KOKKOS_LAMBDA(SpatialDomain::discrete_element_type element) {
                        sil::exterior::VertexFormProjection<
                                ddc::TypeSeq<sil::tensor::Covariant<CurlDirection>, Vector>>::
                        operator()(
                                reduced[element],
                                physical,
                                geometry,
                                element,
                                sil::tensor::PeriodicExtrapolationRule {});
                    });
            if (!integrated)
                m_grid.transfer.transfer<TwoForm>(reduced, true, true);
        } else
            m_grid.reduce(reduced, physical);
        unpack(m_two, cochain);
    }
    void add_harmonic(std::array<double, 3> harmonic)
    {
        if (harmonic != std::array<double, 3> {}) {
            Field const one = m_one;
            auto const map = m_grid.mapping;
            Kokkos::parallel_for(
                    "harmonic_velocity",
                    m_grid.cells,
                    KOKKOS_LAMBDA(int i) {
                        map.add_constant_one_form(i, harmonic, one.data() + 3 * i);
                    });
        }
    }
    void reconstruct_one_form(
            Field const& cochain,
            Field const& output,
            FormSampling sampling = FormSampling::Midpoint,
            std::array<double, 3> const& harmonic = {})
    {
        pack(cochain, m_one);
        add_harmonic(harmonic);
        if (sampling == FormSampling::WeightedMean)
            m_grid.dual_pairing<Vector>(m_one.data());
        sil::exterior::Cochain<VectorTensor> const reduced(tensor<Vector>(m_one));
        sil::exterior::Form<VectorTensor> const physical(tensor<Vector>(m_physical_one));
        if (sampling == FormSampling::Vertex) {
            if (m_grid.mapped_hodge)
                m_grid.transfer.transfer<Vector>(reduced, false, true);
            PositionTensor const geometry = m_grid.geometry();
            ddc::parallel_for_each(
                    "observe_one_form",
                    Kokkos::DefaultExecutionSpace(),
                    m_grid.domain(),
                    KOKKOS_LAMBDA(SpatialDomain::discrete_element_type element) {
                        sil::exterior::VertexFormReconstruction<ddc::TypeSeq<Vector>>::operator()(
                                physical[element],
                                reduced,
                                geometry,
                                element,
                                sil::tensor::PeriodicExtrapolationRule {});
                    });
            if (!m_grid.mapped_hodge)
                m_grid.transfer.transfer<Vector>(physical, false, true);
        } else
            m_grid.reconstruct(physical, reduced, sampling);
        unpack(m_physical_one, output);
    }
    void reconstruct_two_form(
            Field const& cochain,
            Field const& output,
            FormSampling sampling = FormSampling::Midpoint)
    {
        pack(cochain, m_two);
        if (sampling == FormSampling::WeightedMean)
            m_grid.dual_pairing<TwoForm>(m_two.data());
        sil::exterior::Cochain<TwoFormTensor> const reduced(tensor<TwoForm>(m_two));
        sil::exterior::Form<TwoFormTensor> const physical(tensor<TwoForm>(m_physical_two));
        if (sampling == FormSampling::Vertex) {
            if (m_grid.mapped_hodge)
                m_grid.transfer.transfer<TwoForm>(reduced, false, true);
            PositionTensor const geometry = m_grid.geometry();
            ddc::parallel_for_each(
                    "observe_two_form",
                    Kokkos::DefaultExecutionSpace(),
                    m_grid.domain(),
                    KOKKOS_LAMBDA(SpatialDomain::discrete_element_type element) {
                        sil::exterior::VertexFormReconstruction<
                                ddc::TypeSeq<sil::tensor::Covariant<CurlDirection>, Vector>>::
                        operator()(
                                physical[element],
                                reduced,
                                geometry,
                                element,
                                sil::tensor::PeriodicExtrapolationRule {});
                    });
            if (!m_grid.mapped_hodge)
                m_grid.transfer.transfer<TwoForm>(physical, false, true);
        } else
            m_grid.reconstruct(physical, reduced, sampling);
        sil::tensor::Tensor const axial = tensor<sil::tensor::Covariant<VolumeDirection>>(m_axial);
        MetricTensor const metric = m_grid.euclidean_metric();
        ddc::parallel_for_each(
                "two_form_to_axial",
                Kokkos::DefaultExecutionSpace(),
                m_grid.domain(),
                KOKKOS_LAMBDA(SpatialDomain::discrete_element_type element) {
                    sil::exterior::LeviCivitaContinuousHodgeStar<
                            ddc::TypeSeq<
                                    sil::tensor::Contravariant<CurlDirection>,
                                    sil::tensor::Contravariant<Direction>>,
                            ddc::TypeSeq<sil::tensor::Covariant<VolumeDirection>>,
                            MetricTensor,
                            SpatialDomain::discrete_element_type>::
                    operator()(
                            sil::exterior::Form(axial[element]),
                            physical[element],
                            metric,
                            element);
                });
        unpack(m_axial, output);
    }
    static constexpr int dimension = 3;
    template <int K>
    std::size_t block_size() const
    {
        if constexpr (K < 0 || K > dimension)
            return 0;
        else
            return m_grid.cells * FormIndex<K>::mem_size();
    }

    // In coordinates scaled by cell measure, incidence is D/h and its
    // Euclidean transpose is h times the reference codifferential.
    // In mapped strong form the staged operator includes physical geometry.
    template <int K, class Block>
    void derivative(Block const& input, Block const& output)
    {
        sil::exterior::deriv<Axis<K>, FormIndex<K>>(
                Kokkos::DefaultExecutionSpace(),
                sil::exterior::Cochain(tensor<FormIndex<K + 1>>(output)),
                sil::exterior::Cochain(tensor<FormIndex<K>>(input)),
                sil::tensor::PeriodicExtrapolationRule {});
        KokkosBlas::scal(output, 1. / m_grid.h, output);
    }

    template <int K, class Block>
    void transpose(Block const& input, Block const& output)
    {
        auto const source = sil::exterior::Cochain(tensor<FormIndex<K + 1>>(input));
        auto const target = sil::exterior::Cochain(tensor<FormIndex<K>>(output));
        if constexpr (K == 0)
            m_grid.one_form_codifferential()(target, source);
        else if constexpr (K == 1)
            (*m_codifferential)(target, source);
        else
            (*m_three_codifferential)(target, source);
        KokkosBlas::scal(output, m_grid.h, output);
    }

    template <int K, class Block>
    void mass(Block const& field) const
    {
        m_grid.mass<FormIndex<K>>(field.data());
    }

    template <int K, class Block>
    void inverse_mass(Block const& field) const
    {
        m_grid.mass<FormIndex<K>>(field.data(), true);
    }

    void pressure_load(Field const& force, Field const& output)
    {
        pack(force, m_one);
        m_grid.one_form_load(m_one, output, 0);
    }

    void derivative_scalar(Field const& input, Field const& edges)
    {
        sil::exterior::deriv<Vector, Scalar>(
                Kokkos::DefaultExecutionSpace(),
                sil::exterior::Cochain(tensor<Vector>(m_one)),
                sil::exterior::Cochain(m_grid.scalar(input)),
                sil::tensor::PeriodicExtrapolationRule {});
        unpack(m_one, edges);
    }

    void derivative_one_form(Field const& one_cochain, Field const& two_cochain)
    {
        pack(one_cochain, m_one);
        sil::exterior::deriv<sil::tensor::Covariant<CurlDirection>, Vector>(
                Kokkos::DefaultExecutionSpace(),
                sil::exterior::Cochain(tensor<TwoForm>(m_two)),
                sil::exterior::Cochain(tensor<Vector>(m_one)),
                sil::tensor::PeriodicExtrapolationRule {});
        unpack(m_two, two_cochain);
    }
    // Vorticity and magnetic induction are closed two-cochains. Keep
    // the one-cochain for the pressure equation or electric work.
    void lie_derivative_closed(
            Field const& velocity,
            Field const& input,
            Field const& output,
            Field const& contraction,
            std::array<double, 3> const& harmonic)
    {
        sil::exterior::LieDerivative const transport {
                [this](Field const& result, Field const& flux) {
                    derivative_one_form(flux, result);
                },
                [this, &harmonic](Field const& flux, Field const& u, Field const& form) {
                    interior_product(u, form, flux, harmonic);
                }};
        transport.closed(output, velocity, input, contraction);
    }
    void interior_product(
            Field const& velocity_cochain,
            Field const& two_cochain,
            Field const& output,
            std::array<double, 3> const& harmonic)
    {
        pack(velocity_cochain, m_one);
        pack(two_cochain, m_two);
        add_harmonic(harmonic);
        sil::exterior::Cochain const result(tensor<Vector>(m_two_output));
        sil::exterior::Cochain const u(tensor<Vector>(m_one));
        sil::exterior::Cochain const form(tensor<TwoForm>(m_two));
        sil::exterior::OperatorActingOnCochainInPlaceOfForm<Product> const product;
        Kokkos::DefaultExecutionSpace const exec;
        std::tuple const inputs {u, form};
        std::tuple const physical {
                sil::exterior::Form(tensor<Vector>(m_physical_one)),
                sil::exterior::Form(tensor<TwoForm>(m_physical_two))};
        sil::exterior::Form const transformed(tensor<Vector>(m_axial));
        if (m_vertex_reconstruction)
            product(exec,
                    result,
                    inputs,
                    physical,
                    transformed,
                    *m_vertex_reconstruction,
                    *m_vertex_projection,
                    inverse_metric());
        else if (m_projection)
            product.integrate(
                    exec,
                    result,
                    inputs,
                    physical,
                    transformed,
                    *m_reconstruction,
                    *m_projection,
                    inverse_metric());
        else
            product.integrate(
                    exec,
                    result,
                    inputs,
                    physical,
                    transformed,
                    *m_grid.mapped_hodge,
                    *m_grid.mapped_hodge,
                    inverse_metric());
        unpack(m_two_output, output);
    }
    void codifferential(Field const& two_cochain, Field const& one_cochain)
    {
        pack(two_cochain, m_two);
        m_grid.mass<TwoForm>(m_two.data());
        (*m_codifferential)(
                sil::exterior::Cochain(tensor<Vector>(m_one)),
                sil::exterior::Cochain(tensor<TwoForm>(m_two)));
        m_grid.mass<Vector>(m_one.data(), true);
        unpack(m_one, one_cochain);
    }
    template <int K>
    void codifferential(Field const& input, Field const& output)
    {
        sil::exterior::composed_codifferential<K>(*this, input, output);
    }
    void positive_laplacian(Field const& input, Field const& output)
    {
        if (m_grid.mapped_hodge) {
            pack(input, m_two);
            sil::exterior::composed_laplacian<2, 3>(
                    *this,
                    m_two,
                    m_two_output,
                    m_one,
                    m_three,
                    [](Field const& a, Field const& b) { KokkosBlas::axpby(1., b, 1., a); });
            unpack(m_two_output, output);
            return;
        }
        if (m_grid.fused_laplacian()) {
            for (int c = 0; c < 3; ++c)
                m_grid.hodge.positive_laplacian(
                        input.data() + c * m_grid.cells,
                        output.data() + c * m_grid.cells);
            return;
        }
        // Electromagnetic helpers use the cochain maps without this Laplacian.
        // Avoid allocating a second full stencil cache for those helpers.
        if (!m_laplacian)
            m_laplacian = make_two_form_laplacian(
                    m_grid.configuration,
                    sil::exterior::Cochain(tensor<TwoForm>(m_two_output)),
                    sil::exterior::Cochain(tensor<TwoForm>(m_two)),
                    m_grid.euclidean_metric(),
                    m_grid.geometry());
        pack(input, m_two);
        m_laplacian
                ->apply(sil::exterior::Cochain(tensor<TwoForm>(m_two_output)),
                        sil::exterior::Cochain(tensor<TwoForm>(m_two)));
        for (int c = 0; c < 3; ++c)
            m_grid.hodge.correct_laplacian(m_two.data() + c, m_two_output.data() + c, 3);
        unpack(m_two_output, output);
    }
    void negative_codifferential_one_form(Field const& one_cochain, Field const& output)
    {
        pack(one_cochain, m_one);
        m_grid.negative_codifferential(m_one, output, 0);
    }

    double closure_rms(Field const& two_cochain)
    {
        pack(two_cochain, m_two);
        sil::exterior::deriv<sil::tensor::Covariant<VolumeDirection>, TwoForm>(
                Kokkos::DefaultExecutionSpace(),
                sil::exterior::Cochain(tensor<ThreeForm>(m_three)),
                sil::exterior::Cochain(tensor<TwoForm>(m_two)),
                sil::tensor::PeriodicExtrapolationRule {});
        Field const residual = m_three;
        double sum;
        Kokkos::parallel_reduce(
                "two_cochain_closure",
                m_grid.cells,
                KOKKOS_LAMBDA(int i, double& value) { value += residual(0, i) * residual(0, i); },
                sum);
        return std::sqrt(sum / m_grid.cells) / (m_grid.h * m_grid.h * m_grid.h);
    }
};
} // namespace taylor_green_vortex
