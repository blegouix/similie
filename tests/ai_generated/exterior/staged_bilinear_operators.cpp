// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <gtest/gtest.h>

#include "local_staging_fixture.hpp"

namespace {
using namespace local_staging_test;

template <std::size_t Radius>
struct Product
{
    using staged_storage_type = sil::exterior::BilinearSpatialOperatorStorage<
            Product,
            Direction,
            One,
            Scalar,
            One,
            Radius,
            Radius,
            Domain,
            Memory>;
    using Coefficients
            = sil::exterior::BilinearStencil<Direction, One, Scalar, One, Radius, Radius>;

    template <class A, class B>
    KOKKOS_FUNCTION static Coefficients value(
            double factor,
            A const&,
            B const&,
            Domain::discrete_element_type element,
            bool complete = true)
    {
        Coefficients result;
        result.complete = complete;
        for (std::size_t target = 0; target < 3; ++target) {
            // First: +x (point 2), second: -y (point 3); local: both center.
            std::size_t const a = (Radius == 0 ? 0 : 2) * 3 + (target + 1) % 3;
            std::size_t const b = Radius == 0 ? 0 : 3;
            result.weights[(target * Coefficients::first_size + a) * Coefficients::second_size + b]
                    = factor + element.template uid<GridZ>();
        }
        return result;
    }
};
using A = sil::exterior::Cochain<Field<One>>;
using B = sil::exterior::Cochain<Field<Scalar>>;
static_assert(
        sil::exterior::
                BilinearStagedOperatorConcept<sil::exterior::StagedOperator<Product<1>>, A, A, B>);
static_assert(
        !sil::exterior::LinearStagedOperatorConcept<sil::exterior::StagedOperator<Product<1>>, A>);
static_assert(!sil::exterior::BilinearStagedOperatorConcept<
              sil::exterior::StagedOperator<Product<1>>,
              A,
              A,
              int>);

template <std::size_t Radius>
void check_product()
{
    Allocation<One> aa = allocate<One>(domain()), oo = allocate<One>(domain());
    Allocation<Scalar> bb = allocate<Scalar>(domain());
    Field<One> a(aa), out(oo);
    Field<Scalar> b(bb);
    double factor = 2.0;
    sil::exterior::StagedOperator<Product<Radius>> const staged(Exec(), A(a), B(b), factor, true);
    factor = 17.0; // Cached geometry must remain unchanged.
    for (int pass = 0; pass < 2; ++pass) {
        fill_form(a, 0.4 + pass);
        fill_form(b, 0.7 - pass);
        staged(A(out), A(a), B(b));
        if constexpr (Radius == 0) {
            auto point_alloc = allocate<One>(domain());
            Field<One> point(point_alloc);
            ddc::parallel_for_each(
                    Exec(),
                    domain(),
                    KOKKOS_LAMBDA(Domain::discrete_element_type element) {
                        staged(sil::exterior::Cochain(point[element]),
                               sil::exterior::Cochain(a[element]),
                               sil::exterior::Cochain(b[element]),
                               element);
                    });
            auto const host_point = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),
                    point_alloc.allocation_kokkos_view());
            auto const host_field = Kokkos::
                    create_mirror_view_and_copy(Kokkos::HostSpace(), oo.allocation_kokkos_view());
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    for (int k = 0; k < 2; ++k)
                        for (int c = 0; c < 3; ++c)
                            EXPECT_NEAR(host_point(i, j, k, c), host_field(i, j, k, c), 1e-12);
        }
        auto host_a = Kokkos::
                create_mirror_view_and_copy(Kokkos::HostSpace(), aa.allocation_kokkos_view());
        auto host_b = Kokkos::
                create_mirror_view_and_copy(Kokkos::HostSpace(), bb.allocation_kokkos_view());
        auto host_out = Kokkos::
                create_mirror_view_and_copy(Kokkos::HostSpace(), oo.allocation_kokkos_view());
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                for (int k = 0; k < 2; ++k)
                    for (int c = 0; c < 3; ++c)
                        EXPECT_NEAR(
                                host_out(i, j, k, c),
                                (3.0 + k) * host_a(Radius == 0 ? i : (i + 1) % 2, j, k, (c + 1) % 3)
                                        * host_b(i, Radius == 0 ? j : (j + 1) % 2, k, 0),
                                1e-12);
    }
    EXPECT_THROW(
            (sil::exterior::StagedOperator<Product<Radius>>(Exec(), A(a), B(b), factor, false)),
            std::invalid_argument);
    auto wrong_alloc = allocate<Scalar>(halo());
    EXPECT_THROW(staged(A(out), A(a), B(Field<Scalar>(wrong_alloc))), std::invalid_argument);
}
TEST(StagedBilinearOperators, LocalDynamicOperands)
{
    check_product<0>();
}
TEST(StagedBilinearOperators, IndependentSpatialSampling)
{
    check_product<1>();
}
} // namespace

#include <similie/exterior/reduction_and_reconstruction/vertex_form_transfer.hpp>

namespace {
struct ComposedInteriorChecks
{
    template <class Rule>
    static void check(Rule const& rule)
    {
        auto positions = allocate<PositionIndex>(halo());
        auto metrics = allocate<MetricIndex>(domain());
        auto velocities = allocate<One>(domain());
        auto inputs = allocate<Two>(domain());
        auto result_alloc = allocate<One>(domain()), reference_alloc = allocate<One>(domain()),
             velocity_form_alloc = allocate<One>(domain()),
             transformed_alloc = allocate<One>(domain());
        auto input_form_alloc = allocate<Two>(domain());
        Field<PositionIndex> position(positions);
        Field<MetricIndex> metric(metrics);
        Field<One> velocity(velocities), result(result_alloc), reference(reference_alloc),
                velocity_form(velocity_form_alloc), transformed(transformed_alloc);
        Field<Two> input(inputs), input_form(input_form_alloc);
        fill_geometry(position, true);
        auto const inverse = sil::tensor::relabelize_indices_of<
                ddc::to_type_seq_t<typename Field<MetricIndex>::accessor_t::natural_domain_t>,
                sil::tensor::upper_t<ddc::to_type_seq_t<
                        typename Field<MetricIndex>::accessor_t::natural_domain_t>>>(metric);
        using Operation = sil::exterior::InteriorProduct<sil::tensor::Contravariant<Other>, Two>;
        sil::exterior::StagedVertexTransfer<false, Domain, Memory, Rule, One, Two> const
                reconstruct(
                        Exec(),
                        position,
                        rule,
                        A(velocity),
                        sil::exterior::Cochain<Field<Two>>(input));
        sil::exterior::StagedVertexTransfer<true, Domain, Memory, Rule, One> const
                project(Exec(), position, rule, sil::exterior::Form(transformed));
        sil::exterior::OperatorActingOnCochainInPlaceOfForm<Operation> const product;
        for (int pass = 0; pass < 2; ++pass) {
            fill_form(velocity, 0.2 + pass);
            fill_form(input, 0.8 - 0.1 * pass);
            std::tuple const cochains {A(velocity), sil::exterior::Cochain<Field<Two>>(input)};
            std::tuple const
                    forms {sil::exterior::Form(velocity_form), sil::exterior::Form(input_form)};
            product(Exec(),
                    A(reference),
                    cochains,
                    forms,
                    sil::exterior::Form(transformed),
                    sil::exterior::VertexFormReconstructionField(position, rule),
                    sil::exterior::VertexFormProjectionField(position, rule),
                    inverse);
            product(Exec(),
                    A(result),
                    cochains,
                    forms,
                    sil::exterior::Form(transformed),
                    reconstruct,
                    project,
                    inverse);
            auto host = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),
                    result_alloc.allocation_kokkos_view());
            auto expected = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),
                    reference_alloc.allocation_kokkos_view());
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    for (int k = 0; k < 2; ++k)
                        for (int c = 0; c < 3; ++c)
                            EXPECT_NEAR(host(i, j, k, c), expected(i, j, k, c), 1e-11);
        }
    }
};
TEST(StagedBilinearOperators, ComposedInteriorProduct)
{
    ComposedInteriorChecks::check(sil::tensor::PeriodicExtrapolationRule {});
}
TEST(StagedBilinearOperators, ClampedVertexComposition)
{
    ComposedInteriorChecks::check(sil::tensor::ClampExtrapolationRule {});
}
TEST(StagedBilinearOperators, ZeroVertexComposition)
{
    ComposedInteriorChecks::check(sil::tensor::ZeroExtrapolationRule {});
}

template <class Index, class Rule, bool Projection = false>
void check_transfer_adjoint()
{
    auto positions = allocate<PositionIndex>(halo());
    Field<PositionIndex> position(positions);
    fill_geometry(position, true);
    auto input = allocate<Index>(domain()), load = allocate<Index>(domain()),
         values = allocate<Index>(domain()), transpose = allocate<Index>(domain());
    fill_form(Field<Index>(input), .27);
    fill_form(Field<Index>(load), -.6);
    Kokkos::View<double*, Memory> volume("volume", domain().size());
    auto weights = Kokkos::create_mirror(volume);
    for (int i = 0; i < domain().size(); ++i)
        weights(i) = .5 + .2 * i;
    Kokkos::deep_copy(volume, weights);
    using Cochain = sil::exterior::Cochain<Field<Index>>;
    using Form = sil::exterior::Form<Field<Index>>;
    using Input = std::conditional_t<Projection, Form, Cochain>;
    using Output = std::conditional_t<Projection, Cochain, Form>;
    Input const x {Field<Index>(input)}, dual_load {Field<Index>(transpose)};
    Output const y {Field<Index>(values)}, v_load {Field<Index>(load)};
    sil::exterior::StagedVertexTransfer<Projection, Domain, Memory, Rule, Index> const
            transfer(Exec(), position, Rule {}, x);
    if constexpr (Projection)
        sil::exterior::VertexFormProjectionField(position, Rule {})(Exec(), y, x);
    else
        sil::exterior::VertexFormReconstructionField(position, Rule {})(Exec(), y, x);
    auto const u = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), input.span_cview());
    auto const v = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), load.span_cview());
    auto const observed
            = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), values.span_cview());
    transfer(Exec(), Output(Field<Index>(transpose)), x);
    auto const staged
            = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), transpose.span_cview());
    ddc::host_for_each(input.domain(), [&](typename FullDomain<Index>::discrete_element_type i) {
        EXPECT_NEAR(staged(i), observed(i), 1.e-12);
    });
    for (bool weighted : {false, true}) {
        if (weighted)
            transfer.adjoint(Exec(), dual_load, v_load, volume, 1.3);
        else
            transfer.adjoint(Exec(), dual_load, v_load);
        auto const dual
                = ddc::create_mirror_view_and_copy(Kokkos::HostSpace(), transpose.span_cview());
        double left = 0., right = 0.;
        ddc::host_for_each(
                input.domain(),
                [&](typename FullDomain<Index>::discrete_element_type i) {
                    auto const node = sil::exterior::detail::
                            stencil_node(domain(), Domain::discrete_element_type(i));
                    left += (weighted ? 1.3 * weights(node) : 1.) * observed(i) * v(i);
                    right += u(i) * dual(i);
                });
        EXPECT_NEAR(left, right, 1.e-11);
    }
}

TEST(StagedBilinearOperators, ScalarAndVolumeTransfers)
{
    check_transfer_adjoint<Scalar, sil::tensor::ClampExtrapolationRule>();
    check_transfer_adjoint<Scalar, sil::tensor::ClampExtrapolationRule, true>();
    check_transfer_adjoint<Three, sil::tensor::PeriodicExtrapolationRule>();
    check_transfer_adjoint<Three, sil::tensor::PeriodicExtrapolationRule, true>();
}

TEST(StagedBilinearOperators, PeriodicWeightedObservationAdjoint)
{
    check_transfer_adjoint<One, sil::tensor::PeriodicExtrapolationRule>();
    check_transfer_adjoint<Two, sil::tensor::PeriodicExtrapolationRule>();
}

TEST(StagedBilinearOperators, ClampedWeightedObservationAdjoint)
{
    check_transfer_adjoint<One, sil::tensor::ClampExtrapolationRule>();
    check_transfer_adjoint<Two, sil::tensor::ClampExtrapolationRule>();
}

TEST(StagedBilinearOperators, ZeroWeightedObservationAdjoint)
{
    check_transfer_adjoint<One, sil::tensor::ZeroExtrapolationRule>();
    check_transfer_adjoint<Two, sil::tensor::ZeroExtrapolationRule>();
}

TEST(StagedBilinearOperators, NaturalWeightedObservationAdjoint)
{
    check_transfer_adjoint<One, sil::tensor::NaturalScalarExtrapolationRule>();
    check_transfer_adjoint<Two, sil::tensor::NaturalScalarExtrapolationRule>();
}

TEST(StagedBilinearOperators, ProjectionAdjoint)
{
    check_transfer_adjoint<One, sil::tensor::PeriodicExtrapolationRule, true>();
    check_transfer_adjoint<Two, sil::tensor::PeriodicExtrapolationRule, true>();
    check_transfer_adjoint<Two, sil::tensor::NaturalScalarExtrapolationRule, true>();
}

TEST(StagedBilinearOperators, OneSidedTransferAdjoints)
{
    using namespace sil::tensor;
    // Reconstruction samples the lower faces. Projection samples the upper
    // faces. Each inverse shift must use the forward operator's closure.
    using Pair = std::pair<PeriodicExtrapolationRule, ZeroExtrapolationRule>;
    using Rules = ExtrapolationRules<Pair, Pair, Pair>;
    static_assert(!sil::tensor::detail::ShiftTranspose<Rules, false>::needs_scatter);
    static_assert(!sil::tensor::detail::ShiftTranspose<Rules, true>::needs_scatter);
    check_transfer_adjoint<Two, Rules>();
    check_transfer_adjoint<Two, Rules, true>();
}

TEST(StagedBilinearOperators, MixedWeightedObservationAdjoint)
{
    using namespace sil::tensor;
    using Rules = ExtrapolationRules<
            std::pair<PeriodicExtrapolationRule, PeriodicExtrapolationRule>,
            std::pair<NaturalScalarExtrapolationRule, ClampExtrapolationRule>,
            std::pair<ZeroExtrapolationRule, ZeroExtrapolationRule>>;
    static_assert(sil::tensor::detail::ShiftTranspose<Rules, false>::needs_scatter);
    static_assert(sil::tensor::detail::ShiftTranspose<Rules, true>::needs_scatter);
    static_assert(!sil::tensor::detail::has_local_transpose<ExtrapolationRules<
                          std::pair<ClampExtrapolationRule, ConstantScalarExtrapolationRule>>>);
    check_transfer_adjoint<One, Rules>();
    check_transfer_adjoint<Two, Rules>();
    check_transfer_adjoint<One, Rules, true>();
    check_transfer_adjoint<Two, Rules, true>();
}
} // namespace
