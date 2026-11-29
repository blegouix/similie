// SPDX-FileCopyrightText: 2026 Baptiste Legouix
// SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED

#include <array>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <similie/domain_decomposition/domain_decomposition.hpp>
#include <similie/domain_decomposition/stencil_composition.hpp>
#include <similie/tensor/tensor.hpp>
#include <similie/tensor/tensor_indices/character.hpp>

namespace {
namespace dd = sil::domain_decomposition;
using sil::tensor::BoundarySide;
struct X
{
};
struct GridX
{
    using continuous_dimension_type = X;
};
struct ScalarPhysics
{
    double density;
};

template <class... Dimensions>
struct ScalarField
{
    using component_type = sil::tensor::Covariant<sil::tensor::ScalarIndex>;
    using non_indices_domain_t = ddc::DiscreteDomain<Dimensions...>;
    using discrete_domain_type = ddc::DiscreteDomain<Dimensions..., component_type>;
    using indices_domain_t = ddc::DiscreteDomain<component_type>;
    using memory_space = Kokkos::DefaultExecutionSpace::memory_space;
    non_indices_domain_t grid;
    double* storage;
    KOKKOS_FUNCTION non_indices_domain_t non_indices_domain() const
    {
        return grid;
    }
    template <class Element, class Component>
    KOKKOS_FUNCTION double mem(Element element, Component) const
    {
        std::size_t index = 0;
        ((index = index * grid.template extent<Dimensions>() + element.template uid<Dimensions>()
                  - grid.front().template uid<Dimensions>()),
         ...);
        return storage[index];
    }
};

dd::Topology<1> graph(bool shared = false)
{
    dd::Topology<1> topology(2);
    std::size_t const wall
            = topology.add_boundary({sil::tensor::NaturalScalarExtrapolationRule {}});
    std::size_t const prescribed
            = topology.add_boundary({sil::tensor::PrescribedScalarExtrapolationRule {7.0}});
    topology.connect({0, 0, BoundarySide::Upper}, {1, 0, BoundarySide::Upper}, shared, 2.0, 3.0);
    topology.connect_boundary({0, 0, BoundarySide::Lower}, wall);
    topology.connect_boundary({1, 0, BoundarySide::Lower}, prescribed);
    return topology;
}
TEST(DomainDecomposition, RuntimeValidation)
{
    EXPECT_NO_THROW(graph().validate());
    dd::Topology<1> incomplete(2);
    EXPECT_THROW(incomplete.validate(), std::invalid_argument);
    EXPECT_THROW(
            incomplete.connect({0, 0, BoundarySide::Lower}, {0, 0, BoundarySide::Lower}),
            std::invalid_argument);
    EXPECT_THROW(
            incomplete
                    .connect({0, 0, BoundarySide::Lower}, {1, 0, BoundarySide::Lower}, false, 0.0),
            std::invalid_argument);
    EXPECT_THROW(
            incomplete.connect_boundary({0, 1, BoundarySide::Lower}, 2),
            std::invalid_argument);
    EXPECT_THROW(
            incomplete.connect_boundary({0, 0, BoundarySide::Lower}, 1),
            std::invalid_argument);
    auto complete = graph();
    EXPECT_THROW(
            complete.connect({0, 0, BoundarySide::Lower}, {1, 0, BoundarySide::Lower}),
            std::invalid_argument);
    complete.add_boundary({sil::tensor::ZeroExtrapolationRule {}});
    EXPECT_THROW(complete.validate(), std::invalid_argument);
}

TEST(DomainDecomposition, RuntimeDomainCount)
{
    for (std::size_t count : {3, 7}) {
        dd::Topology<1> topology(count);
        std::vector<std::array<double, 3>> storage(count);
        std::vector<dd::DomainData<ScalarField<GridX>, ScalarField<GridX>, ScalarPhysics>> data;
        for (std::size_t id = 0; id < count; ++id) {
            topology.connect(
                    {id, 0, BoundarySide::Upper},
                    {(id + 1) % count, 0, BoundarySide::Lower},
                    false);
            storage[id] = {double(3 * id), double(3 * id + 1), double(3 * id + 2)};
            ScalarField<GridX> const
                    field {{ddc::DiscreteElement<GridX>(10 * id), ddc::DiscreteVector<GridX>(3)},
                           storage[id].data()};
            data.push_back(dd::domain_data(field, field, ScalarPhysics {1.0}));
        }
        dd::DomainDecomposition const domains(topology, std::move(data));
        EXPECT_EQ(domains.domain_count(), count);
        for (std::size_t id = 0; id < count; ++id)
            EXPECT_DOUBLE_EQ(
                    domains.extrapolation_rules(
                                   id)(domains.field(id), ddc::DiscreteElement<GridX>(10 * id + 3))
                            .mem(ddc::DiscreteElement<typename ScalarField<GridX>::component_type>(
                                    0)),
                    storage[(id + 1) % count][0]);
    }
}

template <std::size_t Axis>
struct Coordinate
{
};
template <std::size_t Axis>
struct GridDimension
{
    using continuous_dimension_type = Coordinate<Axis>;
};

template <std::size_t... Axis>
void check_periodic_rank(std::index_sequence<Axis...>)
{
    dd::Topology<sizeof...(Axis)> topology(1);
    for (std::size_t axis = 0; axis < sizeof...(Axis); ++axis)
        topology.connect({0, axis, BoundarySide::Lower}, {0, axis, BoundarySide::Upper}, false);
    std::size_t count = 1;
    for (std::size_t axis = 0; axis < sizeof...(Axis); ++axis)
        count *= 3;
    std::vector<double> storage(count);
    for (std::size_t index = 0; index < count; ++index)
        storage[index] = index;
    ScalarField<GridDimension<Axis>...> const
            field {{ddc::DiscreteElement<GridDimension<Axis>...>((void(Axis), 0)...),
                    ddc::DiscreteVector<GridDimension<Axis>...>((void(Axis), 3)...)},
                   storage.data()};
    dd::DomainDecomposition const
            domains(topology, std::vector {dd::domain_data(field, field, ScalarPhysics {1.0})});
    auto const rules = domains.extrapolation_rules(0);
    ddc::DiscreteElement<GridDimension<Axis>...> exterior((void(Axis), 1)...);
    exterior.template uid<GridDimension<0>>() = std::size_t(-1);
    exterior.template uid<GridDimension<1>>() = 4;
    ddc::DiscreteElement<GridDimension<Axis>...> first((void(Axis), 1)...), second(first);
    first.template uid<GridDimension<0>>() = 2;
    first.template uid<GridDimension<1>>() = 2;
    second.template uid<GridDimension<0>>() = 0;
    second.template uid<GridDimension<1>>() = 1;
    ddc::DiscreteElement<typename decltype(field)::component_type> const component(0);
    double const expected
            = (field.mem(first, component) + 2.0 * field.mem(second, component)) / 3.0;
    EXPECT_DOUBLE_EQ(rules(field, exterior).mem(component), expected);
    EXPECT_DOUBLE_EQ(
            sil::tensor::detail::contract_extrapolation_basis(
                    rules.value(field.non_indices_domain(), exterior),
                    [&](auto entry) { return field.mem(entry, component); },
                    [&](std::size_t source) {
                        return source == 1
                                       ? rules.template boundary_rule<0, false>()(field, exterior)
                                                 .mem(component)
                                       : rules.template boundary_rule<1, true>()(field, exterior)
                                                 .mem(component);
                    }),
            expected);
}

TEST(DomainDecomposition, PeriodicCorners2DAnd4D)
{
    check_periodic_rank(std::make_index_sequence<2> {});
    check_periodic_rank(std::make_index_sequence<4> {});
}


TEST(DomainDecomposition, EntrySideAffineInverseAndPhysics)
{
    std::array<double, 3> a {1, 2, 3}, b {4, 5, 6};
    ScalarField<GridX> const
            first {{ddc::DiscreteElement<GridX>(10), ddc::DiscreteVector<GridX>(3)}, a.data()};
    ScalarField<GridX> const
            second {{ddc::DiscreteElement<GridX>(30), ddc::DiscreteVector<GridX>(3)}, b.data()};
    dd::DomainDecomposition const
            domains(graph(),
                    std::
                            vector {dd::domain_data(first, first, ScalarPhysics {2.0}),
                                    dd::domain_data(second, second, ScalarPhysics {4.0})});
    auto const rules_a = domains.extrapolation_rules(0);
    auto const rules_b = domains.extrapolation_rules(1);
    ddc::DiscreteElement<typename ScalarField<GridX>::component_type> const component(0);
    EXPECT_DOUBLE_EQ(rules_a(first, ddc::DiscreteElement<GridX>(13)).mem(component), 15.0);
    EXPECT_DOUBLE_EQ(rules_a(first, ddc::DiscreteElement<GridX>(14)).mem(component), 13.0);
    EXPECT_DOUBLE_EQ(rules_b(second, ddc::DiscreteElement<GridX>(33)).mem(component), 0.0);
    EXPECT_DOUBLE_EQ(rules_b(second, ddc::DiscreteElement<GridX>(29)).mem(component), 7.0);
    EXPECT_DOUBLE_EQ(rules_a(first, ddc::DiscreteElement<GridX>(9)).mem(component), 0.0);
    EXPECT_DOUBLE_EQ(domains.data(0).physics.density, 2.0);
    auto const flux = domains.extrapolation_rules<dd::FieldRole::Flux>(0, 50.0);
    EXPECT_DOUBLE_EQ(flux(first, ddc::DiscreteElement<GridX>(13)).mem(component), 12.0);
    dd::DomainDecomposition const
            shared(graph(true),
                   std::
                           vector {dd::domain_data(first, first, ScalarPhysics {2.0}),
                                   dd::domain_data(second, second, ScalarPhysics {4.0})});
    EXPECT_DOUBLE_EQ(
            shared.extrapolation_rules(0)(first, ddc::DiscreteElement<GridX>(13)).mem(component),
            13.0);
    auto const geometry = domains.extrapolation_rules<dd::FieldRole::Geometry>(0, 50.0);
    EXPECT_DOUBLE_EQ(geometry(first, ddc::DiscreteElement<GridX>(13)).mem(component), 6.0);
    auto basis = [](auto const& donor, auto entry, auto) {
        return donor.non_indices_domain().front().template uid<GridX>() == 30
                               && entry.template uid<GridX>() == 31
                       ? 1.0
                       : 0.0;
    };
    auto evaluate_basis = [&](auto const& rules, auto const& field, auto sample, auto element) {
        double result = 0.0;
        dd::detail::visit_rule_basis(
                rules,
                field,
                element,
                component,
                1.0,
                [&](auto const& donor, auto entry, auto index, double weight) {
                    result += weight * sample(donor, entry, index);
                },
                [&](double value) { result += value; });
        return result;
    };
    EXPECT_DOUBLE_EQ(
            evaluate_basis(rules_a, domains.field(0), basis, ddc::DiscreteElement<GridX>(14)),
            5.0);
    EXPECT_DOUBLE_EQ(
            evaluate_basis(rules_a, domains.field(0), basis, ddc::DiscreteElement<GridX>(11)),
            0.0);
}

void check_generated_rules_on_cuda()
{
    Kokkos::View<double*> a("a", 3), b("b", 3), result("result", 2);
    Kokkos::deep_copy(a, 1.0);
    Kokkos::deep_copy(b, 4.0);
    ScalarField<GridX> const
            first {{ddc::DiscreteElement<GridX>(10), ddc::DiscreteVector<GridX>(3)}, a.data()};
    ScalarField<GridX> const
            second {{ddc::DiscreteElement<GridX>(30), ddc::DiscreteVector<GridX>(3)}, b.data()};
    dd::DomainDecomposition const
            domains(graph(),
                    std::
                            vector {dd::domain_data(first, first, ScalarPhysics {1.0}),
                                    dd::domain_data(second, second, ScalarPhysics {1.0})});
    auto const rules = domains.extrapolation_rules(0);
    auto const field = domains.field(0);
    Kokkos::parallel_for(
            "graph_rules",
            1,
            KOKKOS_LAMBDA(int) {
                ddc::DiscreteElement<typename ScalarField<GridX>::component_type> const component(
                        0);
                result(0) = rules(field, ddc::DiscreteElement<GridX>(13)).mem(component);
                ddc::DiscreteElement<GridX> const exterior(13);
                result(1) = sil::tensor::detail::contract_extrapolation_basis(
                        rules.value(field.non_indices_domain(), exterior),
                        [&](auto entry) { return field.mem(entry, component); },
                        [&](std::size_t) {
                            return rules.template boundary_rule<0, true>()(field, exterior)
                                    .mem(component);
                        });
            });
    auto const host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
    EXPECT_DOUBLE_EQ(host(0), 11.0);
    EXPECT_DOUBLE_EQ(host(1), host(0));
}
TEST(DomainDecomposition, GeneratedRulesOnCuda)
{
    check_generated_rules_on_cuda();
}

} // namespace
