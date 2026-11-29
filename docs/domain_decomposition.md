# Domain decomposition module {#domain_decomposition}
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

## Domain graph and field ownership

`sil::domain_decomposition::Topology<N>` describes the adjacency of aligned
structured patches at runtime. Each physical patch owns its nodes and has one connection
per lower or upper face of each logical axis. A connection points to another
patch face or to a boundary node. `connect()` records the inverse relation on
the other patch automatically. `validate()` requires every face to be connected.
The graph supports any runtime number of patches, including periodic links to
the same patch. The dimension tags and ordering must agree across patches;
interfaces must have matching tangential extents. The graph does not remesh or
interpolate nonconforming faces.

An interface can map coincident boundary traces (`shared_boundary=true`),
or put the donor after the local last node (`shared_boundary=false`). Its affine
trace relation is

\f[ u_A = s u_B + j, \f]

where `orientation` supplies \f$s\f$ and `jump` supplies \f$j\f$. The reverse
connection has coefficients \f$1/s\f$ and \f$-j/s\f$. These numbers are
sampling rules; they do not merge storage or assign global unknowns. When both
patches store the shared trace, their global numbering must express the intended
ownership or identification. The potential flow example uses disjoint ownership.
`IndexedScalarField` maps local nodes to those global numbers. The caller keeps
its index allocation alive while kernels or assembly use it.

`DomainDecomposition` couples the topology to each patch's primal field,
geometry, physics and optional flux field. `FieldRole` selects which field a boundary rule
acts on. Physical boundaries can prescribe a scalar value, use natural or
constant continuation, clamp, or set an exterior value. The default flux
boundary is zero. `extrapolation_rules(id)` returns the ordinary tensor
extrapolation API, so a differential operator samples across interfaces without
changing its local formula. The graph stores metadata; donor views borrow their
source allocations. Keep both the source and transformed bindings alive until
their kernels finish. `DomainExecution` partitions the Kokkos execution space by
patch and fences each partition at the end of a phase.

## Differential operators and assembly

An exterior operator evaluates a local stencil with `value()` and a field value
with `operator()`. `make_domain_decomposition_operator(domains, operation)`
copies a local operator to each physical patch. `DomainDecompositionOperator<Operator>` forwards
`value(id, ...)` and `operator()(id, ...)` to that patch's local operator and can
run its bulk `operator()` over partitioned execution spaces. The caller supplies
the local sampling rules and any geometry arguments required by the operator.
Copy `operators[id]` into a device kernel for local pointwise calls. The
assembly path in `domain_decomposition/differential_operator.hpp` accepts a
stencil factory that runs in device kernels and supplies the operator's
`value()` arguments. It composes
each local stencil coefficient with the input field's extrapolation basis,
converting donor samples to global columns and prescribed values to a constant
term. Output rows and input columns may have different component indices, as
with a coboundary from scalar nodes to edges. This lets the same assembly path
serve a coboundary, codifferential, or a composite operator when it provides a
stencil-valued `value()` call. `StencilCoordinates::Absolute` uses entries as
physical sample indices, as returned by `Coboundary::value()`. Select
`StencilCoordinates::Relative` for stencils whose indices represent offsets
plus one, with the center at one, as returned by the scalar dual-field
`Codifferential::value()` overload. `FieldRole` selects the input field and its
corresponding rules; primal is the default.

The caller chooses a capacity large enough for the global columns after donor
and lazy-cochain composition, and supplies globally numbered output and input
domains. The matrix may be rectangular. Every output row needs a unique owner,
and each output component needs its own
global row number; `IndexedScalarField` supplies numbering only for scalars.
For a field \f$u\f$, assembly gives \f$F(u)=Au+c\f$ and returns the load
\f$b=-c\f$, so homogeneous differential equations read \f$Au=b\f$. Empty
rows are retained, with unit scaling when normalization is requested. The
public generic assembler does
not impose physical Dirichlet rows; operators needing those constraints add
them before finalization.

For example, after binding numbered scalar input and one-form output patches,
a two-dimensional coboundary can be assembled as follows. `Direction` is the
covariant natural index of the two logical axes and `Scalar` is the scalar
index. Declare the stencil factory at namespace scope. A named functor with a
`KOKKOS_FUNCTION` call operator also works with CUDA, where NVCC restricts
extended lambdas inside generic lambdas:

```cpp
struct ScalarCoboundaryStencil
{
    template <class Operator, class Input, class Rules, class Element, class Component>
    KOKKOS_FUNCTION auto operator()(
            Operator const& op, Input const&, Rules const&, Element elem, Component component) const
    {
        auto const chain = sil::exterior::tangent_basis<
                1, typename Input::non_indices_domain_t, typename Input::memory_space>(
                typename Input::non_indices_domain_t::discrete_element_type {});
        auto const lower = sil::exterior::tangent_basis<
                0, typename Input::non_indices_domain_t, typename Input::memory_space>(
                typename Input::non_indices_domain_t::discrete_element_type {});
        return op.value(chain, lower, elem, component);
    }
};

auto const operators = sil::domain_decomposition::make_domain_decomposition_operator(
        input_domains, sil::exterior::Coboundary<Direction, Scalar> {});
auto const system
        = sil::domain_decomposition::assemble_domain_decomposition_differential_operator<2>(
                exec, output_domains, input_domains, operators,
                ScalarCoboundaryStencil {}, output_rows, input_columns);
```

The scalar Laplacian adapter constructs a lazy dual flux \f$\star d\phi\f$ on
each patch, with the material diffusivity in the constitutive Hodge map, then
applies transposed incidence and inverse dual volume to assemble the scalar
Laplacian. The local Hodge pairing uses the full cell Jacobian, so skew cells
can couple derivatives along different logical axes. A complementary
stabilization term vanishes on constant physical forms. Flux samples across
an interface use the donor patch's geometry and material. The matrix stores
the linear response to unknowns, while interface jumps and prescribed boundary
values contribute to the right-hand side. Dirichlet nodes become identity
rows. `assemble_domain_decomposition_laplacian_rhs()` recomputes a load with the
saved row scales and matrix; it requires unchanged geometry, material, ownership and
boundary kinds. Matrix normalization scales each row by its largest absolute
coefficient.

See the \ref onelab_potential_flow_example "ONELAB potential flow example" for a
complete application using mapped patches with a circulation cut.
