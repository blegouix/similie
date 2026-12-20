# Refactoring discrete exterior calculus in SimiLie
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

**Status** — Design proposal for discussion. The proposed concepts, names and
module boundaries have yet to be validated.

Every mathematical operator should have one canonical definition. The spaces
on which it acts should determine its discretization. The mathematical
properties of those spaces should determine which execution strategies are
available.

A practical test of this design is to add a fifth compatible basis family.
Once its transformations are implemented, the existing coboundary, Hodge
star, codifferential, Laplacian, interior product, Lie derivative and physics
operators should work without modification.

## 1. Assessment of the current architecture

Compared with `main` at `9711c99`, the `generalize-reconstruction` branch at
`4298e36` introduced 59 files under `src/similie`.

| Module | New files |
|---|---:|
| `basis_function` | 16 |
| `exterior` | 31 |
| `feec` | 11 |
| `physics` | 1 |

Of these, 22 files have a `periodic_`, `cartesian_` or `fourier_` prefix,
accounting for 2,391 lines. The more important finding is that several
applications construct similar mathematical operators through different
interfaces.

| Discretization path | Principal use |
|---|---|
| Original tensor-based DEC | Historical examples |
| Cartesian scalar operators | 2D scalar field |
| Periodic reconstruction and Hodge operators | Taylor–Green vortex (TGV) |
| Mapped periodic operators | Mapped TGV |
| Patch gradients and integration | Elasticity, potential flow and 2D inductor |
| Structured compatible form reconstruction | 3D inductor |

The Laplacian illustrates the overlap. In addition to the original
[Laplacian](src/similie/exterior/laplacian/laplacian.hpp), the library has
Cartesian scalar, Fourier scalar, strip assembly, composed and staged
implementations, plus weak and mixed FEEC systems.

Some distinctions are fundamental. A mixed variational problem introduces
additional unknowns. A Fourier transform and a local polynomial evaluation
need different algorithms. Other distinctions arise because operators have
to rediscover the topology, basis, geometry or representation of their inputs.

The refactoring should remove this repeated reasoning. Renaming or merging
headers alone would leave the underlying problem intact.

## 2. Mathematical foundation

Start from the discrete de Rham complex. In three dimensions it takes the form

$$
C^0 \xrightarrow{D_0} C^1 \xrightarrow{D_1} C^2 \xrightarrow{D_2} C^3,
\qquad D_{k+1}D_k=0.
$$

Here $C^k$ is a space of cochains on oriented $k$-cells. Let $I_k$ reconstruct
a differential form from a cochain, and let $R_k$ reduce a differential form
to a cochain. A compatible family of reconstructions satisfies

$$
d I_k = I_{k+1} D_k.
$$

For example, differentiating a reconstructed potential must give the same
field as reconstructing the oriented edge differences of its vertex values.
This property connects the spaces of consecutive degrees. A point evaluator
for a single degree cannot establish it on its own.

| Primitive | Responsibility |
|---|---|
| Coboundary | Incidence and orientation |
| Reconstruction | Cochains to differential forms |
| Reduction | Differential forms to cochains |
| Pullback and inverse pullback | Change of coordinates |
| Continuous Hodge star | Metric and orientation |
| Integration | Integration domain, measure and numerical rule |
| Adjoint | Duality under a specified pairing |
| Linear solve | Inversion where required |

Physics continues to act on differential forms. Incidence acts on cochains.
The transitions between these representations should be explicit, including
when an optimized implementation avoids materializing an intermediate field.

## 3. Missing abstractions

### 3.1. A discrete complex and its form spaces

SimiLie already has tensors, forms, cochains, DDC domains, positions, metrics,
basis evaluators and extrapolation rules. Their relationships are currently
assembled in each application.

A discrete de Rham complex could provide the spaces for each form degree.
The following C++ is illustrative.

```cpp
DiscreteDeRhamComplex<Topology, Basis, Geometry> complex(topology, basis, geometry);

auto const vertices = complex.space<0>();
auto const edges = complex.space<1>();
auto const faces = complex.space<2>();
```

A space would describe its degrees of freedom, orientation, placement,
coefficient domain and transformations to adjacent spaces. It would leave
ownership of physical fields to the caller. A potential and its derivative
may occupy different spline spaces even when defined on the same mesh.

This is also the right place to distinguish integral cochains, control
coefficients and point samples. Their arrays can have identical sizes while
representing different quantities. A builder is needed only when a change
of representation actually requires it.

### 3.2. Compatible basis families

Preserve the four [DDC-style concepts](src/similie/basis_function/concepts.hpp)
for builders and evaluators in one and several dimensions, including their
adjoints. Add a higher-level contract describing how the spaces of consecutive
degrees fit together.

In one dimension, let $N_i$ denote nodal functions and $E_i$ the associated
edge functions. With the appropriate endpoint conventions,

$$
N_i' = E_{i-1}-E_i,
\qquad
d\left(\sum_i u_i N_i\right)
= \sum_i (u_{i+1}-u_i) E_i\,dx.
$$

A compatible family should provide the nodal and edge factors, their domains,
the builders and evaluators for each, and the changes of coordinates between
control coefficients and integral degrees of freedom.

[FormBasisLine](src/similie/basis_function/form_basis.hpp) already implements
part of this construction. It should connect to the common builder and
evaluator interfaces.

For tensor products, use the edge factor along each direction spanned by a
form component and the nodal factor in the remaining directions.

| Component | Tensor product |
|---|---|
| Scalar | $N_x \otimes N_y \otimes N_z$ |
| $dx$ | $E_x \otimes N_y \otimes N_z$ |
| $dy$ | $N_x \otimes E_y \otimes N_z$ |
| $dz$ | $N_x \otimes N_y \otimes E_z$ |
| $dx \wedge dy$ | $E_x \otimes E_y \otimes N_z$ |
| $dx \wedge dy \wedge dz$ | $E_x \otimes E_y \otimes E_z$ |

SimiLie's tensor indices already encode these directions. Using them to
select the factors would remove many hand-written component loops.

The factors can be chosen independently. The inductor could combine cubic
splines in the radial and axial directions with Fourier functions in the
angular direction. Only the Fourier direction requires a periodic parameter.

Retain cell-local constant reconstruction. Advertise the commuting property
only for the spaces and degrees where it holds. A piecewise constant
reconstruction of arbitrary nodal data cannot generally reproduce its
nonzero edge differences by ordinary differentiation inside a cell.

### 3.3. Topology independent of storage

A rectangular DDC domain describes storage and iteration very well. It does
not by itself determine which degrees of freedom are identified, collapsed
or absent.

[StructuredComplex3D](src/similie/exterior/structured_complex.hpp) currently
handles periodic wrapping, collapsed cylindrical edges, identification of
axial degrees of freedom and component numbering in the same indexing code.

A general cell complex should expose the domain of each degree, oriented
boundaries, identification of cells, active degrees of freedom and the
relationship between primal and dual cells. Then the coboundary always follows
from the same incidence formula.

$$
(D_k c)(\sigma^{k+1}) =
\sum_{\tau^k \subset \partial\sigma^{k+1}}
[\sigma:\tau] c(\tau).
$$

A structured implementation can compute incidence implicitly. A more general
complex could store connectivity. This also leaves room for multipatch
domains, domains with holes and unstructured meshes.

### 3.4. Geometry and pullbacks

Unify the original position tensor, mapped cells, periodic displacements and
patch-specific Jacobians behind a mapping from a reference domain to the
physical domain.

$$
F:\widehat\Omega\to\Omega,
\qquad F(\xi),\quad DF(\xi),\quad DF^{-1}(\xi),\quad \det DF(\xi).
$$

At regular points, the pullback determines how every degree transforms.

$$
(F^*\omega)_\xi(v_1,\ldots,v_k)
= \omega_{F(\xi)}(DF_\xi v_1,\ldots,DF_\xi v_k).
$$

The [periodic mapping](src/similie/exterior/discrete_hodge_star/periodic_mapping.hpp)
currently contains explicit three-dimensional metric transformations.
General tensor operations should supply these transformations. A Cartesian
grid then provides an affine mapping with constant Jacobian.

The cylindrical axis in the inductor is a genuine exception. Its coordinate
map becomes singular. The complex must identify collapsed cells, and the
basis must supply regular traces. Evaluating a generic inverse Jacobian at
the axis would be invalid.

### 3.5. Boundary conditions and constraints

Separate five responsibilities that are often grouped under boundary conditions.

| Notion | Example | Owner |
|---|---|---|
| Topological identification | Periodicity | Cell complex |
| Basis closure | Greville spline closure | Basis construction |
| Physical boundary condition | Dirichlet or Neumann | Admissible space and equation |
| Extrapolation | Clamp, mirror or halo | Field access |
| Regularity | Cylindrical axis | Constraints and compatible spaces |

A Greville closure does not prescribe a physical boundary condition.
Periodic identification says nothing about the spatial variation of the
metric. Clamping a field access does not generally impose a Neumann condition.

The existing extrapolation rules can remain. A complementary constraint
mechanism could express an admissible field as

$$
u=P\widehat u+g,
$$

where $P$ injects independent degrees of freedom and $g$ supplies prescribed
values. For a Galerkin system with the same test and trial constraints,

$$
P^T A P\widehat u=P^T(b-Ag).
$$

This works with assembled and matrix-free actions. For compatible homogeneous
spaces the injections must also respect incidence, so that
$D_k P_k=P_{k+1}\widehat D_k$. Nonhomogeneous data require a consistent
lifting. Natural boundary terms still belong to the equation.

### 3.6. Operators acting on whole fields

Several [historical concepts](src/similie/exterior/concepts.hpp) assume
element-local evaluation. Preserve them for operations that admit it, and
introduce a field-level contract above them.

| Level | Examples |
|---|---|
| Pointwise | Continuous Hodge star, constitutive law |
| Local discrete | Incidence, cell-local reduction |
| Whole field | Spline builder, FFT, inverse consistent mass |

A field operator should specify input and output spaces, execution space,
workspace and aliasing requirements. Linear actions should expose a transpose
or adjoint with a clearly stated pairing. A Euclidean transpose and a
metric-weighted adjoint are different operations.

A spline solve or Fourier transform cannot generally be evaluated by a
bounded local stencil. Keep local staging as an optional capability.
[StagedOperator](src/similie/exterior/staged_operator/staged_operator.hpp)
and the existing [representation adapters](src/similie/exterior/operator_representation.hpp)
provide starting points.

## 4. Canonical operator definitions

### 4.1. Discrete Hodge star and FEEC mass

For the strong formulation, reconstruct a primal cochain, apply the
continuous Hodge star and reduce onto the complementary dual cells.

$$
H_k^{\mathrm{strong}} =
R_{n-k}^{\mathrm{dual}} \circ \star_g \circ I_k^{\mathrm{primal}}.
$$

The original [DiscreteHodgeStar](src/similie/exterior/discrete_hodge_star/discrete_hodge_star.hpp)
already follows this design. Extend it to field-level transformations.

For finite element exterior calculus (FEEC), let $B_k$ evaluate reconstructed
forms at integration points. Let $W_g$ contain the integration weights,
measure and metric pairing in the chosen frame. The Gram operator is

$$
M_k=B_k^T W_g B_k.
$$

Its action can be expressed generically.

```cpp
reconstruct(samples, cochain);
metric_pairing(weighted_samples, samples);
reconstruct.adjoint(output, weighted_samples);
```

The evaluator's adjoint is unweighted here. Apply the measure exactly once.
The existing [Galerkin helpers](src/similie/feec/galerkin.hpp) already support
part of this construction. Quadrature is one way to compute the pairing.
Analytic integration and exact mode weights are other possible realizations.

The Cartesian edge Hodge, Fourier Hodge, periodic strong Hodge, mapped
periodic Gram and basis-specific mass implementations should be reviewed
against these two definitions. Keep useful kernels behind the common actions.

### 4.2. Codifferential

The strong codifferential composes a primal Hodge star, the dual coboundary
and an inverse Hodge star, with the sign determined by orientation conventions.
The FEEC codifferential on the admissible spaces is

$$
\delta_k=M_{k-1}^{-1}D_{k-1}^T M_k.
$$

Supply the mass inversion strategy independently. An inverse may be diagonal,
a sequence of line solves or a global solve. The codifferential should not
select it by inspecting the basis name.

### 4.3. Laplacian

The positive Hodge Laplacian has one canonical composition.

$$
\Delta_k=D_{k-1}\delta_k+\delta_{k+1}D_k.
$$

Omit the absent term at either end of the complex. The existing
[composed Laplacian](src/similie/exterior/laplacian/composed_laplacian.hpp)
is a useful starting point.

For the weak FEEC operator, multiply by $M_k$ and simplify the composition.

$$
M_k\Delta_k =
M_k D_{k-1} M_{k-1}^{-1} D_{k-1}^T M_k
+ D_k^T M_{k+1} D_k.
$$

This avoids an unnecessary inverse mass application. Keep the
[direct weak operator](src/similie/feec/hodge_laplacian.hpp) and the
[mixed system](src/similie/feec/mixed_hodge.hpp) as related ways to solve the
variational problem. The latter retains auxiliary fluxes and has different
solver and preconditioning requirements.

### 4.4. Interior product

For a velocity one-cochain $u$ and a $k$-cochain $w$, reconstruct both
fields, raise the velocity index with the metric, contract pointwise, then
reduce the resulting form.

$$
R_{k-1}\left(\iota_{(I_1 u)^\sharp} I_k w\right).
$$

For FEEC, an appropriate variational projection can supply the output
cochain. The pointwise contraction should remain independent of quadrature,
basis family, periodicity and grid geometry.

### 4.5. Lie derivative

[LieDerivative](src/similie/exterior/lie_derivative/lie_derivative.hpp)
already expresses Cartan's identity in terms of supplied actions.

$$
\mathcal L_u\omega=d(\iota_u\omega)+\iota_u(d\omega).
$$

Its closed-form path omits the second term when $d\omega=0$. This is a
good model for other derived operators because the simplification follows
from a mathematical property of the operand.

## 5. Performance and execution strategies

A generic operator definition does not require the same computational kernel
on every problem. For example, the action $B_k^T W_g B_k$ admits several
implementations.

| Available property | Candidate strategy |
|---|---|
| General geometry | Matrix-free integration |
| Local basis support | Sparse assembly |
| Tensor-product structure | Sum factorization |
| Separable metric and measure | Kronecker products |
| Translation invariance | Convolution |
| Fourier representation and translation-invariant coefficients | Diagonal mode multiplication |
| Repeated local coefficients | Staged operator |
| Diagonal mass | Pointwise scaling |

Select a strategy only when its assumptions are established. Fourier
functions remain valid on a periodic logical axis under a physical mapping,
but the physical mass generally couples modes. Periodic splines can use
translation-invariant line kernels without FFTs.

For TGV, retain explicit comparisons of Laplacian composition strategies,
including Cartesian specializations on compatible geometries. Always retain
the general DEC composition as the reference implementation.

Simplifications such as $D_{k+1}D_k=0$, $(AB)^T=B^TA^T$ and
$M_k M_k^{-1}=I$ should be justified by the actual spaces and actions.
An approximate iterative inverse cannot automatically be cancelled. A
uniform-grid identity may cease to hold when a metric varies spatially.

Start with explicit composition classes and compile-time specialization.
Measure compile time, memory, setup cost, operator throughput, iteration
counts and end-to-end time before investing in symbolic simplification.

## 6. Opportunities beyond this branch

### Generalize staging

Extend staging to cover local stencils, one-dimensional factors, cached
transform plans and mode weights, quadrature data and sparse matrices.
Each representation should implement the same action on the same spaces.
Keep a direct evaluation path for verification.

### Unify assembled and matrix-free systems

Use one definition of local contributions for the action $y=Ax$ and for
assembly whenever the operator admits practical sparse assembly. A global
operator need not expose an explicit matrix. The solver should be able to
use a separate approximate operator for preconditioning.

Elasticity and magnetostatics are good candidates. The current
[strip Laplacian](src/similie/exterior/laplacian/patch_laplacian.hpp) also
illustrates how assembly, Dirichlet elimination and a circulation jump can
be separated from the underlying flux balance.

### Reuse nonlinear physics

For a fixed linear reconstruction $B$, fixed pairing $W$ and differentiable
pointwise constitutive law $f$, a variational residual and its Jacobian take
the form

$$
F(u)=B^T W f(Bu),
\qquad J_F(u)=B^T W J_f(Bu) B.
$$

The same constitutive law can support residual evaluation, matrix-free
Jacobian products and assembled Jacobians. State-dependent geometry or
reconstruction would require additional derivative terms.

### Prepare for domain decomposition

Separate connectivity, field access and basis construction so that halo
exchanges, multipatch constraints and distributed transformations can be
introduced without changing the mathematical operators. A global basis
transform may require communication beyond neighboring halos.

## 7. Possible module organization

The following tree illustrates responsibilities. Existing modules may be
able to host some of them.

```text
similie/
├── basis_function/
│   ├── concepts.hpp
│   ├── constant.hpp
│   ├── lagrange.hpp
│   ├── splines.hpp
│   ├── fourier.hpp
│   ├── tensor_product.hpp
│   └── compatible_basis.hpp
├── exterior/
│   ├── concepts.hpp
│   ├── complex.hpp
│   ├── form_space.hpp
│   ├── form.hpp
│   ├── cochain.hpp
│   ├── coboundary/
│   ├── reduction_and_reconstruction/
│   ├── discrete_hodge_star/
│   ├── continuous_hodge_star/
│   ├── codifferential/
│   ├── laplacian/
│   ├── interior_product/
│   ├── lie_derivative/
│   ├── integration/
│   └── quadrature/
├── geometry/
│   ├── concepts.hpp
│   ├── mapping.hpp
│   └── pullback.hpp
├── feec/
│   ├── pairing.hpp
│   ├── mass.hpp
│   ├── projection.hpp
│   └── mixed_formulation.hpp
├── operators/
│   ├── concepts.hpp
│   ├── composition.hpp
│   ├── adjoint.hpp
│   ├── staging.hpp
│   └── assembly.hpp
├── tensor/
├── physics/
└── solvers/
```

Geometry could live in `mesher` or `tensor`, and composition could remain in
`exterior`. Settle these boundaries after validating the interfaces.

The [FEEC target](src/similie/feec/CMakeLists.txt) depends on `exterior`,
while several Laplacian headers in `exterior` include FEEC headers. Remove
this reverse dependency. Strong DEC should be usable independently of FEEC.
Both formulations can depend on shared geometry, basis and operator machinery.

## 8. Migration plan

1. **Validate the mathematical contracts.** Agree on discrete complexes,
   spaces, compatible basis families, mappings, field actions and constraints.
   Preserve existing public APIs where possible. Record numerical and
   performance baselines before replacing implementations.
2. **Unify reconstruction.** Start with cell-local constant and Lagrange
   reconstruction, then cover splines, Fourier and mixed tensor products.
   Exercise open and periodic directions from the beginning.
3. **Unify Hodge stars and mass operators.** Implement the strong Hodge and
   FEEC Gram actions. Compare against the current implementations on
   Cartesian, oblique and mapped grids.
4. **Rebase derived operators.** Express the codifferential, Laplacian,
   interior product, Lie derivative, gradient and divergence through the
   common primitives.
5. **Migrate applications incrementally.** Start with the 2D scalar field,
   followed by TGV, potential flow, elasticity, 2D magnetostatics and finally
   3D magnetostatics. The last case combines a mixed basis, a singular
   cylindrical axis, nonlinear material response and gauge constraints.
6. **Recover and verify optimized execution.** Compare staged, separable,
   assembled and specialized kernels with the generic action. Remove an old
   implementation only after its replacement passes the relevant numerical
   and performance checks.

A useful first milestone is a scalar Laplacian on an open polynomial axis
and a periodic Fourier axis, tested on both affine and non-affine mappings.
This small problem exercises mixed bases, boundary handling, geometry and
the limits of spectral diagonalization before the full inductor migration.

## 9. Verification

Parameterize tests over the admissible combinations of basis family, degree,
geometry, topology and representation. Check mathematical identities before
relying on application regressions.

| Property | Check |
|---|---|
| Complex | $D_{k+1}D_k=0$ |
| Compatible reconstruction | $dI_k=I_{k+1}D_k$ where promised |
| Integral degrees of freedom | $R_k I_k=I$ where applicable |
| Adjoint consistency | $\langle Ax,y\rangle=\langle x,A^*y\rangle$ for the declared pairing |
| Gram symmetry | $M=M^T$ |
| Gram positivity | $x^TMx>0$ for nonzero admissible fields with a positive-definite metric and adequate integration |
| Codifferential | $\langle Du,v\rangle=\langle u,\delta v\rangle$ with the appropriate boundary terms or conditions |
| Laplacian | Agreement with $D\delta+\delta D$ |
| Mixed formulation | Agreement after flux elimination and consistent treatment of the harmonic subspace |
| Lie derivative | Cartan's identity |
| Geometry | Pullback commutes with exterior differentiation |
| Constraints | Incidence preserves the admissible complex |
| Execution | Agreement of direct, staged, assembled and matrix-free actions |

Retain CPU and CUDA coverage, including odd and even periodic sizes, seams,
boundary traces and collapsed cells. Test nonsymmetric strong operators
without assuming FEEC symmetry. Compare physical observables through a
common reconstruction when different formulations use different internal
energy pairings.

The refactoring succeeds when the mathematical definitions are shared,
specializations can be verified against a general implementation, and a new
basis or boundary treatment can be added without editing unrelated operators.
