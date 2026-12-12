<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

# Generalize differential-form reconstruction

Implement [issue #147](https://github.com/blegouix/similie/issues/147) by reconstructing a differential form from a cochain and making the form evaluable at arbitrary coordinates in its support. Generalize reduction so it can act on these forms. Defer the cross-patch interpolator and nonmatching-mesh transfers.

## Reconstruction methods

All three methods must satisfy the same proposed `ReconstructionConcept`.

| Method | Reconstruction |
| --- | --- |
| `CellLocalConstantFormReconstruction` | Recover a constant physical form from the local cochain components and geometric reduction map. Preserve the current pointwise and staged behavior for existing callers. Evaluate the recovered constant within the region associated with the local reconstruction. |
| `LagrangeReconstruction` | Use compatible tensor-product nodal Lagrange and edge bases. For polynomial degree `p`, use degree `p - 1` edge functions in directions that occur in the wedge product and degree `p` nodal functions in the other directions. Implement degree one first. This is cubical Whitney reconstruction and uses the oriented subcell cochains of the containing cell. Add higher degrees through the same interface when the corresponding subcell degrees of freedom are available. |
| `SplineReconstruction` | Use a compatible tensor-product B-spline complex with degree `p` and normalized degree `p - 1` factors. Start with cubic splines on a structured primal patch. Specify the knot grid, the cochain grid, and the boundary conditions together. Recover coefficients from the vertex values and oriented cell integrals, with a coefficient solve where needed. |

## Shared interface and implementation

Define the reconstruction contract around a typed input cochain and an evaluator for the resulting differential form. Make the supported domain and the coordinate convention explicit, including which trace to use when evaluating a discontinuous component on a cell boundary. Keep evaluation callable in Kokkos device code. Allow preparation on an execution space and reuse geometry-dependent weights or factorizations across successive cochains. Keep existing local and staged adapters available for current callers.

In place of implementing the three public reconstruction classes, consider a shared `Reconstruction<BasisFunction>`. A `basis_function` module could provide the three basis policies under a single internal Concept. A policy would describe the form space, its cochain degrees of freedom, and how to prepare coefficients and evaluate a form. This scope matters because a function that evaluates a single basis function cannot describe the difference between a cell-local inverse and a patch-wide spline solve.

Prototype the shared template with the constant-form and degree-one Lagrange cases, then check that the same contract can accommodate spline preparation without imposing spline storage or setup on the local methods. If the shared template mainly forwards three different implementations, use three concrete operators satisfying the public Concept and factor out only the common geometry, reduction, and evaluation code. Review the proposed Concept and module boundary with a maintainer before standardizing the API. Add compile-time conformance checks for all three methods.

## Reduction and validation

- Share the reduction of evaluable forms. Evaluate 0-forms at vertices and integrate higher-degree forms over oriented cells using the geometry pullback and suitable quadrature. Keep the existing local matrix path for the constant-form operator.
- Check the reduction–reconstruction round trip with each method's degrees of freedom. For the compatible Lagrange and spline complexes, check that taking the exterior derivative after reconstruction agrees with reconstructing the coboundary. Include interior points, cell boundaries, and patch boundaries.
- Compare degree-one Lagrange and degree-one splines on the same breakpoints with matching cochain degrees of freedom and boundary treatment. Check that the constant-form adapter reproduces current results on Cartesian and mapped cells.

## 2D scalar-field example

Add `--reconstruction=cell-local-constant-form/lagrange/splines`, and `--reconstruction-order=1/2/...` (asserted only to lagrange or splines) flags to the 2D scalar field example (the three options are available in the single binary). The CFL condition has to be adjusted with the reconstruction method/order.
