# The basis_function module {#basis_function_module}
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

Suppose we know the electric potential at the vertices of a mesh. Subtracting
the potentials at the ends of an oriented edge gives the integral of the
potential gradient along that edge. How can we recover the gradient at a
point inside the cell?

We could reconstruct the potential and differentiate it. We could also take
the vertex differences first and reconstruct a 1-form from those differences.
A **compatible** choice of basis functions makes both calculations agree.

## Compatibility with the exterior derivative

The \ref exterior_module "exterior module" represents a discrete field by a cochain. For
example, reduction of a 0-form gives vertex values, and reduction of a 1-form
gives oriented edge integrals. The coboundary \f$D_k\f$ combines these
numbers using the orientations of the mesh. Reconstruction \f$R_k\f$ turns
the coefficients of a discrete \f$k\f$-form into a field we can evaluate.

Compatibility means that reconstruction commutes with differentiation,

\f[
    d R_k c = R_{k+1} D_k c .
\f]

The simplest example is an edge of length \f$h\f$ oriented from left to right.
With \f$t=x/h\f$, linear interpolation of the endpoint values gives

\f[
    R_0 u(x) = (1-t)u_0 + t u_1, \qquad
    d R_0 u = (u_1-u_0)\frac{dx}{h}.
\f]

The corresponding edge basis function is \f$dx/h\f$. Its integral over
the edge is one, so multiplying it by the edge coefficient \f$u_1-u_0\f$
gives exactly the same 1-form. Using the same linear interpolation for
both degrees would miss the distinction between a value and an integral.

More generally, let \f$N_i\f$ be the vertex basis functions and
\f$E_i\,dx\f$ the edge basis functions. The relation

\f[
    N'_i = E_{i-1}-E_i
    \quad\Longrightarrow\quad
    d\left(\sum_i u_i N_i\right)
      = \sum_i (u_{i+1}-u_i) E_i\,dx
\f]

explains how the two bases fit together. On an open line the missing end
terms vanish. On a periodic line the indices wrap around the period.
The same identity applies to spline control coefficients, where a vertex
coefficient can differ from the field value at that vertex.

## The four basis families

### Cell-local constant form

The \c Constant evaluator takes the coefficient at the cell's starting
index and keeps it fixed throughout the reference cell. This is useful
when a single representative value per cell suffices. At an interface,
choosing the containing cell selects which trace to evaluate.

A constant is also the edge factor in the linear example above. Holding
the potential itself constant in every cell, however, would give a zero
interior derivative even when the vertex differences are nonzero. The
standalone constant evaluator therefore does not by itself form a compatible
vertex and edge pair. In structured form quadrature the constant selection
uses the lowest-order compatible pair.

### Lagrange polynomials

Lagrange vertex functions interpolate the supplied values at the nodes.
The builder can copy these values directly into the coefficients.
Degree one gives the linear vertex and constant edge functions derived
above. Their tensor products on a cube give the lowest-order cubical
Whitney forms.

Degree two uses three vertices spanning two adjacent cells. Differentiating
the quadratic interpolant gives a linear field determined by the two edge
integrals. If only one cell remains at the end of a patch, SimiLie uses
the degree-one pair there.

### B-splines

B-splines let neighboring cells share smooth basis functions. A degree
\f$p\f$ spline has at most \f$p+1\f$ active vertex functions on a knot
interval. The compatible edge functions have degree \f$p-1\f$ and include
the scaling required by the knot spacing. The structured reconstruction
offers linear and cubic splines.

Local support makes evaluation inexpensive once the control coefficients
are known. Computing those coefficients from samples generally requires
solving an interpolation system. SimiLie uses DDC spline kernels and
Greville points for open spline interpolation. A solver that already
stores control cochains can evaluate the field at quadrature points
directly. The inductor uses this approach.

### Fourier modes

On a periodic line a Fourier mode extends over the whole period. The
builder uses DDC's FFT and accounts for whether the input consists of
vertex values or edge integrals. For a mode \f$e^{i\kappa x}\f$, integrating
from \f$x_j\f$ to \f$x_j+h\f$ gives

\f[
    h\,e^{i\kappa(x_j+h/2)}
    \operatorname{sinc}(\kappa h/2), \qquad
    \operatorname{sinc}(s)=\frac{\sin s}{s},\quad
    \operatorname{sinc}(0)=1 .
\f]

The half-step phase and the sinc factor explain why an FFT of edge
integrals needs a correction. With that correction, differencing the
vertex samples and reconstructing the result recovers the derivative
of the mode. On an even grid the real Nyquist cosine at the vertices
pairs with a sine on the edges.

The Fourier grid must be uniform in the **logical coordinate**. A mapping
can still bend or stretch the physical cells. Each periodic sample occurs
once in the transform, even when the mesh stores a duplicate endpoint.

## Mixing bases on a mapped mesh

A tensor product lets us choose a family independently along each logical
axis. The component of a form determines which factor to use along each
axis. For example, the coefficient of \f$dx\wedge dz\f$ uses the product

\f[
    E_i^x(x)\,N_j^y(y)\,E_k^z(z).
\f]

The two edge factors correspond to the directions spanned by the face.
The remaining direction uses a vertex factor. Applying the one-dimensional
identity along each axis gives compatibility in several dimensions.

The 3D inductor illustrates this with a periodic angular coordinate and
two open coordinates. The following selection uses cubic splines in the
radial and axial directions and Fourier modes around the winding.

\code{.cpp}
using sil::basis_function::Reconstruction;
sil::basis_function::TensorProductBasis<3> const basis({
        Reconstruction::Spline3,
        Reconstruction::Spline3,
        Reconstruction::Fourier});
\endcode

In ONELAB, set the global reconstruction to cubic splines and leave the
radial and axial controls on “Use global reconstruction”. The inductor
selects compatible Fourier in theta by default.

\c FormQuadrature3D prepares the one-dimensional weights at the Gauss
points. For Fourier it uses DDC's FFT and inverse FFT to compute the
response to a single unit coefficient at each quadrature offset. Cyclic
shifts give every other column. The solver reuses these global weights
during iterations. \c StructuredFormReconstruction combines the factors
and maps the resulting form into physical space for the material law.

The strong formulation projects the response onto the resolved Fourier
modes before integrating on the staggered dual grid. FEEC uses the
quadrature-weighted adjoint of reconstruction to test the response.
Both paths keep the coboundary on cochains.

## Builders, evaluators and adjoints

The classes in \c sil::basis_function separate two operations.

- A builder computes coefficients from input samples. For example,
  \c SplineBuilder performs the interpolation solve.
- An evaluator takes a point and the coefficients and returns a field
  value. One set of coefficients can serve many evaluation points.

The one-dimensional interfaces are checked by \c BasisFunctionBuilderConcept
and \c BasisFunctionEvaluatorConcept. Their multidimensional counterparts
are \c BasisFunctionBuilderNDConcept and \c BasisFunctionEvaluatorNDConcept.
Dimension counts interpolation axes. A batch of independent lines still
uses the one-dimensional interface.

Each interface provides an \c adjoint() operation. The evaluator's adjoint
adds a point's contribution to the coefficient duals. Initialize the
destination to zero before the first point and supply any quadrature
weights when accumulating contributions. The builder's adjoint then
maps coefficient duals back to sample duals, overwriting its destination.
This reverse order follows from taking the adjoint of the composed
builder and evaluator.
