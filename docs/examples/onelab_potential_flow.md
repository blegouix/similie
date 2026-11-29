# ONELAB potential flow {#onelab_potential_flow_example}
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

The [potential flow example](https://github.com/blegouix/similie/tree/main/examples/onelab_potential_flow)
uses mapped quadrilateral patches around a cylinder or NACA airfoil. Gmsh
supplies a complete annular quad mesh with physical tags for the body, upstream
and downstream outer boundaries, and wake cut. The ONELAB client checks mesh
connectivity and groups ring columns into patches whenever the material region,
outer boundary law or wake relation changes. A nonconforming mesh or missing
physical boundary is rejected. The \ref domain_decomposition "domain decomposition module"
describes the patch graph, sampling rules and matrix assembly.

\image html airfoil.png "ONELAB potential flow around a NACA airfoil, with velocity streamlines over the pressure difference."

For steady, incompressible, irrotational flow the velocity derives from a
potential, and continuity gives

\f[ \mathbf v = \nabla\phi, \qquad \nabla\cdot(\rho\nabla\phi)=0. \f]

The code obtains velocity components through the free scalar field Hamiltonian
and reconstructs \f$d\phi\f$ with the exterior derivative. The body has zero
normal flux. Upstream potential is zero; downstream potential is prescribed
from the incoming velocity and air-box size. The wake cut carries a potential
jump corresponding to circulation. The mapped quad geometry enters the Hodge
flux and the conversion from logical differences to Cartesian velocity.

The solver assembles one matrix and two right-hand sides: a base solve with no
cut jump and a unit-jump response. Linearity then gives

\f[ \phi = \phi_0 + \Gamma\phi_1. \f]

The oriented wake relation is \f$\phi_A-\phi_B=-\Gamma\f$ for the connection
from the preceding patch's upper face to the cut patch's lower face. For an
imposed circulation, \f$\Gamma\f$ is the signed input. For the cylinder it is
chosen to match the requested mass flow through the cut. For the airfoil it is
chosen so the reconstructed velocity satisfies a Kutta condition near the
trailing edge. The example exports potential, velocity, and the Bernoulli
pressure difference from stagnation pressure, \f$-\rho|\mathbf v|^2/2\f$,
as Gmsh `.pos` views. Its
diagnostics include circulation, mass flow, lift from the Kutta–Joukowski
relation \f$L=-\rho V\Gamma\f$, and maximum speed. The example uses the
default constant density of 1.225 kg/m³.

The example's `potential_flow.silpro` names the ONELAB model inputs and solver
settings. The Gmsh model exposes these controls:

| Parameter | Meaning |
| --- | --- |
| `Model/Object` | `0` for cylinder, `1` for airfoil |
| `Model/V` | Incoming speed in km/h |
| `Model/Air box size [m]` | Length of the surrounding flow box in meters |
| `Model/Angle of attack [deg]` | Airfoil incidence in degrees |
| `Model/Impose circulation` | `1` to use `Model/Circ`; `0` to infer circulation |
| `Model/Circ` | Circulation control in m²/s; the client sets \f$\Gamma=-\mathrm{Model/Circ}\f$ |
| `Model/Dmdt` | Requested cylinder cut mass flow in kg/s when circulation is inferred |

From a configured build directory, set `SIMILIE_ONELAB_BUILD_DIR` to
that directory and invoke `examples/onelab_potential_flow/run_similie_onelab.sh`.
The potential flow adapter uses an assembled matrix. The script accepts Gmsh
`-setnumber` arguments, `--assembled-matrix`, and `--solver=getdp` for the reference solve. Put
`SIMILIE_ONELAB_MESH_FILE` in a writable output directory; the script writes
`similie_potential_flow.pos` beside it. The checks in `check_reference.py` and
`check_fields.py` compare diagnostics and exported fields with GetDP.

For a cylinder with imposed circulation, the following commands keep the
mesh, solver logs and views in the build directory. Run them inside the chosen
SimiLie Docker environment, after configuration and compilation:

```sh
cd /path/to/similie/agent_build_cpu
SIMILIE_ONELAB_BUILD_DIR="$PWD" \
  ../examples/onelab_potential_flow/run_similie_onelab.sh \
  --assembled-matrix -setnumber "Model/Object" 0 \
  -setnumber "Model/Impose circulation" 1
```
