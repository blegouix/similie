# ONELAB inductor {#onelab_inductor_example}
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

The [inductor example](https://github.com/blegouix/similie/tree/main/examples/onelab_inductor)
uses Gmsh and the \ref onelab_interface "ONELAB interface" to solve a magnetostatic
problem in two or three dimensions. The coil current generates a magnetic field.
The solver uses a magnetic vector potential to compute the magnetic induction
and reports the inductance. The \ref physics_module "physics module" describes
the linear and nonlinear material laws.

\image html inductor.png "Left to right: 2D permeability, 2D magnetic vector potential, and 3D magnetic induction magnitude."

Build with `SIMILIE_BUILD_ONELAB_INTERFACE=ON`. From a build directory directly
inside the repository, run the two-dimensional linear case:

```sh
SIMILIE_ONELAB_BUILD_DIR="$PWD" \
  ../examples/onelab_inductor/run_similie_onelab.sh --dim=2 --linear --assembled-matrix
```

The script writes Gmsh results and exports `inductor.xmf` and `inductor.h5`
for ParaView. Use `--solver=getdp` to select the reference solver.
