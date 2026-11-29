# ONELAB wrench elasticity {#onelab_elasticity_example}
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

The [wrench example](https://github.com/blegouix/similie/tree/main/examples/onelab_elasticity)
uses Gmsh and the \ref onelab_interface "ONELAB interface" to solve a
two-dimensional linear elasticity problem. SimiLie computes the displacement
under load and derives strain and stress using the
\ref physics_module "physics module". Von Mises stress summarizes the local
stress in a single scalar for visualization.

\image html onelab_wrench.png "Displacement and von Mises stress in the wrench."

Build with `SIMILIE_BUILD_ONELAB_INTERFACE=ON`. From a build directory directly
inside the repository, run:

```sh
SIMILIE_ONELAB_BUILD_DIR="$PWD" \
  ../examples/onelab_elasticity/run_similie_onelab.sh --assembled-matrix
```

Open `similie_elasticity_inputs.pos` in Gmsh to inspect the exported fields.
Use `--solver=getdp` to select the reference solver.
