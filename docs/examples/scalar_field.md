# 2D scalar field {#scalar_field_example}
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

The [scalar field example](https://github.com/blegouix/similie/blob/main/examples/2d_scalar_field.cpp)
evolves two initial wave packets using a Klein–Gordon Hamiltonian with a
nonlinear power coupling. The \ref physics_module "physics module" supplies
the Hamiltonian derivatives. The example uses the spatial gradient and
divergence from discrete exterior calculus to advance the field and its
temporal moment with a midpoint method. The movie shows the Hamiltonian
density during the interaction.

\htmlonly
<video controls playsinline preload="none" width="900" style="max-width: 100%;">
  <source src="https://media.githubusercontent.com/media/blegouix/similie/refs/heads/main/docs/similie_talk/imgs/hamiltonian.mp4" type="video/mp4">
</video>
\endhtmlonly

[Open the full-resolution scalar field Hamiltonian movie (MP4)](https://media.githubusercontent.com/media/blegouix/similie/refs/heads/main/docs/similie_talk/imgs/hamiltonian.mp4).

From a configured build directory:

```sh
cmake --build . --target 2d_scalar_field
./examples/2d_scalar_field
```

Use a Release build for a CPU run. Open the time series in ParaView using
`2d_scalar_field.xmf` with `2d_scalar_field.h5` in the same directory.
