# 2D vector Laplacian {#vector_laplacian_example}
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

The [vector Laplacian example](https://github.com/blegouix/similie/blob/main/examples/2d_vector_laplacian.cpp)
starts with a tangential field whose formula changes at a circle of radius 2.
It reduces the analytic one-form to edge cochains, applies the
\ref exterior_module "discrete exterior calculus Laplacian", and reconstructs
the resulting field for visualization. The Laplacian magnitude changes abruptly
at the circle.

\image html 2d_vector_laplacian.png "Vector Laplacian magnitude on the grid, with a line cut through the Laplacian and potential magnitudes."

From a configured build directory:

```sh
cmake --build . --target 2d_vector_laplacian
./examples/2d_vector_laplacian
```

Open `2d_vector_laplacian.xmf` in ParaView with `2d_vector_laplacian.h5` in the same directory.
