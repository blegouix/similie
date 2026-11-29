# 2D scalar Laplacian {#scalar_laplacian_example}
<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
// AI-GENERATED
-->

\important This documentation is fully AI-generated.

The [scalar Laplacian example](https://github.com/blegouix/similie/blob/main/examples/2d_laplacian.cpp)
applies the \ref exterior_module "discrete exterior calculus Laplacian" to a
radial potential. The potential is quadratic inside a disk of radius 2 and
logarithmic outside. Its Laplacian is constant inside the disk and zero outside,
so the circular boundary is easy to identify in the result.

\image html 2d_laplacian.png "Scalar Laplacian on the grid, with a line cut through the Laplacian and potential."

From a configured build directory, build and run the example:

```sh
cmake --build . --target 2d_laplacian
./examples/2d_laplacian
```

Open `2d_laplacian.xmf` in ParaView with `2d_laplacian.h5` in the same directory.
