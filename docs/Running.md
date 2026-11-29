# Running SimiLie {#Running}
<!--
SPDX-FileCopyrightText: 2024 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
-->

\attention The `similie/AGENTS.md` explains how to build docker image, compile and run, so this is perfectly fine to entirely use SimiLie through an AI agent.

## Dependencies

SimiLie relies on dependencies pre-installed by the user, except for a pinned [DDC](https://github.com/CExA-project/ddc) commit brought by `git submodule`. `cmake` is used as a build system. It is a lightweight header-only library. It can thus be included as a dependency of your project with the `cmake` command-line:

```
add_subdirectory(vendor/similie)
```

By including the header file `similie.hpp` in your code, you get access to:

- [Kokkos](https://github.com/kokkos/kokkos) in the `Kokkos::` namespace, a performance-portable (CPU & GPU) C++ library targeting all major HPC platforms.
- [DDC](https://github.com/CExA-project/ddc) in the `ddc::` namespace, an abstraction layer build upon Kokkos to provide labeling of dimensions of arrays and convenient API to describe discrete scalar fields (+ computation kernels for FFT and splines).
- [SimiLie](https://github.com/blegouix/similie) itself in the `sil::` namespace.

Moreover, parts of SimiLie (and DDC) may relie on [kokkos-kernels](https://github.com/kokkos/kokkos-kernels) and [Ginkgo](https://github.com/ginkgo-project/ginkgo) as backends for linear algebra or optimization problem solver. DDC FFT and splines kernels also require [FFTW](https://www.fftw.org/) and [LAPACKE](https://www.netlib.org/lapack/lapacke.html). I/O are handled by the [Decl'HDF5 plugin of PDI](https://pdi.dev/1.2/Decl_HDF5_plugin.html).

Finally, the `sil::young_tableau` module relies on the [embed](https://en.cppreference.com/w/c/preprocessor/embed) directive from C++26. As is not yet supported in CUDA, by default the `BUILD_YOUNG_TABLEAU` flag is turned `OFF` and this feature (which is quite independant of the rest of the SimiLie library) is not compiled, making SimiLie a C++23 library.

Installing those dependencies is required before being able to use SimiLie.

## Docker environement

We provide a Dockerfile in `similie/docker/similie_env` which brings all the SimiLie dependencies, allowing to compiling and use SimiLie inside this docker image. To build the image:

```
docker build -t similie_env_cpu --build-arg BACKEND=cpu --build-arg BASE_IMAGE=ubuntu:26.04 docker/similie_env
```

For CPU and simply:

```
docker build -t similie_env docker/similie_env
```

For GPU. It is then possible to compile and run things in the container (exposing the GPU requires the [NVIDIA Container Toolkir](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#with-apt-ubuntu-debian) and the `--gpus all` docker flags), but it would require mounting the proper folder, handling permissions etc. which can be tricky. For conveniance, we recommend using `distrobox` which basically does the same under the hood:

```
sudo apt install distrobox
sudo mount --make-shared / && sudo mount --make-shared /tmp 
export DBX_CONTAINER_MANAGER=docker # Maybe put this is some .bashrc
distrobox create --name similie_env --image similie_env:latest
distrobox enter similie_env
```

You are then in a docker container in which you can compile and use SimiLie.

\attention A Spack-based toolchain is provided at [here](https://github.com/blegouix/similie/tree/main/toolchains/v100.spack) but not actively maintained. Do not hesitate to contribute if you are interested in Spack or other cluster package managers.

## Compilation

First, be sure to have a full install of FFTW, LAPACKE, Ginkgo and PDI. Then clone the main branch of the [github repo](https://github.com/blegouix/similie) and populate the other dependencies with:

```
git clone --recurse-submodules git@github.com:blegouix/similie.git
```

Run the `CMake`command:

```
cmake -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Debug -DKokkos_ENABLE_OPENMP=ON -B build -S .
```

for CPU compilation or:

```
cmake -DCMAKE_CXX_COMPILER=$PWD/vendor/ddc/vendor/kokkos/bin/nvcc_wrapper -DCMAKE_BUILD_TYPE=Debug -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_<YOUR_ARCH_NAMECODE>=ON -B similie/build -S similie
```

for Nvidia GPU compilation. `<YOUR_ARCH_NAMECODE>` must be replaced with a hardware-specific namecode that you will find [here](https://kokkos.org/kokkos-core-wiki/keywords.html#architectures).

\important Debug mode is strongly recommended during development because a lot of assertions guarantee the correct usage of library. Running in Release mode without having checked first the proper execution in Debug mode may result to silent bugs. Release mode is of course required at a later stage to get full performance.

You can then edit the configuration with `ccmake .`. Please refer to the documentations of Kokkos and DDC for their respective cmake compilation flags.

Finally compile with the `make` command (with `-j` flag for parallel compilation).

## Usage

Tests chain can be run with:

```
ctest
```

A particular test with:

```
ctest -R NameOfTheTest --verbose
```

And examples are compiled in the `examples/` folder.
