<!--
SPDX-FileCopyrightText: 2024 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# SimiLie: A versatile PDE solving and physics-oriented C++ library for HPC simulation

[![Scalar field hamiltonian.](docs/images/scalar_field_hamiltonian.gif)](docs/similie_talk/imgs/hamiltonian.mp4?raw=true)

![Taylor–Green vortex animation](docs/similie_talk/imgs/tgv/tgv_anim.gif)

Documentation [here](https://blegouix.github.io/similie/). Reference slides [here](https://github.com/blegouix/similie/blob/main/docs/similie_talk/slides.pdf).

SimiLie is a performance-portable (CPU & GPU) C++23 library aiming to extent the capabilities of [Kokkos](https://github.com/kokkos/kokkos) and [DDC](https://github.com/CExA-project/ddc) to offer a complete toolkit able to perform tensor calculus, differential calculus and solving PDE. A key paradigm is the exclusive support of structured meshes to avoid sparse linear algebra and produce mostly-embarrassing parallel code. It should be able to address any multiphysical problem on fixed grid from eventually-relativistic classical field theory (in particular: solid & fluid mechanics, electromagnetism and gravitation)

**Absolute WIP, there is no guarantee for proper working. Only OPENMP and CUDA backends have been tested.**

## AI-operability

Coding agents are extensively used to develop SimiLie. The `AGENTS.md` file provides the procedure to operate and develop with SimiLie, with the instruction to automatically detect the presence of a GPU and use the `similie_env` Dockerfile with `OPENMP` or `CUDA` environment/compilation. Ie.:

```
vibe
run tests
```

Should detect the presence of a GPU, build the corresponding docker image, compile Similie with `g++` or `nvcc` and run the tests.

## Near-horizon roadmap

- Generalize reduction/reconstruction operators to support higher order methods (splines...).
- Generalize domain decomposition to non-trivial cases (interpolation at the interfaces).
- Build an example for NASA Stage 67 case.
- Build demonstrators for turbomachinery and tokamak/stellerator.

## Long-term roadmap

- Build cases for geometrodynamics.
- Improve the physics module to properly formalize any kind of *classical* gauge theories.
- Support quantum physics.

## Contact

Send an email to baptistelegouix@gmail.com

## References

- Desbrun, M., Kanso, E., Tong, Y. (2008). [Discrete Differential Forms for Computational Modeling](https://link.springer.com/chapter/10.1007/978-3-7643-8621-4_16). In: Bobenko, A.I., Sullivan, J.M., Schröder, P., Ziegler, G.M. (eds) Discrete Differential Geometry. Oberwolfach Seminars, vol 38. Birkhäuser Basel.
- [Finite element exterior calculus](https://doi.org/10.1137/1.9781611975543). Douglas N. Arnold. CBMS-NSF Regional Conference Series in Applied Mathematics. SIAM 2018.
- [Gravitation](https://ui.adsabs.harvard.edu/abs/1973grav.book.....M/abstract). By C.W. Misner, K.S. Thorne and J.A. Wheeler. ISBN 0-7167-0334-3, ISBN 0-7167-0344-0 (pbk). San Francisco: W.H. Freeman and Company, 1973
- Celada, M., González, D., & Montesinos, M. (2016). [BF gravity](https://arxiv.org/abs/1610.02020). Classical and Quantum Gravity, 33(21), 213001.
- [Group Theory, Birdtracks, Lie’s, and Exceptional Groups](https://birdtracks.eu/), Predrag Cvitanović, Princeton University Press July 2008.
