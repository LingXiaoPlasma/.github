<p align="center">
  <img src="https://raw.githubusercontent.com/LingXiaoPlasma/.github/main/assets/logo.svg" alt="LingXiaoPlasma logo" width="160">
</p>

# LingXiaoPlasma

A modular, GPU- and MPI-capable Julia ecosystem for space, astrophysical, and laboratory plasma simulations (**灵鸮 / 凌霄**, *Língxiāo*).

## Ecosystem Architecture

### Foundation & Utilities
| Package | Description |
| :--- | :--- |
| [`LingXiaoBase.jl`](https://github.com/LingXiaoPlasma/LingXiaoBase.jl) | Solver-independent foundation: `CommonSolve` verbs, abstract plasma/grid/unit types, bit masks, SDF geometry, GLL spectral-element basis/mortars, and backend/MPI helpers |
| [`LingXiaoIO.jl`](https://github.com/LingXiaoPlasma/LingXiaoIO.jl) | Unified VTK, JLD2 checkpoint/restart, and AMReX plotfile I/O via weak-dependency extensions |
| [`LingXiaoTest.jl`](https://github.com/LingXiaoPlasma/LingXiaoTest.jl) | Shared test, code-hygiene (`Aqua`/`ExplicitImports`/`JET`), dispersion-relation, and SWMF round-trip utilities |
| [`LingXiaoBenchmarks.jl`](https://github.com/LingXiaoPlasma/LingXiaoBenchmarks.jl) | Cross-model verification and performance benchmark harness |

### Pure-Julia Solvers
| Package | Description |
| :--- | :--- |
| [`LingXiaoLBM.jl`](https://github.com/LingXiaoPlasma/LingXiaoLBM.jl) | 1D–3D compressible hydrodynamics and MHD Lattice-Boltzmann solver across CPU, CUDA, and MPI |
| [`LingXiaoBoltz.jl`](https://github.com/LingXiaoPlasma/LingXiaoBoltz.jl) | Discontinuous Galerkin (DG) Vlasov–Maxwell kinetic plasma solver |

### AMReX-Backed AMR Solvers
Built on block-structured Adaptive Mesh Refinement via [`AMReX.jl`](https://github.com/henry2004y/AMReX.jl):

| Package | Description |
| :--- | :--- |
| [`LingXiaoFluid.jl`](https://github.com/LingXiaoPlasma/LingXiaoFluid.jl) | Multi-level finite-volume MHD and multi-fluid solver |
| [`LingXiaoPIC.jl`](https://github.com/LingXiaoPlasma/LingXiaoPIC.jl) | Hybrid, explicit, and implicit Particle-in-Cell (PIC) solver on AMR grids |
| [`LingXiaoBoltzX.jl`](https://github.com/LingXiaoPlasma/LingXiaoBoltzX.jl) | 1D3V / 2D3V / 3D3V nodal GLL DG hybrid-Vlasov solver |
| [`LingXiaoHermite.jl`](https://github.com/LingXiaoPlasma/LingXiaoHermite.jl) | Asymmetrically-weighted (AW) Hermite–DG Vlasov–Maxwell solver |

### Multi-Solver Coupling
| Package | Description |
| :--- | :--- |
| [`LingXiaoCoupling.jl`](https://github.com/LingXiaoPlasma/LingXiaoCoupling.jl) | Shared-grid `AmrCore` MHD ↔ PIC / BoltzX / Hermite multi-solver coupling |

### Ecosystem Infrastructure
| Repository | Description |
| :--- | :--- |
| [`.github`](https://github.com/LingXiaoPlasma/.github) | Centralized reusable CI, MPI, CUDA GPU, Docs, Downstream, and Roofline workflows |
| [`LingXiaoRegistry`](https://github.com/LingXiaoPlasma/LingXiaoRegistry) | Transitional local Julia registry prior to `General` registration |
