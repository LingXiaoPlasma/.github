# LingXiaoPlasma Cross-Solver GPU Support Matrix & Roofline Baselines

This document is the suite-wide reference for NVIDIA CUDA GPU execution, precision modes, multi-GPU MPI support, and RTX 5070 roofline baselines across the **LingXiaoPlasma** ecosystem.

---

## 1. Architecture & Zero-CPU-Regression Contract

- **No `CUDA` dependency in any `Project.toml`:** GPU kernels live strictly in weak-dependency package extensions (`[weakdeps] KernelAbstractions, Adapt, Atomix` + `ext/*KAExt.jl` and `ext/*CUDAExt.jl`). Default CPU installs incur zero CUDA precompile or TTFX overhead (`<= +0.20 s` budget enforced per phase).
- **Zero scalar indexing:** All GPU kernels, reductions, and multi-rank exchanges run under `CUDA.allowscalar(false)` (`LingXiaoTest` + `GPUArraysCore.allowscalar(false)`).
- **CUDA 13.2 & Custom `jlamrex` Builds (`jlamrex_jll` / `Preferences.jl`):** On supported `x86_64-linux-gnu` systems with CUDA 13.2, `AMReX.jl` automatically uses the prebuilt CUDA 13.2 `jlamrex_jll` artifact (or CPU elsewhere). For custom CUDA architectures, `Float32` precision, or system MPI, switch cleanly in an external overlay environment without modifying repository files or writing `LocalPreferences.toml` inside package checkouts:
  ```julia
  using AMReX
  AMReX.set_jlamrex_lib!("/opt/jlamrex-sp/lib/libjlamrex.so") # restart Julia afterwards
  ```
- **Single-stream CUDA synchronization:** `AMReX.with_julia_stream` aligns AMReX operations on `CUDA.stream()` with lazy device synchronization (`AMReX.sync_julia_stream!()`), while `LingXiaoBase.stage_to_host!` and `AMReX.copy_mf_to_host!` isolate host diagnostics/I/O.

---

## 2. Package-by-Package GPU Support Matrix

| Package | GPU Mechanism | Verified Native GPU Capabilities | Host-Staged / CPU-Only Exceptions |
| :--- | :--- | :--- | :--- |
| **`LingXiaoBase.jl`** | `LingXiaoBaseCUDAExt`, `LingXiaoBaseAMReXExt`, `LingXiaoBaseMPIExt` | `device_workspace`, `allocate_backend`, `pinned_buffer`, `stage_to_host!`, `bind_local_gpu!`, `local_comm_rank`, `local_comm_size`, `BatchedMFDescriptor` host staging | Non-CUDA vendor backends (`AMDGPU`/`Metal`/`oneAPI`) fall back to generic `KA` stubs without vendor extensions |
| **`AMReX.jl`** | `jlamrex_jll` CUDA 13.2 / custom `libjlamrex` (`Preferences.jl`) + `AMReXCUDAExt` | `is_gpu_build()`, `is_device_accessible()`, `BatchedMFDescriptor`, `DenseBins`, `with_julia_stream`, `bind_cuda_device!()`, `GenericMPIDistVector` (`Krylov.gmres!` / `LinearAlgebra`), `MLMG`/`MLPoisson`, GPU `Redistribute()`, `Float64`/`Float32` `REAL` & `PARTICLE_REAL` | Default `jlamrex_jll` provides CPU + CUDA 13.2 `Float64`; `Float32` or custom CUDA arch/MPI requires a local `libjlamrex` via `AMReX.set_jlamrex_lib!`; `amrex_gpu_aware_mpi()` requires CUDA-aware MPI transport |
| **`LingXiaoLBM.jl`** | Pure-Julia `KernelAbstractions` + `LingXiaoBaseCUDAExt` (`CUDABackend()`) | 1D/2D/3D Isothermal & Compressible Hydro + MHD (`BGK`, `TRT`, `MRT`, `HRR`, `:vectorial`, `boris_cA`, Dedner GLM, `hall_di`), `Float64` & `Float32`, Bouzidi/magnetosphere obstacles, static `2:1` nested refinement + `repartition = true`, multi-rank MPI (`LingXiaoLBMMPIExt`) | `NestedRefinement` `repartition = true` exchanges and VTK/JLD2 I/O stage transfer slabs through host buffers when `gpu_aware_mpi == false`; `IonosphereCoupler` spherical solve runs on host |
| **`LingXiaoBoltz.jl`** | Pure-Julia `KernelAbstractions` + `LingXiaoBaseCUDAExt` (`CUDABackend()`) | 1D3V/2D3V/3D3V (`P ∈ {2,3,4,5}`, decoupled `Pv`), `:ssprk3`, `:lowstorage_rk2`, `:implicit_midpoint`, `:imex_ark2` (`P <= 4` Jacobi block sweeps), `:lts`, `:boris_strang`, `:poisson_rk2` & `:quasineutral` (device `Krylov.gmres!`), `NeutralBGK`, `IonNeutralSource`, `Dougherty`, open/wall/inflow BCs, obstacles, mixed `F64_F64`/`F32_F64`/`F32_F32`, multi-rank MPI (`dev_send`/`dev_recv`) | `CoulombCollisionOperator` stages via persistent host workspace; `:cgl`/`:inertial` electron closures, `adapt_sparse = true`, and `IonosphereCoupler` remain host-staged |
| **`LingXiaoFluid.jl`** | `LingXiaoFluidKAExt` over `AMReX.BatchedMFDescriptor` | `MhdEq` (`MhdPhysics`, HLLD/Linde/Rusanov, MC3/Minmod, GLM, Hall/resistivity), `FiveMomentEq{2}`, `MultiFluid`, semi-implicit `MLMG` + GPU `MPIDistVector` GMRES, implicit cell-diagonal block-Jacobi, 2-level dynamic AMR (`max_level >= 1`), `SphericalHarmonicField` pre-tabulated `B0`, `Float64` & `Float32` | Non-periodic plotfile/checkpoint VTK/HDF5 I/O and host diagnostics copy `MultiFab`s to pinned host buffers |
| **`LingXiaoBoltzX.jl`** | `LingXiaoBoltzX` KA extensions + `AMReXCUDAExt` | 1D3V/2D3V/3D3V (`P ∈ {2,3,4,5}`, decoupled `Pv`), `PhasePatch` (`CuArray`), CSR per-cell moments/limiters/collisions (`BGK`, `Dougherty`), `:ssprk3`, `:lowstorage_rk2`, `:implicit_midpoint`, `:imex_ark2`, `:lts`, `:boris_strang`, `:poisson_rk2`/`MLPoisson`, `:quasineutral`, 2-level AMR mortars, obstacles, multi-species, `Float64` & `Float32`/`F32_AMReX32`, multi-rank MPI (`amrex_gpu_aware_mpi()` direct or host-staged) | `CoulombCollisionOperator` & `adapt_sparse = true` remain host-staged on some paths; plotfiles/checkpoints stage through AMReX host helpers |
| **`LingXiaoPIC.jl`** | `LingXiaoPIC` KA extensions + `AMReX` `DenseBins` / `BatchedMFDescriptor` | Explicit PIC, Hybrid PIC (Electron Pressure Eq., Faraday/Ohm), Implicit ECsim (`DenseBins` 243-comp mass matrix, `MPIDistVector` `Krylov.gmres!` + `PRECOND_BILU`/block-Jacobi/`MLMG` `div(E)` cleaning), CPML, Boris pushers over `DeviceSoATileViews`, 2-level AMR + `Redistribute()`, reactions & split/merge (`Random123` / prefix-scan), `Float64` & `Float32` | Plotfiles, particle checkpoints, and host diagnostic reductions copy tiles/fields to pinned host memory |
| **`LingXiaoHermite.jl`** | `LingXiaoHermiteKAExt` + `AMReXCUDAExt` | 1D3V/2D3V/3D3V dense & `SparseModeTable` (`CSR` fibers), `ssprk3` / `bs32` / `rkf45` / `imex_ars222` (node-local implicit solves on GPU), Maxwell DG + GLM, `KoshkarovCubicCollisions`, 2-level `HermiteAMRHierarchy` (handles empty-patch ranks on refined levels), `Float64` & `Float32`/`F32_AMReX32`, multi-rank MPI | Plotfiles/checkpoints and host-side spectral diagnostics stage `MultiFab` and `SpeciesState` data to host |
| **`LingXiaoCoupling.jl`** | `LingXiaoCouplingKAExt` (+ `BoltzX`/`Hermite` weakdeps) | Shared-`AmrCore` 2-way GPU-to-GPU state transfer and kinetic region masking for `CoupledMhdPicSimulation` (Hybrid PIC), `CoupledMhdImplicitPicSimulation`, `CoupledMhdExplicitPicSimulation`, `CoupledMhdBoltzXSimulation`, `CoupledMhdHermiteSimulation`, dynamic regions, `Float64` & `Float32` | `CoupledIonosphereManager` ionospheric potential solve (`IonosphereElectrodynamics.jl`) runs on host and stages 2D shell boundary values |

---

## 3. Precision & Multi-GPU MPI Matrix

### Precision Modes Verified on RTX 5070
- **Pure-Julia (`Float64` & `Float32`):**
  - `LingXiaoLBM`: parameterized by `FT` (`Float64`, `Float32`). Parity verified against CPU (`rtol = 1e-12` / `1e-5`).
  - `LingXiaoBoltz`: independent `FT` (VDF) and `FTF` (fields) yielding `F64_F64`, mixed `F32_F64`, and full `F32_F32`.
- **AMReX-Backed (`Float64`, Mixed `Float32`/`Float64`, Full `Float32`):**
  - `LingXiaoFluid` & `LingXiaoPIC`: inherit `AMReX.AMREX_REAL_TYPE` and `AMReX.AMREX_PARTICLE_REAL_TYPE` detected from the active `libjlamrex` library (`jlamrex_jll` or `AMReX.set_jlamrex_lib!`).
  - `LingXiaoBoltzX` & `LingXiaoHermite`: parameterize kinetic distribution arrays independently on `FT`, verified in full `Float64`, mixed `FT = Float32` on `Float64` AMReX, and full `F32_AMReX32` (`FT = Float32` on `Float32` AMReX).

### Multi-GPU MPI Support (`Phase 5B`)
- **Node-local device binding:**
  - Pure-Julia solvers: `bind_local_gpu!(comm)` uses `local_comm_rank(comm)` via `MPI.COMM_TYPE_SHARED` modulo `CUDA.ndevices()` (or launcher env vars when `comm === nothing`).
  - AMReX solvers: `AMReX.amrex_init` calls `AMReX.bind_cuda_device!()`, and `AMReXCUDAExt` synchronizes `CUDA.device!` to `AMReX.amrex_gpu_device_id()` before batched descriptor and stream operations.
- **Multi-rank parity verified at `n = 1, 2, 4` ranks (`CUDA.allowscalar(false)`):**
  - Pure-Julia (`LingXiaoBase`, `LingXiaoLBM` Hydro + Comp MHD + `NestedRefinementConfig(..., repartition = true)`, `LingXiaoBoltz` 2D3V/3D3V `Float64`/`Float32`): `42 / 42` assertions pass on all ranks (`n = 2` and `n = 4`).
  - AMReX-backed (`AMReX`, `LingXiaoFluid` 2-level AMR, `LingXiaoBoltzX` 2D/3D, `LingXiaoHermite` 2-level `HermiteAMRHierarchy`, `LingXiaoPIC` Explicit/Hybrid/Implicit, `LingXiaoCoupling`): `77 / 77` runtime + parity assertions pass against 1-rank GPU references on `n = 2` and `n = 4`.
- **CUDA-aware MPI transport caveat:** `gpu_aware_mpi` / `amrex_init(; use_gpu_aware_mpi = true)` plumbing and strict `ArgumentError` rejection when `mpi_has_cuda(comm) == false` are implemented and tested. Because the local verification workstation has a single RTX 5070 and non-CUDA-aware MPI (`MPI.has_cuda() == false`, OpenMPI `opal_built_with_cuda_support=false`), multi-rank GPU+MPI parity tests ran oversubscribed with host staging; live RDMA GPU-to-GPU transfers under `gpu_aware_mpi = true` require a multi-GPU node with CUDA-aware MPI.

---

## 4. RTX 5070 Roofline Baselines & Algorithmic Traffic Definitions

Measured via `benchmarks/gpu_roofline.jl` on **NVIDIA GeForce RTX 5070** (`12 GB` GDDR7, **672.0 GB/s** nominal peak DRAM bandwidth, `CUDA.allowscalar(false)`, `Julia 1.13.4`).

> **Memory reporting note:** `VRAM Δ (MB)` measures the delta in `CUDA.used_memory()` (`CUDA.jl` allocations such as `CuArray` VDF/LBM pools and descriptors). AMReX `MultiFab` and `ParticleContainer` allocations live inside AMReX's preallocated CUDA Arena (`2048 MB` initial reservation; peak used **`1111 MB`** in DP `Float64` vs **`568 MB`** in SP `Float32`, `-48.9%`; Pinned Arena peak used **`310 MB`** DP vs **`155 MB`** SP).

### Algorithmic Lower-Bound DRAM Traffic Definitions (`min_bytes_per_unit`)
- `LingXiaoLBM` (`Hydro HRR`, `D3Q19`): `2 * 19 * sizeof(FT)` B/LU (pull read + push write of 19 populations).
- `LingXiaoLBM` (`Comp MHD`, `D3Q27`+`D3Q7`+GLM): `2 * (27 + 27 + 4*7) * sizeof(FT) = 164 * sizeof(FT)` B/LU.
- `LingXiaoBoltz` / `LingXiaoBoltzX` (`lowstorage_rk2`): `6 * sizeof(FT_VDF)` B/DOF/step (3 state reads/writes in 2-register RK2).
- `LingXiaoHermite` (`ssprk3` / `imex_ars222`): `9 * sizeof(FT)` (`ssprk3`) or `8 * sizeof(FT)` (`imex_ars222`) B/DOF/step.
- `LingXiaoFluid` (`MHD` 8 vars / `FiveMomentEq{2}` 18 vars): `5 * NV * sizeof(AMREX_REAL)` B/cell/step (conservative read/write + RK2 stages).
- `LingXiaoPIC` (`Explicit` / `Hybrid` / `Implicit ECsim`): `13 * sizeof(AMREX_PARTICLE_REAL)` B/particle/step (`x,y,z,vx,vy,vz,w` read + `x,y,z,vx,vy,vz` write).
- `LingXiaoCoupling`: heterogeneous multi-solver + subcycled grids/particles; reports `ms/step` and kinetic `Mparticles/s` or `MDOF/s` (marked `—` for `% Peak BW`).

### Measured Results (`benchmarks/baselines/rtx5070_baseline.toml`)

- **GPU:** `NVIDIA GeForce RTX 5070` (Peak DRAM BW: `672.0 GB/s`)
- **Timestamp (UTC):** `2026-12-03T03:12:41.039`
- **Julia:** `1.13.4`

| Solver | Benchmark | Precision | ms/step | Throughput | Eff. DRAM BW | % Peak BW | VRAM Δ (MB) | DP/SP Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LingXiaoLBM` | `lbm_comp_mhd_64` | `Float64` | 7.9295 | 33.059 MLUPS | 43.37 GB/s | 6.45% | 337.8 | 1.00x |
| `LingXiaoLBM` | `lbm_comp_mhd_64` | `Float32` | 1.4942 | 175.437 MLUPS | 115.09 GB/s | 17.13% | 168.9 | 5.31x |
| `LingXiaoLBM` | `lbm_hydro_hrr_128` | `Float64` | 16.9368 | 123.823 MLUPS | 37.64 GB/s | 5.60% | 871.6 | 1.00x |
| `LingXiaoLBM` | `lbm_hydro_hrr_128` | `Float32` | 2.0950 | 1001.034 MLUPS | 152.16 GB/s | 22.64% | 435.8 | 8.08x |
| `LingXiaoLBM` | `lbm_hydro_hrr_64` | `Float64` | 2.2586 | 116.065 MLUPS | 35.28 GB/s | 5.25% | 114.1 | 1.00x |
| `LingXiaoLBM` | `lbm_hydro_hrr_64` | `Float32` | 0.3109 | 843.216 MLUPS | 128.17 GB/s | 19.07% | 57.0 | 7.26x |
| `LingXiaoBoltz` | `boltz_2d3v_p3` | `F64_F64` | 15.7795 | 851.542 MDOF/s | 40.87 GB/s | 6.08% | 208.9 | 1.00x |
| `LingXiaoBoltz` | `boltz_2d3v_p3` | `F32_F32` | 6.2504 | 2149.761 MDOF/s | 51.59 GB/s | 7.68% | 106.0 | 2.52x |
| `LingXiaoBoltz` | `boltz_2d3v_p3` | `F32_F64` | 8.6592 | 1551.752 MDOF/s | 37.24 GB/s | 5.54% | 106.4 | 1.82x |
| `LingXiaoFluid` | `fluid_5mom_64_rusanov` | `Float64` | 10.3287 | 25.380 Mcells/s | 18.27 GB/s | 2.72% | 0.0 | 1.00x |
| `LingXiaoFluid` | `fluid_5mom_64_rusanov` | `Float32` | 4.5356 | 57.797 Mcells/s | 20.81 GB/s | 3.10% | 0.0 | 2.28x |
| `LingXiaoFluid` | `fluid_mhd_128_hlld` | `Float64` | 42.0720 | 49.847 Mcells/s | 15.95 GB/s | 2.37% | 0.1 | 1.00x |
| `LingXiaoFluid` | `fluid_mhd_128_hlld` | `Float32` | 5.4951 | 381.637 Mcells/s | 61.06 GB/s | 9.09% | 0.1 | 7.66x |
| `LingXiaoFluid` | `fluid_mhd_64_hlld` | `Float64` | 5.6339 | 46.530 Mcells/s | 14.89 GB/s | 2.22% | 0.0 | 1.00x |
| `LingXiaoFluid` | `fluid_mhd_64_hlld` | `Float32` | 0.7828 | 334.889 Mcells/s | 53.58 GB/s | 7.97% | 0.0 | 7.20x |
| `LingXiaoBoltzX` | `boltzx_2d3v_p3` | `Float64` | 32.5867 | 412.344 MDOF/s | 19.79 GB/s | 2.95% | 226.1 | 1.00x |
| `LingXiaoBoltzX` | `boltzx_2d3v_p3` | `F32_AMReX32` | 29.9613 | 448.477 MDOF/s | 10.76 GB/s | 1.60% | 115.1 | 1.09x |
| `LingXiaoBoltzX` | `boltzx_2d3v_p3` | `Float32` | 26.8326 | 500.769 MDOF/s | 12.02 GB/s | 1.79% | 117.2 | 1.21x |
| `LingXiaoHermite` | `hermite_2d3v_imex` | `Float64` | 111.1343 | 10.615 MDOF/s | 0.68 GB/s | 0.10% | 40.6 | 1.00x |
| `LingXiaoHermite` | `hermite_2d3v_imex` | `F32_AMReX32` | 113.7665 | 10.369 MDOF/s | 0.33 GB/s | 0.05% | 20.3 | 0.98x |
| `LingXiaoHermite` | `hermite_2d3v_imex` | `Float32` | 113.1562 | 10.425 MDOF/s | 0.33 GB/s | 0.05% | 20.3 | 0.98x |
| `LingXiaoHermite` | `hermite_2d3v_ssprk3` | `Float64` | 6.7893 | 173.751 MDOF/s | 12.51 GB/s | 1.86% | 40.6 | 1.00x |
| `LingXiaoHermite` | `hermite_2d3v_ssprk3` | `F32_AMReX32` | 5.4553 | 216.237 MDOF/s | 7.78 GB/s | 1.16% | 20.3 | 1.24x |
| `LingXiaoHermite` | `hermite_2d3v_ssprk3` | `Float32` | 5.9187 | 199.310 MDOF/s | 7.18 GB/s | 1.07% | 20.3 | 1.15x |
| `LingXiaoPIC` | `pic_explicit_128` | `Float64` | 17.3339 | 30.246 Mparticles/s | 3.15 GB/s | 0.47% | 0.0 | 1.00x |
| `LingXiaoPIC` | `pic_explicit_128` | `Float32` | 17.7684 | 29.507 Mparticles/s | 1.53 GB/s | 0.23% | 0.0 | 0.98x |
| `LingXiaoPIC` | `pic_explicit_64` | `Float64` | 7.9561 | 16.474 Mparticles/s | 1.71 GB/s | 0.25% | 1.1 | 1.00x |
| `LingXiaoPIC` | `pic_explicit_64` | `Float32` | 8.8464 | 14.816 Mparticles/s | 0.77 GB/s | 0.11% | 1.1 | 0.90x |
| `LingXiaoPIC` | `pic_hybrid_128` | `Float64` | 10.8058 | 24.260 Mparticles/s | 2.52 GB/s | 0.38% | 0.0 | 1.00x |
| `LingXiaoPIC` | `pic_hybrid_128` | `Float32` | 10.4742 | 25.028 Mparticles/s | 1.30 GB/s | 0.19% | 0.0 | 1.03x |
| `LingXiaoPIC` | `pic_hybrid_64` | `Float64` | 6.8886 | 9.514 Mparticles/s | 0.99 GB/s | 0.15% | — | 1.00x |
| `LingXiaoPIC` | `pic_hybrid_64` | `Float32` | 6.7247 | 9.746 Mparticles/s | 0.51 GB/s | 0.08% | — | 1.02x |
| `LingXiaoPIC` | `pic_implicit_ecsim_64` | `Float64` | 68.4277 | 1.915 Mparticles/s | 0.20 GB/s | 0.03% | — | 1.00x |
| `LingXiaoPIC` | `pic_implicit_ecsim_64` | `Float32` | 51.6113 | 2.540 Mparticles/s | 0.13 GB/s | 0.02% | — | 1.33x |
| `LingXiaoCoupling` | `coupling_mhd_boltzx` | `Float64` | 43.5712 | 40.611 MDOF/s | — | — | 45.7 | 1.00x |
| `LingXiaoCoupling` | `coupling_mhd_boltzx` | `Float32` | 38.5358 | 45.918 MDOF/s | — | — | 23.8 | 1.13x |
| `LingXiaoCoupling` | `coupling_mhd_hermite` | `Float64` | 13.2010 | 19.858 MDOF/s | — | — | 12.5 | 1.00x |
| `LingXiaoCoupling` | `coupling_mhd_hermite` | `Float32` | 12.3481 | 21.229 MDOF/s | — | — | 6.3 | 1.07x |
| `LingXiaoCoupling` | `coupling_mhd_hybrid_pic` | `Float64` | 27.5165 | 19.054 Mparticles/s | — | — | 4.3 | 1.00x |
| `LingXiaoCoupling` | `coupling_mhd_hybrid_pic` | `Float32` | 28.8216 | 18.191 Mparticles/s | — | — | 4.3 | 0.95x |
| `LingXiaoCoupling` | `coupling_mhd_implicit_pic` | `Float64` | 135.1565 | 1.091 Mparticles/s | — | — | 0.0 | 1.00x |
| `LingXiaoCoupling` | `coupling_mhd_implicit_pic` | `Float32` | 135.3232 | 1.090 Mparticles/s | — | — | 0.0 | 1.00x |

---

## 5. Reproduction & Nightly Tracking Commands

```bash
# 1. Pure-Julia solvers
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=/path/to/julia_gpu_env \
  benchmarks/gpu_roofline.jl --mode=julia --toml-out=roofline_julia.toml

# 2. AMReX Double-Precision (Float64) & Single-Precision (Float32) overlays
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=/path/to/amrex_dp_env \
  benchmarks/gpu_roofline.jl --mode=amrex --toml-out=roofline_amrex_dp.toml

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=/path/to/amrex_sp_env \
  benchmarks/gpu_roofline.jl --mode=amrex --toml-out=roofline_amrex_sp.toml

# 3. Merge, emit JSON/Markdown, and check against RTX 5070 baseline
julia benchmarks/gpu_roofline.jl --mode=merge \
  --merge-in=roofline_julia.toml,roofline_amrex_dp.toml,roofline_amrex_sp.toml \
  --baseline=benchmarks/baselines/rtx5070_baseline.toml \
  --max-regression=0.15 \
  --toml-out=roofline.toml --json-out=roofline.json --md-out=roofline.md
```

Automated nightly tracking runs via `.github/workflows/gpu-roofline.yml` (`cron: '0 7 * * *'`), posting the merged Markdown summary into `$GITHUB_STEP_SUMMARY` and archiving `.toml`/`.json`/`.md` artifacts for 90 days.
