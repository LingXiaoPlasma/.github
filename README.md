# LingXiaoPlasma/.github

<img align="right" src="assets/logo.svg" alt="LingXiaoPlasma logo" width="110">

Centralized reusable GitHub Actions workflows, organization branding assets, and templates for the **LingXiaoPlasma** (**灵鸮 / 凌霄**, *Língxiāo*) organization (`LingXiaoBase.jl`, `LingXiaoIO.jl`, `LingXiaoTest.jl`, `LingXiaoCoupling.jl`, `LingXiaoBenchmarks.jl`, and the 6 plasma solver packages, alongside ecosystem dependencies such as `AMReX.jl`, `Exosphere.jl`, and `IonosphereElectrodynamics.jl`).

## Branding Assets

- [`assets/logo.svg`](assets/logo.svg) — Canonical transparent vector logo (Aurora Borealis palette: `#1E2A5E`, `#22D3EE`, `#34D399`).
- [`assets/logo.png`](assets/logo.png) — `512×512` transparent PNG export.
- [`assets/logo-avatar.png`](assets/logo-avatar.png) — `512×512` PNG on a solid white background for the GitHub organization avatar.

## Reusable Workflows

- `ci-julia.yml` — Parameterized Julia unit test, `Runic.jl` format check, advisory `JET.jl`, optional `JLArrays` GPU-emulation check (`run-gpu-emulation`), and `LingXiaoRegistry` resolution workflow.
- `ci-mpi.yml` — Multi-rank MPI test runner supporting both `OpenMPI` (`MPIPreferences.use_system_binary()`) and `MPICH_jll` (`jlamrex_jll` / `MPIPreferences`) at 1, 2, and 4 ranks.
- `ci-gpu.yml` — Self-hosted NVIDIA CUDA GPU test runner using throwaway overlay environments (keeping repository `Project.toml` CUDA-free), supporting single-GPU and multi-GPU MPI, `jlamrex_jll` CUDA 13.2 or custom `AMReX.set_jlamrex_lib!`, and `--oversubscribe`.
- `gpu-roofline.yml` — Nightly & on-demand NVIDIA CUDA GPU roofline tracker across all 7 solver/coupling packages (`MLUPS`, `Mcells/s`, `MDOF/s`, `Mparticles/s`, `% peak DRAM BW`, `DP/SP` speedup), comparing against [`benchmarks/baselines/rtx5070_baseline.toml`](benchmarks/baselines/rtx5070_baseline.toml) and archiving `.toml`/`.json`/`.md` artifacts.
- `ci-docs.yml` — Documentation build and consistency gate runner (`docs/check_*.jl` and `docs/make.jl`).
- `downstream.yml` — Cross-repository downstream integration test runner (SciML pattern) for upstream PRs to `AMReX.jl` and shared LingXiao utility packages.

## GPU Support Matrix & Roofline Baselines

- [`GPU_SUPPORT_MATRIX.md`](GPU_SUPPORT_MATRIX.md) — Cross-solver GPU capability matrix, precision & multi-GPU MPI summary, and RTX 5070 roofline baseline table.
- [`benchmarks/gpu_roofline.jl`](benchmarks/gpu_roofline.jl) — Dependency-free unified roofline benchmark runner (`--mode=julia`, `--mode=amrex`, `--mode=merge`).
