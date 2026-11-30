# LingXiaoDotGithub

Centralized reusable GitHub Actions workflows and templates for the `henry2004y` **LingXiaoPlasma** suite (`AMReX.jl`, `LingXiaoBase.jl`, `IonosphereElectrodynamics.jl`, `Exosphere.jl`, `LingXiaoIO.jl`, `LingXiaoTest.jl`, `LingXiaoCoupling.jl`, and the 6 plasma solver packages).

## Reusable Workflows

- `ci-julia.yml` — Parameterized Julia unit test, `Runic.jl` format check, advisory `JET.jl`, optional `JLArrays` GPU-emulation check (`run-gpu-emulation`), and `LingXiaoRegistry` resolution workflow.
- `ci-mpi.yml` — Multi-rank MPI test runner supporting both `OpenMPI` (`MPIPreferences.use_system_binary()`) and `MPICH_jll` (`AMReX_jll.MPICH_jll`) at 1, 2, and 4 ranks.
- `ci-gpu.yml` — Self-hosted NVIDIA CUDA GPU test runner (single-GPU and multi-GPU MPI, with optional `amrex-prefix` for CUDA-enabled `AMReX`).
- `ci-docs.yml` — Documentation build and consistency gate runner (`docs/check_*.jl` and `docs/make.jl`).
- `downstream.yml` — Cross-repository downstream integration test runner (SciML pattern) for upstream PRs to `AMReX.jl` and shared LingXiao utility packages.
