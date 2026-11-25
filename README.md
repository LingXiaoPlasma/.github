# LingXiaoPlasma/.github

Centralized organization-wide reusable GitHub Actions workflows and community health templates for the **LingXiaoPlasma** suite (`AMReX.jl`, `LingXiaoBase.jl`, `LingXiaoPhysics.jl`, `LingXiaoBasis.jl`, `LingXiaoCompute.jl`, `LingXiaoAMReX.jl`, `LingXiaoIO.jl`, `LingXiaoTest.jl`, `LingXiaoCoupling.jl`, and the 6 plasma solver packages).

## Reusable Workflows

- `ci-julia.yml` — Parameterized Julia unit test, `Runic.jl` format check, advisory `JET.jl`, and `LingXiaoRegistry` resolution workflow.
- `ci-mpi.yml` — Multi-rank MPI test runner supporting both `OpenMPI` (`MPIPreferences.use_system_binary()`) and `MPICH_jll` (`AMReX_jll.MPICH_jll`) at 1, 2, and 4 ranks.
- `ci-docs.yml` — Documentation build and consistency gate runner (`docs/check_*.jl` and `docs/make.jl`).
- `downstream.yml` — Cross-repository downstream integration test runner (SciML pattern) for upstream PRs to `AMReX.jl` and shared LingXiao utility packages.
