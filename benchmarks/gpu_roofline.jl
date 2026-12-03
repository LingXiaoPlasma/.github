#!/usr/bin/env julia
# ==============================================================================
# LingXiaoPlasma Cross-Solver CUDA GPU Roofline Benchmark & Regression Checker
#
# Modes:
#   --mode=julia   Run Pure-Julia GPU benchmarks (LingXiaoLBM, LingXiaoBoltz)
#   --mode=amrex   Run AMReX-backed GPU benchmarks (LingXiaoFluid, LingXiaoBoltzX,
#                  LingXiaoHermite, LingXiaoPIC, LingXiaoCoupling)
#   --mode=merge   Merge multiple TOML outputs, compute DP/SP speedups, emit
#                  combined .toml / .json / .md reports, and optionally check
#                  against a saved baseline TOML.
#
# Environment variables:
#   LINGXIAO_ROOFLINE_QUICK=1     Skip large (128^3 / 128^2) sweeps for fast checks
#   LINGXIAO_GPU_PEAK_GBPS=<f64>  Override GPU peak DRAM bandwidth (GB/s)
# ==============================================================================

using Dates: Dates
using Printf: @sprintf
using Random: MersenneTwister, Random
using Statistics: median
using TOML: TOML

struct CLIOpts
    mode::String
    toml_out::String
    json_out::String
    md_out::String
    merge_in::Vector{String}
    baseline::String
    max_regression::Float64
    fail_on_regression::Bool
end

function parse_cli(args::Vector{String})::CLIOpts
    mode = ""
    toml_out = ""
    json_out = ""
    md_out = ""
    merge_in = String[]
    baseline = ""
    max_regression = 0.15
    fail_on_regression = false

    for a in args
        if startswith(a, "--mode=")
            mode = split(a, '='; limit = 2)[2]
        elseif startswith(a, "--toml-out=")
            toml_out = split(a, '='; limit = 2)[2]
        elseif startswith(a, "--json-out=")
            json_out = split(a, '='; limit = 2)[2]
        elseif startswith(a, "--md-out=")
            md_out = split(a, '='; limit = 2)[2]
        elseif startswith(a, "--merge-in=")
            for p in split(split(a, '='; limit = 2)[2], ',')
                sp = strip(p)
                !isempty(sp) && push!(merge_in, sp)
            end
        elseif startswith(a, "--baseline=")
            baseline = split(a, '='; limit = 2)[2]
        elseif startswith(a, "--max-regression=")
            max_regression = parse(Float64, split(a, '='; limit = 2)[2])
        elseif a == "--fail-on-regression"
            fail_on_regression = true
        elseif !startswith(a, "--")
            push!(merge_in, a)
        else
            error("Unknown option: $a")
        end
    end

    mode in ("julia", "amrex", "merge") || error(
        "Missing or invalid --mode=<julia|amrex|merge> (got \"$mode\")",
    )
    if mode == "merge" && isempty(merge_in)
        error("--mode=merge requires --merge-in=<p1>,<p2>,... or positional TOML paths")
    end

    return CLIOpts(
        mode, toml_out, json_out, md_out,
        merge_in, baseline, max_regression, fail_on_regression,
    )
end

# ------------------------------------------------------------------------------
# Minimal dependency-free JSON serializer
# ------------------------------------------------------------------------------
function _json_escape(s::AbstractString)::String
    io = IOBuffer()
    write(io, '"')
    for ch in s
        if ch == '"'
            write(io, "\\\"")
        elseif ch == '\\'
            write(io, "\\\\")
        elseif ch == '\n'
            write(io, "\\n")
        elseif ch == '\r'
            write(io, "\\r")
        elseif ch == '\t'
            write(io, "\\t")
        elseif codepoint(ch) < 0x20
            write(io, @sprintf("\\u%04x", UInt32(ch)))
        else
            write(io, ch)
        end
    end
    write(io, '"')
    return String(take!(io))
end

function _write_json(io::IO, val, indent::Int = 0)
    pad = " " ^ indent
    if val === nothing
        write(io, "null")
    elseif val isa Bool
        write(io, val ? "true" : "false")
    elseif val isa Integer
        write(io, string(val))
    elseif val isa AbstractFloat
        if isfinite(val)
            write(io, string(round(Float64(val); sigdigits = 8)))
        else
            write(io, "null")
        end
    elseif val isa AbstractString || val isa Symbol
        write(io, _json_escape(string(val)))
    elseif val isa AbstractVector
        if isempty(val)
            write(io, "[]")
        else
            write(io, "[\n")
            for (i, item) in enumerate(val)
                write(io, " " ^ (indent + 2))
                _write_json(io, item, indent + 2)
                write(io, i < length(val) ? ",\n" : "\n")
            end
            write(io, pad, "]")
        end
    elseif val isa AbstractDict
        ks = sort!(collect(string(k) for k in keys(val)))
        if isempty(ks)
            write(io, "{}")
        else
            write(io, "{\n")
            for (i, k) in enumerate(ks)
                v = haskey(val, k) ? val[k] : val[Symbol(k)]
                write(io, " " ^ (indent + 2), _json_escape(k), ": ")
                _write_json(io, v, indent + 2)
                write(io, i < length(ks) ? ",\n" : "\n")
            end
            write(io, pad, "}")
        end
    else
        write(io, _json_escape(string(val)))
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Common record helpers, Markdown formatter, and regression checker
# ------------------------------------------------------------------------------
function _make_record(
        solver::String,
        benchmark::String,
        precision::String,
        unit_name::String,
        work_units::Float64,
        ms_per_step::Float64,
        min_bytes_per_unit::Int,
        peak_gbps::Float64,
        vram_mb::Float64;
        nsteps::Int = 1,
        notes::String = "",
    )::Dict{String, Any}
    step_s = ms_per_step * 1.0e-3
    throughput = work_units / step_s / 1.0e6
    eff_gbps = min_bytes_per_unit > 0 ? (work_units * Float64(min_bytes_per_unit)) / step_s / 1.0e9 : 0.0
    pct_peak = (min_bytes_per_unit > 0 && peak_gbps > 0.0) ? (100.0 * eff_gbps / peak_gbps) : 0.0
    return Dict{String, Any}(
        "solver" => solver,
        "benchmark" => benchmark,
        "precision" => precision,
        "unit" => unit_name,
        "work_units" => work_units,
        "ms_per_step" => round(ms_per_step; digits = 4),
        "throughput" => round(throughput; digits = 3),
        "min_bytes_per_unit" => min_bytes_per_unit,
        "effective_gbps" => round(eff_gbps; digits = 2),
        "pct_peak_bw" => round(pct_peak; digits = 2),
        "vram_mb" => round(vram_mb; digits = 2),
        "speedup_vs_dp" => 0.0,
        "nsteps" => nsteps,
        "notes" => notes,
    )
end

const SOLVER_ORDER = Dict(
    "LingXiaoLBM" => 1,
    "LingXiaoBoltz" => 2,
    "LingXiaoFluid" => 3,
    "LingXiaoBoltzX" => 4,
    "LingXiaoHermite" => 5,
    "LingXiaoPIC" => 6,
    "LingXiaoCoupling" => 7,
)

function _is_dp_label(prec::String)::Bool
    return prec in ("Float64", "F64_F64", "F64")
end

function _annotate_speedups!(records::Vector{Dict{String, Any}})
    dp_map = Dict{Tuple{String, String}, Float64}()
    for r in records
        if _is_dp_label(String(r["precision"]))
            dp_map[(String(r["solver"]), String(r["benchmark"]))] = Float64(r["ms_per_step"])
        end
    end
    for r in records
        k = (String(r["solver"]), String(r["benchmark"]))
        ms = Float64(r["ms_per_step"])
        if haskey(dp_map, k) && ms > 0.0
            r["speedup_vs_dp"] = round(dp_map[k] / ms; digits = 2)
        else
            r["speedup_vs_dp"] = 1.0
        end
    end
    return records
end

function _format_markdown(meta::Dict{String, Any}, records::Vector{Dict{String, Any}}, reg_rows)::String
    io = IOBuffer()
    gpu_name = get(meta, "gpu_name", "NVIDIA GPU")
    peak_gbps = get(meta, "peak_gbps", 0.0)
    ts = get(meta, "timestamp_utc", "")
    println(io, "### GPU Roofline Benchmark Summary")
    println(io)
    println(io, "- **GPU:** `", gpu_name, "` (Peak DRAM BW: `", peak_gbps, " GB/s`)")
    !isempty(ts) && println(io, "- **Timestamp (UTC):** `", ts, "`")
    println(io, "- **Julia:** `", get(meta, "julia_version", string(VERSION)), "`")
    println(io)
    println(io, "| Solver | Benchmark | Precision | ms/step | Throughput | Eff. DRAM BW | % Peak BW | VRAM Δ (MB) | DP/SP Speedup |")
    println(io, "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in records
        eff = Int(r["min_bytes_per_unit"]) > 0 ? @sprintf("%.2f GB/s", Float64(r["effective_gbps"])) : "—"
        pct = Int(r["min_bytes_per_unit"]) > 0 ? @sprintf("%.2f%%", Float64(r["pct_peak_bw"])) : "—"
        sp = @sprintf("%.2fx", Float64(r["speedup_vs_dp"]))
        thr = @sprintf("%.3f %s", Float64(r["throughput"]), r["unit"])
        vram = Float64(r["vram_mb"]) > 0.0 ? @sprintf("%.1f", Float64(r["vram_mb"])) : "—"
        println(
            io,
            "| `", r["solver"], "` | `", r["benchmark"], "` | `", r["precision"], "` | ",
            @sprintf("%.4f", Float64(r["ms_per_step"])), " | ",
            thr, " | ", eff, " | ", pct, " | ", vram, " | ", sp, " |",
        )
    end
    if reg_rows !== nothing && !isempty(reg_rows)
        println(io)
        println(io, "#### Baseline Regression Check")
        println(io)
        println(io, "| Solver | Benchmark | Precision | Current | Baseline | Ratio | Status |")
        println(io, "| :--- | :--- | :--- | ---: | ---: | ---: | :--- |")
        for row in reg_rows
            println(
                io,
                "| `", row.solver, "` | `", row.benchmark, "` | `", row.precision, "` | ",
                @sprintf("%.3f", row.current), " | ",
                @sprintf("%.3f", row.baseline), " | ",
                @sprintf("%.2fx", row.ratio), " | ", row.status, " |",
            )
        end
    end
    return String(take!(io))
end

function _check_regression(
        records::Vector{Dict{String, Any}},
        baseline_path::String,
        max_regression::Float64,
    )
    bdata = TOML.parsefile(baseline_path)
    brecs = get(bdata, "benchmarks", Any[])
    bmap = Dict{Tuple{String, String, String}, Dict{String, Any}}()
    for br in brecs
        bmap[(String(br["solver"]), String(br["benchmark"]), String(br["precision"]))] = Dict{String, Any}(br)
    end

    rows = NamedTuple[]
    any_fail = false
    for r in records
        k = (String(r["solver"]), String(r["benchmark"]), String(r["precision"]))
        if haskey(bmap, k)
            cur = Float64(r["throughput"])
            base = Float64(bmap[k]["throughput"])
            ratio = base > 0.0 ? cur / base : 1.0
            ok = ratio >= (1.0 - max_regression)
            ok || (any_fail = true)
            push!(rows, (
                solver = k[1],
                benchmark = k[2],
                precision = k[3],
                current = cur,
                baseline = base,
                ratio = ratio,
                status = ok ? "PASS" : "REGRESSION",
            ))
        end
    end
    return (any_fail, rows)
end

function _write_outputs(opts::CLIOpts, meta::Dict{String, Any}, records::Vector{Dict{String, Any}})
    _annotate_speedups!(records)
    reg_rows = nothing
    any_fail = false
    if !isempty(opts.baseline) && isfile(opts.baseline)
        any_fail, reg_rows = _check_regression(records, opts.baseline, opts.max_regression)
    end

    md = _format_markdown(meta, records, reg_rows)
    println(md)

    payload = Dict{String, Any}(
        "meta" => meta,
        "benchmarks" => records,
    )

    if !isempty(opts.toml_out)
        mkpath(dirname(abspath(opts.toml_out)))
        open(opts.toml_out, "w") do io
            TOML.print(io, payload; sorted = true)
        end
    end
    if !isempty(opts.json_out)
        mkpath(dirname(abspath(opts.json_out)))
        open(opts.json_out, "w") do io
            _write_json(io, payload)
            write(io, '\n')
        end
    end
    if !isempty(opts.md_out)
        mkpath(dirname(abspath(opts.md_out)))
        write(opts.md_out, md)
    end

    if any_fail && opts.fail_on_regression
        error("Throughput regressed beyond max_regression=$(opts.max_regression) vs baseline $(opts.baseline)")
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Hardware detection & benchmark runner (GPU modes only)
# ------------------------------------------------------------------------------
function _detect_peak_gbps(CUDA)::Float64
    if haskey(ENV, "LINGXIAO_GPU_PEAK_GBPS")
        return parse(Float64, ENV["LINGXIAO_GPU_PEAK_GBPS"])
    end
    dev = CUDA.device()
    dname = CUDA.name(dev)
    # RTX 5070 GDDR7 (192-bit @ 28 Gbps = 672.0 GB/s): CUDA memory clock attribute reports half-rate.
    if occursin("RTX 5070", dname) && !occursin("Ti", dname)
        return 672.0
    end
    return try
        clk_khz = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
        bus_bits = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)
        bw = 2.0 * clk_khz * 1.0e3 * (bus_bits / 8.0) / 1.0e9
        bw > 10.0 ? bw : 500.0
    catch
        500.0
    end
end

function _median_step_ms(step_fn, sync_fn, nwarmup::Int, nsteps::Int, reps::Int)::Float64
    for _ in 1:nwarmup
        step_fn()
    end
    sync_fn()
    ts = Vector{Float64}(undef, reps)
    for r in 1:reps
        t0 = time_ns()
        for _ in 1:nsteps
            step_fn()
        end
        sync_fn()
        ts[r] = ((time_ns() - t0) / 1.0e6) / nsteps
    end
    return median(ts)
end

# ------------------------------------------------------------------------------
# Mode 1: Pure-Julia GPU benchmarks (LingXiaoLBM, LingXiaoBoltz)
# ------------------------------------------------------------------------------
function run_julia_mode(opts::CLIOpts)
    CUDA.allowscalar(false)
    CUDA.functional() || error("CUDA.functional() is false")

    quick = get(ENV, "LINGXIAO_ROOFLINE_QUICK", "0") == "1"
    peak_gbps = _detect_peak_gbps(CUDA)
    gpu_name = CUDA.name(CUDA.device())
    backend = CUDABackend()
    sync_fn = () -> CUDA.synchronize()

    meta = Dict{String, Any}(
        "mode" => "julia",
        "gpu_name" => gpu_name,
        "peak_gbps" => round(peak_gbps; digits = 1),
        "julia_version" => string(VERSION),
        "cuda_jl_version" => string(pkgversion(CUDA)),
        "quick" => quick,
        "timestamp_utc" => string(Dates.now(Dates.UTC)),
    )
    records = Dict{String, Any}[]

    # 1. LingXiaoLBM Hydro HRR (64^3 and optional 128^3)
    lbm_sizes = quick ? ((64, 64, 64),) : ((64, 64, 64), (128, 128, 128))
    for N in lbm_sizes
        nsteps = N[1] == 64 ? (quick ? 15 : 40) : 15
        reps = quick ? 2 : 3
        bname = N[1] == 64 ? "lbm_hydro_hrr_64" : "lbm_hydro_hrr_128"
        for FT in (Float64, Float32)
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            sim = LingXiaoLBM.Simulation(
                backend;
                dim = 3, n_comp = 3, N = N,
                collision = LingXiaoLBM.HRRCollision(; tau = FT(0.6), FT = FT),
                FT = FT,
            )
            LingXiaoLBM.init_fields!(sim; rho = one(FT), u = (FT(0.02), FT(-0.01), FT(0.01)))
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            ms = _median_step_ms(() -> LingXiaoLBM.step!(sim), sync_fn, 2, nsteps, reps)
            push!(records, _make_record(
                "LingXiaoLBM", bname, string(FT), "MLUPS",
                Float64(prod(N)), ms, 2 * 19 * sizeof(FT), peak_gbps, vram_mb;
                nsteps = nsteps, notes = "D3Q19 HRR 3D3C",
            ))
            sim = nothing; GC.gc(); CUDA.reclaim()
        end
    end

    # 2. LingXiaoLBM Compressible MHD 64^3
    let N = (64, 64, 64), nsteps = quick ? 10 : 30, reps = quick ? 2 : 3
        for FT in (Float64, Float32)
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            sim = LingXiaoLBM.Simulation(
                backend;
                dim = 3, n_comp = 3, N = N,
                collision = LingXiaoLBM.HRRCollision(; tau = FT(0.6), FT = FT),
                mhd = true, tau_g = FT(0.6), compressible = true, gamma = FT(5 / 3),
                cubic_defect = true, shock_sensor = true, glm = true, FT = FT,
            )
            LingXiaoLBM.init_fields!(
                sim;
                rho = one(FT), u = (FT(0.02), zero(FT), zero(FT)),
                p = FT(0.1), B = (FT(0.05), FT(0.02), zero(FT)),
            )
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            ms = _median_step_ms(() -> LingXiaoLBM.step!(sim), sync_fn, 2, nsteps, reps)
            push!(records, _make_record(
                "LingXiaoLBM", "lbm_comp_mhd_64", string(FT), "MLUPS",
                Float64(prod(N)), ms, 164 * sizeof(FT), peak_gbps, vram_mb;
                nsteps = nsteps, notes = "D3Q27+D3Q7+GLM HRR",
            ))
            sim = nothing; GC.gc(); CUDA.reclaim()
        end
    end

    # 3. LingXiaoBoltz 2D3V (16x16 x 6x6x6, P=3, Pv=3, lowstorage_rk2)
    let ndof = Float64(16 * 16 * (6^3) * (3^2) * (3^3))
        nsteps = quick ? 8 : 20
        reps = quick ? 2 : 3
        for (lbl, FT, FTF) in (("F64_F64", Float64, Float64), ("F32_F64", Float32, Float64), ("F32_F32", Float32, Float32))
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            vb = ((FT(-3.0), FT(3.0)), (FT(-3.0), FT(3.0)), (FT(-3.0), FT(3.0)))
            s = LingXiaoBoltz.Simulation(
                backend;
                dim = 2, Nx = 16, Ny = 16, Nv = (6, 6, 6), P = 3, Pv = 3,
                x_bounds = (0.0, 10.0), y_bounds = (0.0, 10.0), v_bounds = vb,
                FT = FT, FTF = FTF, Te = FTF(0.25), stepper = :lowstorage_rk2, low_storage = true,
            )
            s.pool.f .= FT(0.1)
            s.fields.Bx .= FTF(1.0)
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            dt = FT(0.005)
            ms = _median_step_ms(() -> LingXiaoBoltz.step!(s; dt = dt), sync_fn, 2, nsteps, reps)
            push!(records, _make_record(
                "LingXiaoBoltz", "boltz_2d3v_p3", lbl, "MDOF/s",
                ndof, ms, 6 * sizeof(FT), peak_gbps, vram_mb;
                nsteps = nsteps, notes = "16x16 x 6^3, P=3, Pv=3, lowstorage_rk2",
            ))
            s = nothing; GC.gc(); CUDA.reclaim()
        end
    end

    _write_outputs(opts, meta, records)
    return nothing
end

# ------------------------------------------------------------------------------
# Mode 2: AMReX-backed GPU benchmarks
# ------------------------------------------------------------------------------
function run_amrex_mode(opts::CLIOpts)
    CUDA.allowscalar(false)
    CUDA.functional() || error("CUDA.functional() is false")
    AMReX.is_gpu_build() || error("AMReX.is_gpu_build() is false; run in GPU-enabled AMReX overlay")

    AMReX.amrex_init(; use_parmparse = false, arena_init_size = 2 * 1024^3)

    quick = get(ENV, "LINGXIAO_ROOFLINE_QUICK", "0") == "1"
    peak_gbps = _detect_peak_gbps(CUDA)
    gpu_name = CUDA.name(CUDA.device())
    real_type = AMReX.AMREX_REAL_TYPE
    part_type = AMReX.AMREX_PARTICLE_REAL_TYPE
    amrex_prec = string(real_type)
    sync_fn = () -> (AMReX.sync_julia_stream!(); CUDA.synchronize())

    meta = Dict{String, Any}(
        "mode" => "amrex",
        "amrex_real_type" => amrex_prec,
        "amrex_particle_real_type" => string(part_type),
        "gpu_name" => gpu_name,
        "peak_gbps" => round(peak_gbps; digits = 1),
        "julia_version" => string(VERSION),
        "cuda_jl_version" => string(pkgversion(CUDA)),
        "quick" => quick,
        "timestamp_utc" => string(Dates.now(Dates.UTC)),
    )
    records = Dict{String, Any}[]

    try
        # 1. LingXiaoFluid (MHD 64^3, MHD 128^3, 5-Moment 64^3)
        let LF = LingXiaoFluid
            mhd_ic = (x, y, z) -> begin
                r2 = x * x + y * y + z * z
                p = r2 < 0.09 ? 1.5 : 0.1
                StaticArrays.SVector{8, Float64}(
                    1.0 + 0.1 * sin(2pi * x), 0.1 * cos(2pi * y), -0.05, 0.02, 0.2, 0.15, 0.1, p,
                )
            end
            g64 = LF.FluidGrid(LF.GridConfig(
                n_cells = (64, 64, 64), prob_lo = (-0.5, -0.5, -0.5), prob_hi = (0.5, 0.5, 0.5),
                is_periodic = (true, true, true), max_grid_size = 32, n_ghost = 2,
            ))
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            sol64 = LF.FluidSolver(
                g64, LF.MhdPhysics(LF.MhdEq);
                solver_cfg = LF.SolverConfig(flux = LF.FLUX_HLLD, limiter = LF.LIMITER_MC3),
            )
            LF.init_state!(sol64, mhd_ic)
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            nsteps64 = quick ? 10 : 20
            reps = quick ? 2 : 3
            ms = _median_step_ms(() -> LF.step!(sol64), sync_fn, 3, nsteps64, reps)
            push!(records, _make_record(
                "LingXiaoFluid", "fluid_mhd_64_hlld", amrex_prec, "Mcells/s",
                Float64(64^3), ms, 5 * 8 * sizeof(real_type), peak_gbps, vram_mb;
                nsteps = nsteps64, notes = "MHD 64^3 HLLD+MC3",
            ))
            sol64 = nothing; g64 = nothing; GC.gc(); CUDA.reclaim()

            if !quick
                g128 = LF.FluidGrid(LF.GridConfig(
                    n_cells = (128, 128, 128), prob_lo = (-0.5, -0.5, -0.5), prob_hi = (0.5, 0.5, 0.5),
                    is_periodic = (true, true, true), max_grid_size = 32, n_ghost = 2,
                ))
                GC.gc(); CUDA.reclaim()
                mem0 = Int(CUDA.used_memory())
                sol128 = LF.FluidSolver(
                    g128, LF.MhdPhysics(LF.MhdEq);
                    solver_cfg = LF.SolverConfig(flux = LF.FLUX_HLLD, limiter = LF.LIMITER_MC3),
                )
                LF.init_state!(sol128, mhd_ic)
                vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
                ms128 = _median_step_ms(() -> LF.step!(sol128), sync_fn, 3, 10, 3)
                push!(records, _make_record(
                    "LingXiaoFluid", "fluid_mhd_128_hlld", amrex_prec, "Mcells/s",
                    Float64(128^3), ms128, 5 * 8 * sizeof(real_type), peak_gbps, vram_mb;
                    nsteps = 10, notes = "MHD 128^3 HLLD+MC3",
                ))
                sol128 = nothing; g128 = nothing; GC.gc(); CUDA.reclaim()
            end

            g64b = LF.FluidGrid(LF.GridConfig(
                n_cells = (64, 64, 64), prob_lo = (-0.5, -0.5, -0.5), prob_hi = (0.5, 0.5, 0.5),
                is_periodic = (true, true, true), max_grid_size = 32, n_ghost = 2,
            ))
            fm_ic = (x, y, z) -> StaticArrays.SVector{18, Float64}(
                1.0 + 0.05 * sin(2pi * x), 0.1, 0.0, 0.0, 0.5,
                0.05, -0.02, 0.01, 0.0, 0.2,
                0.1, 0.2, 0.05, 0.01, -0.01, 0.0, 0.0, 0.0,
            )
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            sol_fm = LF.FluidSolver(
                g64b, LF.FiveMomentPhysics(LF.FiveMomentEq{2});
                solver_cfg = LF.SolverConfig(flux = LF.FLUX_RUSANOV, limiter = LF.LIMITER_MINMOD),
            )
            LF.init_state!(sol_fm, fm_ic)
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            nsteps_fm = quick ? 6 : 10
            ms_fm = _median_step_ms(() -> LF.step!(sol_fm), sync_fn, 3, nsteps_fm, reps)
            push!(records, _make_record(
                "LingXiaoFluid", "fluid_5mom_64_rusanov", amrex_prec, "Mcells/s",
                Float64(64^3), ms_fm, 5 * 18 * sizeof(real_type), peak_gbps, vram_mb;
                nsteps = nsteps_fm, notes = "5-Moment 2-species 64^3 Rusanov+Minmod",
            ))
            sol_fm = nothing; g64b = nothing; GC.gc(); CUDA.reclaim()
        end

        # 2. LingXiaoBoltzX 2D3V (16x16 x 6x6x6, P=3, Pv=3, lowstorage_rk2, nsub=4)
        let ndof = Float64(16 * 16 * (6^3) * (3^2) * (3^3))
            nsteps = quick ? 8 : 20
            reps = quick ? 2 : 3
            ft_cases = real_type === Float64 ? (("Float64", Float64), ("Float32", Float32)) : (("F32_AMReX32", Float32),)
            for (lbl, FT) in ft_cases
                GC.gc(); CUDA.reclaim()
                mem0 = Int(CUDA.used_memory())
                sim = LingXiaoBoltzX.Simulation(;
                    dim = 2, N_cells = (16, 16), x_bounds = ((0.0, 10.0), (0.0, 10.0)),
                    Nv = (6, 6, 6), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                    P = 3, Pv = 3, FT = FT, max_grid_size = 8,
                    stepper = :lowstorage_rk2, n_subcycles = 4, use_limiter = true,
                )
                LingXiaoBoltzX.init_alfven_wave_2d!(sim; Bx0 = 1.0, dB = 0.05, vth = 0.5)
                vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
                ms = _median_step_ms(() -> LingXiaoBoltzX.step!(sim; dt = 0.005), sync_fn, 2, nsteps, reps)
                push!(records, _make_record(
                    "LingXiaoBoltzX", "boltzx_2d3v_p3", lbl, "MDOF/s",
                    ndof, ms, 6 * sizeof(FT), peak_gbps, vram_mb;
                    nsteps = nsteps, notes = "16x16 x 6^3, P=3, Pv=3, lowstorage_rk2, nsub=4",
                ))
                sim = nothing; GC.gc(); CUDA.reclaim()
            end
        end

        # 3. LingXiaoHermite 2D3V (16x16, P=3, Nv=(8,8,8), ssprk3 + imex_ars222)
        let ndof = Float64(16 * 16 * (3^2) * 8 * 8 * 8)
            nsteps = quick ? 6 : 15
            reps = quick ? 2 : 3
            ft_cases = real_type === Float64 ? (("Float64", Float64), ("Float32", Float32)) : (("F32_AMReX32", Float32),)
            for (stepper, bname, bpd) in (
                    (:ssprk3, "hermite_2d3v_ssprk3", 9),
                    (:imex_ars222, "hermite_2d3v_imex", 8),
                )
                for (lbl, FT) in ft_cases
                    GC.gc(); CUDA.reclaim()
                    mem0 = Int(CUDA.used_memory())
                    sp_e = LingXiaoHermite.HermiteSpecies(
                        :e; q = FT(-1.0), m = FT(1.0), Nv = (8, 8, 8),
                        u = (FT(0.02), FT(-0.01), FT(0.0)),
                        alpha = (FT(0.25), FT(0.25), FT(0.25)),
                        collisions = LingXiaoHermite.KoshkarovCubicCollisions(stepper === :imex_ars222 ? FT(50.0) : FT(0.5)),
                        FT = FT,
                    )
                    sim = LingXiaoHermite.HermiteSimulation(;
                        dim = 2, N_cells = (16, 16), x_bounds = ((0.0, 2pi), (0.0, 2pi)),
                        species = [sp_e], P = 3, max_grid_size = 8, wpe_wce = 1.0, stepper = stepper,
                    )
                    LingXiaoHermite.init_fields!(
                        sim; Bz = 1.0, Bx = (x, y, z) -> 0.05 * sin(y), By = (x, y, z) -> 0.05 * cos(x),
                    )
                    LingXiaoHermite.init_maxwellian!(sim, 1; density = 1.0, Vz = (x, y, z) -> 0.02 * cos(x + y))
                    vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
                    ms = _median_step_ms(() -> LingXiaoHermite.step!(sim; dt = 0.002), sync_fn, 2, nsteps, reps)
                    push!(records, _make_record(
                        "LingXiaoHermite", bname, lbl, "MDOF/s",
                        ndof, ms, bpd * sizeof(FT), peak_gbps, vram_mb;
                        nsteps = nsteps, notes = "16x16, P=3, Nv=(8,8,8), $(stepper)",
                    ))
                    sim = nothing; GC.gc(); CUDA.reclaim()
                end
            end
        end

        # 4. LingXiaoPIC (Explicit, Hybrid, Implicit ECsim)
        let LP = LingXiaoPIC
            sp_e = LP.SpeciesConfig(name = "e", charge = -1.0, mass = 1.0 / 25.0, ppc = (4, 4, 1), density = 1.0, u_th = (0.1, 0.1, 0.1))
            sp_i = LP.SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_th = (0.02, 0.02, 0.02))
            pic_sizes = quick ? ((64, 64, 1),) : ((64, 64, 1), (128, 128, 1))
            reps = quick ? 2 : 3

            for nc in pic_sizes
                hi = (0.1 * nc[1], 0.1 * nc[2], 1.0)
                grid = LP.PICGrid(LP.GridConfig(
                    n_cells = nc, prob_lo = (0.0, 0.0, 0.0), prob_hi = hi,
                    is_periodic = (true, true, true), max_grid_size = 32, n_ghost = 2,
                ))
                tag = nc[1] == 64 ? "64" : "128"
                nsteps_eh = quick ? 8 : 20

                # Explicit PIC
                GC.gc(); CUDA.reclaim()
                mem0 = Int(CUDA.used_memory())
                sim_exp = LP.ExplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = LP.ExplicitSolverConfig(shape_order = 1))
                LP.init_particles_maxwellian!(sim_exp.species[1], grid; rng = MersenneTwister(11))
                LP.init_particles_maxwellian!(sim_exp.species[2], grid; rng = MersenneTwister(12))
                LP.init_explicit_fields!(sim_exp; B_fn = (x, y, z) -> (0.0, 0.0, 0.5), E_fn = (x, y, z) -> (0.01 * cos(2pi * x / hi[1]), 0.0, 0.0))
                npart_exp = Float64(sum(sp -> AMReX.total_number_of_particles(sp.pc), sim_exp.species))
                vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
                ms_exp = _median_step_ms(() -> LP.step_explicit_pic!(sim_exp, 0.02), sync_fn, 3, nsteps_eh, reps)
                push!(records, _make_record(
                    "LingXiaoPIC", "pic_explicit_$(tag)", amrex_prec, "Mparticles/s",
                    npart_exp, ms_exp, 13 * sizeof(part_type), peak_gbps, vram_mb;
                    nsteps = nsteps_eh, notes = "$(nc[1])x$(nc[2]), 16 ppc, 2sp",
                ))
                sim_exp = nothing; GC.gc(); CUDA.reclaim()

                # Hybrid PIC
                GC.gc(); CUDA.reclaim()
                mem0 = Int(CUDA.used_memory())
                sim_hyb = LP.HybridSimulation(grid, [sp_i]; solver_cfg = LP.HybridSolverConfig(electron_temperature = 0.05))
                LP.init_particles_maxwellian!(sim_hyb.species[1], grid; rng = MersenneTwister(21))
                LP.init_hybrid_fields!(sim_hyb; B_fn = (x, y, z) -> (0.0, 0.02 * sin(2pi * x / hi[1]), 1.0))
                npart_hyb = Float64(sum(sp -> AMReX.total_number_of_particles(sp.pc), sim_hyb.species))
                vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
                ms_hyb = _median_step_ms(() -> LP.step_hybrid!(sim_hyb, 0.01), sync_fn, 3, nsteps_eh, reps)
                push!(records, _make_record(
                    "LingXiaoPIC", "pic_hybrid_$(tag)", amrex_prec, "Mparticles/s",
                    npart_hyb, ms_hyb, 13 * sizeof(part_type), peak_gbps, vram_mb;
                    nsteps = nsteps_eh, notes = "$(nc[1])x$(nc[2]), 16 ppc, 1sp",
                ))
                sim_hyb = nothing; GC.gc(); CUDA.reclaim()

                # Implicit ECsim PIC (64x64)
                if nc[1] == 64
                    GC.gc(); CUDA.reclaim()
                    mem0 = Int(CUDA.used_memory())
                    sim_imp = LP.ImplicitPICSimulation(
                        grid, [sp_e, sp_i];
                        solver_cfg = LP.ImplicitSolverConfig(precond_type = LP.PRECOND_BILU, tol = 1.0e-6),
                    )
                    LP.init_particles_maxwellian!(sim_imp.species[1], grid; rng = MersenneTwister(31))
                    LP.init_particles_maxwellian!(sim_imp.species[2], grid; rng = MersenneTwister(32))
                    LP.init_implicit_fields!(sim_imp; B_fn = (x, y, z) -> (0.0, 0.0, 0.5), E_fn = (x, y, z) -> (0.01 * cos(2pi * x / hi[1]), 0.0, 0.0))
                    npart_imp = Float64(sum(sp -> AMReX.total_number_of_particles(sp.pc), sim_imp.species))
                    vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
                    nsteps_imp = quick ? 5 : 10
                    ms_imp = _median_step_ms(() -> LP.step_implicit_pic!(sim_imp, 0.05), sync_fn, 2, nsteps_imp, reps)
                    push!(records, _make_record(
                        "LingXiaoPIC", "pic_implicit_ecsim_64", amrex_prec, "Mparticles/s",
                        npart_imp, ms_imp, 13 * sizeof(part_type), peak_gbps, vram_mb;
                        nsteps = nsteps_imp, notes = "64x64, 16 ppc, 2sp, PRECOND_BILU",
                    ))
                    sim_imp = nothing; GC.gc(); CUDA.reclaim()
                end
                grid = nothing; GC.gc(); CUDA.reclaim()
            end
        end

        # 5. LingXiaoCoupling (4 coupled GPU workflows)
        let LF = LingXiaoFluid, LP = LingXiaoPIC, LB = LingXiaoBase, LC = LingXiaoCoupling
            bc_per = LF.BCConfig(
                xlo = LF.BC_PERIODIC, xhi = LF.BC_PERIODIC,
                ylo = LF.BC_PERIODIC, yhi = LF.BC_PERIODIC,
                zlo = LF.BC_PERIODIC, zhi = LF.BC_PERIODIC,
            )
            scfg = LF.SolverConfig(n_order = 2, flux = LF.FLUX_RUSANOV, limiter = LF.LIMITER_MINMOD, cfl = 0.4)
            reps = quick ? 2 : 3

            # 5a. MHD <-> HybridPIC
            Random.seed!(101)
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            g_hp = LF.GridConfig(
                n_cells = (128, 128, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_level = 0, max_grid_size = 64,
                blocking_factor = 4, n_ghost = 2,
            )
            fl_hp = LF.FluidSolver(LF.FluidGrid(g_hp), LF.MhdPhysics(LF.MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
            LF.init_state!(
                fl_hp,
                (x, y, z) -> StaticArrays.SVector(
                    1.0 + 0.05 * sin(2pi * x), 0.02 * cos(2pi * y), 0.0, 0.0, 0.0, 0.05 * sin(2pi * x), 1.0, 0.2,
                );
                is_primitive = true,
            )
            sp_hp = [LP.SpeciesConfig(
                name = "proton", charge = 1.0, mass = 1.0, ppc = (4, 4, 1),
                density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
            )]
            sim_hp = LC.CoupledMhdPicSimulation(
                fl_hp, sp_hp;
                pic_shapes = (LB.BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                buffer_width = 0.125, blend_width = 0.08,
                config = LC.CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2, time_interp_mhd = true, blend_width = 0.08),
                pic_solver_cfg = LP.HybridSolverConfig(use_electron_pressure_eq = true),
            )
            npart_hp = Float64(sum(sp -> AMReX.total_number_of_particles(sp.pc), sim_hp.pic.species) * 2)
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            nsteps_hp = quick ? 5 : 10
            ms_hp = _median_step_ms(() -> LC.step!(sim_hp, 0.001), sync_fn, 2, nsteps_hp, reps)
            push!(records, _make_record(
                "LingXiaoCoupling", "coupling_mhd_hybrid_pic", amrex_prec, "Mparticles/s",
                npart_hp, ms_hp, 0, peak_gbps, vram_mb;
                nsteps = nsteps_hp, notes = "128x128, 16 ppc, nsub=2",
            ))
            sim_hp = nothing; fl_hp = nothing; GC.gc(); CUDA.reclaim()

            # 5b. MHD <-> ImplicitPIC
            Random.seed!(102)
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            g_fp = LF.GridConfig(
                n_cells = (64, 64, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_level = 0, max_grid_size = 32,
                blocking_factor = 4, n_ghost = 2,
            )
            fl_fp = LF.FluidSolver(LF.FluidGrid(g_fp), LF.MhdPhysics(LF.MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
            LF.init_state!(fl_fp, (x, y, z) -> StaticArrays.SVector(1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2); is_primitive = true)
            sp_fp = [
                LP.SpeciesConfig(name = "proton", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02)),
                LP.SpeciesConfig(name = "electron", charge = -1.0, mass = 0.04, ppc = (4, 4, 1), density = 0.04, u_bulk = (0.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1)),
            ]
            sim_fp = LC.CoupledMhdImplicitPicSimulation(
                fl_fp, sp_fp;
                pic_shapes = (LB.BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                buffer_width = 0.125,
                config = LC.CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2, init_region_only = true, prune_exterior_particles = false),
                pic_solver_cfg = LP.ImplicitSolverConfig(tol = 1.0e-6, max_iter = 60, charge_conserving = false, correct_divE = true),
            )
            npart_fp = Float64(sum(sp -> AMReX.total_number_of_particles(sp.pc), sim_fp.secondary.species) * 2)
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            nsteps_c = quick ? 3 : 5
            ms_fp = _median_step_ms(() -> LC.step!(sim_fp, 0.002), sync_fn, 2, nsteps_c, reps)
            push!(records, _make_record(
                "LingXiaoCoupling", "coupling_mhd_implicit_pic", amrex_prec, "Mparticles/s",
                npart_fp, ms_fp, 0, peak_gbps, vram_mb;
                nsteps = nsteps_c, notes = "64x64, 16 ppc, 2sp, nsub=2",
            ))
            sim_fp = nothing; fl_fp = nothing; GC.gc(); CUDA.reclaim()

            # 5c. MHD <-> BoltzX
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            g_bx = LF.GridConfig(
                n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
                blocking_factor = 4, n_ghost = 2,
            )
            fl_bx = LF.FluidSolver(LF.FluidGrid(g_bx), LF.MhdPhysics(LF.MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
            LF.init_state!(
                fl_bx,
                (x, y, z) -> StaticArrays.SVector(1.0, 0.02 * sin(2pi * x), 0.02 * cos(2pi * x), 0.0, 0.0, 0.02 * sin(2pi * x), 1.0, 0.5);
                is_primitive = true,
            )
            sim_bx = LC.CoupledMhdBoltzXSimulation(
                fl_bx;
                Nv = (4, 4, 4), v_bounds = (-4.0, 4.0), P = 2, Pv = 3, Bx0 = 0.0,
                pic_shapes = (LB.BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                buffer_width = 0.125, blend_width = 0.08, feedback_alpha = 0.5, n_subcycles = 2,
                sparse = false,
            )
            ndof_bx = Float64(sum(p -> length(p.f), sim_bx.secondary.phase[1].patch_list))
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            ms_bx = _median_step_ms(() -> LC.step!(sim_bx, 0.0005), sync_fn, 2, nsteps_c, reps)
            push!(records, _make_record(
                "LingXiaoCoupling", "coupling_mhd_boltzx", amrex_prec, "MDOF/s",
                ndof_bx, ms_bx, 0, peak_gbps, vram_mb;
                nsteps = nsteps_c, notes = "16x16, Nv=4^3, P=2, Pv=3, nsub=2",
            ))
            sim_bx = nothing; fl_bx = nothing; GC.gc(); CUDA.reclaim()

            # 5d. MHD <-> Hermite
            GC.gc(); CUDA.reclaim()
            mem0 = Int(CUDA.used_memory())
            g_hm = LF.GridConfig(
                n_cells = (32, 32, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_level = 0, max_grid_size = 16,
                blocking_factor = 4, n_ghost = 2,
            )
            fl_hm = LF.FluidSolver(LF.FluidGrid(g_hm), LF.MhdPhysics(LF.MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
            LF.init_state!(
                fl_hm,
                (x, y, z) -> StaticArrays.SVector(1.0, 0.01 * sin(2pi * x), 0.01 * cos(2pi * x), 0.0, 0.0, 0.01 * sin(2pi * x), 1.0, 0.5);
                is_primitive = true,
            )
            sim_hm = LC.CoupledMhdHermiteSimulation(
                fl_hm;
                Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
                pic_shapes = (LB.BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                buffer_width = 0.125, blend_width = 0.08, feedback_alpha = 0.5,
            )
            ndof_hm = Float64(sum(p -> length(p.C), sim_hm.secondary.species_states[1].patches))
            vram_mb = max(0.0, (Int(CUDA.used_memory()) - mem0) / (1024^2))
            ms_hm = _median_step_ms(() -> LC.step!(sim_hm, 0.0002), sync_fn, 2, nsteps_c, reps)
            push!(records, _make_record(
                "LingXiaoCoupling", "coupling_mhd_hermite", amrex_prec, "MDOF/s",
                ndof_hm, ms_hm, 0, peak_gbps, vram_mb;
                nsteps = nsteps_c, notes = "32x32, Nv=3^3, P=2",
            ))
            sim_hm = nothing; fl_hm = nothing; GC.gc(); CUDA.reclaim()
        end
    finally
        GC.gc()
        AMReX.amrex_finalize()
    end

    _write_outputs(opts, meta, records)
    return nothing
end

# ------------------------------------------------------------------------------
# Mode 3: Merge multiple TOML files (Pure CPU stdlib only)
# ------------------------------------------------------------------------------
function run_merge_mode(opts::CLIOpts)
    all_records = Dict{String, Any}[]
    gpu_name = ""
    peak_gbps = 0.0
    sources = Dict{String, Any}[]

    for path in opts.merge_in
        data = TOML.parsefile(path)
        m = get(data, "meta", Dict{String, Any}())
        isempty(gpu_name) && (gpu_name = string(get(m, "gpu_name", "")))
        peak_gbps == 0.0 && (peak_gbps = Float64(get(m, "peak_gbps", 0.0)))
        push!(sources, Dict{String, Any}(
            "file" => basename(path),
            "mode" => get(m, "mode", ""),
            "amrex_real_type" => get(m, "amrex_real_type", ""),
            "timestamp_utc" => get(m, "timestamp_utc", ""),
        ))
        for r in get(data, "benchmarks", Any[])
            push!(all_records, Dict{String, Any}(r))
        end
    end

    # Deduplicate (solver, benchmark, precision), keeping the latest entry
    seen = Dict{Tuple{String, String, String}, Int}()
    dedup = Dict{String, Any}[]
    for r in all_records
        k = (String(r["solver"]), String(r["benchmark"]), String(r["precision"]))
        if haskey(seen, k)
            dedup[seen[k]] = r
        else
            push!(dedup, r)
            seen[k] = length(dedup)
        end
    end

    sort!(
        dedup;
        by = r -> (
            get(SOLVER_ORDER, String(r["solver"]), 99),
            String(r["benchmark"]),
            _is_dp_label(String(r["precision"])) ? 0 : 1,
            String(r["precision"]),
        ),
    )

    meta = Dict{String, Any}(
        "mode" => "merged",
        "gpu_name" => gpu_name,
        "peak_gbps" => peak_gbps,
        "julia_version" => string(VERSION),
        "timestamp_utc" => string(Dates.now(Dates.UTC)),
        "sources" => sources,
    )

    _write_outputs(opts, meta, dedup)
    return nothing
end

const OPTS = parse_cli(ARGS)
if OPTS.mode == "julia"
    using CUDA, KernelAbstractions, LingXiaoLBM, LingXiaoBoltz
    Base.invokelatest(run_julia_mode, OPTS)
elseif OPTS.mode == "amrex"
    using CUDA, KernelAbstractions, Adapt, Atomix, StaticArrays, AMReX
    using LingXiaoBase, LingXiaoFluid, LingXiaoBoltzX, LingXiaoHermite, LingXiaoPIC, LingXiaoCoupling
    Base.invokelatest(run_amrex_mode, OPTS)
else
    run_merge_mode(OPTS)
end
