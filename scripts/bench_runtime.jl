# bench_runtime.jl
# cgf cego6160@colorado.edu 12.09.26
#
# Runtime of every paper-experiments-1 estimator, split the way the paper's argument is:
# OFFLINE (once per ensemble) vs ONLINE (per assimilation step), plus the per-sensor-layout
# setup in between. The fold drivers' wall-clocks are NOT used for the online numbers: ~all of a
# fold's 28 h is scoring against the 36.7 M-row truth, spread maps and I/O, not estimation.
#
#   julia --threads=16 scripts/bench_runtime.jl [config.toml] [fold] [--reps=N] [--smoke]
#   sbatch slurm/bench_runtime.sh [config.toml] [fold] [--smoke]
# --smoke: primary rank, 3 reps, full-state methods at d = 2^22 → runtime_smoke/ (code check only)
#
# What is timed (median over --reps after warm-up; p10/p90 kept), on the config's rake sensors,
# first σ, every rank in `ranks`:
#   online, per step
#     rokf_norep / rokf_single  run_filter over a K-step record ÷ K (information form, R = R_sensor)
#     rokf_rep                  same, R = R_sensor + R_rep (dense m×m either way → same algebra)
#     rokf_static               one-step run_filter from (μ0, Σ0), Q = 0 (as run_static)
#     reconstruct_full          Φ[:,1:r] α → full analysis-domain field (d rows)
#     reconstruct_region        Φ_reg[:,1:r] α → wake region only
#     enoi                      x̄ + K (y − Hx̄), K = d × m precomputed gain
#     enkf                      one cycle of the driver's EnKF (forecast perturbation, BHᵀ, update,
#                               ensemble mean + variance), Ne = enkf_ne, full state
#     library                   sensor misfit against all Np pool snapshots + fetch of the pick
#   matched-output comparisons (added 12.15.26; ROKF vs EnOI must produce the SAME output)
#     rokf_rep step_full        one information-form update + Φ[:,1:r] α⁺ (end to end; uncentered
#                               POD, so Φα IS the field — no mean to add)  ↔ enoi update
#     rokf_rep step_region      one update + Φ_reg α⁺                       ↔ enoi update_region
#     enoi update_region        x̄_reg + K_reg d (gain rows of the wake region only)
#     enoi update_alpha         EnOI projected on the fold modes: c̄ + (ΦᵀBH S⁻¹) d (r×m)
#                               ↔ rokf_rep update (both give r coefficients)
#     rokf_rep moving_step      sensors MOVE every step: gather H = Φ[rows,1:r] and R_rep from
#                               F[rows,:] (rows precomputed), gain-form update
#     rokf_rep moving_step_full moving_step + Φ[:,1:r] α⁺
#                               (EnOI's moving-sensor step needs the d×Np pool → bench_offline.jl)
#   sensor-count sweep (column m; random cells, seeded; m = 3 × sensors)
#     rokf_rep update / layout / moving_step at SWEEP_RANKS, enoi update at every m:
#     tests the m/r scaling of the full-field ratio
#   per sensor layout (once per array, not per step)
#     rokf_H                    H = Φ[obsrows, 1:L]
#     rokf_Rrep                 R_rep = F_s F_sᵀ + diag(nugget) at the sensor rows (rank-matched)
#     rokf_obs                  StaticObs factorization (Cholesky of R, R⁻¹H, HᵀR⁻¹H)
#     enoi_gain                 K = BH (HBHᵀ+R)⁻¹; BH = pool-anomaly product, timed on a row chunk
#                               and scaled by d/chunk (linear in d: exact up to cache effects)
#   offline (read, not re-run)
#     FastEddy member runs      sacct Elapsed of each member's job (ensemble <member>/log/FastEddy_<job>.log)
#     fold offline products     fold_info.toml [timings_s].offline (POD basis + Σ0/Q + RepErrorLR, all
#                               ranks) × the job's CPU count; excludes the one-time member cache load
#
# Values of observations/ensembles are synthetic where only shapes matter (EnOI/EnKF/library);
# the ROKF timings use the fold's real Φ, μ0, Σ0, Q and R_rep. Run once with BLAS on 1 thread and
# once on all threads (EnKF/reconstruction loops use Julia threads = --threads).
#
# Output: results/<tag>/<name>/runtime/{online,offline,memory}.csv + a printed summary.
# Memory: Φ (3 GB) + one RepErrorLR at a time (7 GB) → ~13 GB; then EnOI or EnKF (≈15 GB each,
# sequentially) → ~20 GB peak; the m-sweep's largest EnOI gain (d × 180 Float32) is 26 GB → ~45 GB
# peak with Julia overhead. Smoke: ~14 GB.
# Contention: the full-state numbers are memory-bandwidth bound. Run with the node to itself
# (slurm/bench_runtime.sh --exclusive), not beside a fold job, or footnote them.
using TOML, LinearAlgebra, Random, Statistics, JLD2, Printf, Dates

const POS_ARGS = filter(a -> !startswith(a, "--"), ARGS)
const CFG_PATH = abspath(get(POS_ARGS, 1, joinpath(@__DIR__, "configs", "paper-experiments-1.toml")))
const CFG      = TOML.parsefile(CFG_PATH)
ENV["SESP_ENSEMBLE"] = CFG["ensemble"]
include(joinpath(@__DIR__, "paths.jl"))
include(joinpath(SRC_DIR, "kf_adapters.jl"))
include(joinpath(SRC_DIR, "experiment.jl"))     # T_SPINUP, MARGIN_M, rake_locations, regions

const NAME    = CFG["name"]
const MEMBERS = String.(CFG["members"])
const FOLD    = String(get(POS_ARGS, 2, "00"))
const SMOKE   = "--smoke" in ARGS                  # primary rank, 3 reps, full-state d cut to 2^22 rows
const RANKS   = SMOKE ? [Int(CFG["primary_rank"])] : sort(Int.(CFG["ranks"]))
const SIGMA   = Float64(first(CFG["sigmas"]))
const NE      = Int(CFG["enkf_ne"])
const REGION  = String(CFG["region"])
const SINGLE  = String(get(CFG, "single_member", "truth"))
const REPS    = SMOKE ? 3 : parse(Int, something(match(r"--reps=(\d+)", join(ARGS, " ")), (; captures=["200"])).captures[1])
const EXP_DIR = joinpath(RESULTS_DIR, NAME)
const OUT_DIR = joinpath(EXP_DIR, SMOKE ? "runtime_smoke" : "runtime"); mkpath(OUT_DIR)
const NTHR    = parse(Int, get(ENV, "BENCH_BLAS_THREADS",
                      get(ENV, "SLURM_CPUS_PER_TASK", string(Threads.nthreads()))))
const SWEEP_RANKS = SMOKE ? RANKS : sort(intersect(RANKS, [4, Int(CFG["primary_rank"]), 20]))
const SWEEP_M     = SMOKE ? [45] : [15, 45, 90, 180]     # observation rows (3 per sensor)
const SWEEP_SEED  = 20261215

# ---------------------------------------------------------------------------
# Timing helper: median / p10 / p90 of `reps` calls after `warm` warm-up calls (seconds).
# ---------------------------------------------------------------------------
function bench(f; reps=REPS, warm=3)
    for _ in 1:warm; f(); end
    GC.gc()
    t = Vector{Float64}(undef, reps)
    for i in 1:reps
        t0 = time_ns(); f(); t[i] = (time_ns() - t0) * 1e-9
    end
    return (median=median(t), p10=quantile(t, 0.1), p90=quantile(t, 0.9), reps=reps)
end

const ONLINE = IOBuffer(); println(ONLINE, "phase,method,item,rank,m,blas_threads,julia_threads,median_s,p10_s,p90_s,reps,note")
# m = observation rows the item was timed with (the rake's 45 unless in the sensor-count sweep)
function rec!(phase, method, item, r, b; note="", m=M_RAKE[])
    @printf(ONLINE, "%s,%s,%s,%d,%d,%d,%d,%.6g,%.6g,%.6g,%d,%s\n", phase, method, item, r, m,
            BLAS.get_num_threads(), Threads.nthreads(), b.median, b.p10, b.p90, b.reps, note)
    @info @sprintf("  %-9s %-12s %-20s r=%2d m=%3d blas=%2d  median %10.3e s  [p10 %.3e, p90 %.3e]",
                   phase, method, item, r, m, BLAS.get_num_threads(), b.median, b.p10, b.p90)
    flush(stderr)
end
const M_RAKE = Ref(0)                                   # set once the rake is built

"Observation rows ([u;v;w] per sensor) of `ns` distinct random cells of the n-cell domain."
function random_obsrows(n, ns; seed=SWEEP_SEED)
    p = sort(randperm(MersenneTwister(seed + ns), n)[1:ns])
    return vec(permutedims(hcat(p, p .+ n, p .+ 2n)))
end

# ---------------------------------------------------------------------------
# Geometry + fold products
# ---------------------------------------------------------------------------
config = load_ensemble_config(CONFIG_PATH; include_ids=MEMBERS)
grid   = load_grid(config.prior_members[1].files[1])
domain = AnalysisDomain(grid; margin_m=MARGIN_M)
n, d   = domain.n_grid, domain.state_dim
bdir   = joinpath(EXP_DIR, "bases", FOLD)
isfile(joinpath(bdir, "basis.jld2")) || error("no cached fold basis in $bdir — run the fold first")
basis  = load_pod_basis(joinpath(bdir, "basis.jld2"))
mdl    = load_models(joinpath(bdir, "models.jld2"))
Φ      = basis.modes                                            # (d × L) Float32
L      = basis.L
pool   = [m for m in config.prior_members if m.id != FOLD]
tm     = resolve_member(config, FOLD)
K      = count(_spinup_mask(tm, T_SPINUP))                      # post-spin-up steps in a record
Np     = length(pool) * K

locs   = rake_locations(grid, domain)
lin    = _masked_linear_index(domain, grid)
ms     = measSet([meas(l, loc2idx(l, grid), zeros(Float32, 3)) for l in locs])
sp     = [lin[mm.locidx...] for mm in ms.measurements]
any(==(0), sp) && error("sensor outside analysis domain")
obsrows = vec(permutedims(hcat(sp, sp .+ n, sp .+ 2n)))
m      = length(obsrows); M_RAKE[] = m
MVAR   = Matrix{Float32}(Float32(SIGMA^2) * I, 3, 3)
Rsen   = Float64.(build_measurement_covariance(length(locs), MVAR))
regrows = region_rows(make_region(REGION, grid, domain), domain)

@info "bench_runtime: $NAME fold $FOLD  d=$d  m=$m  K=$K  Np=$Np  Ne=$NE  ranks=$RANKS  reps=$REPS  " *
      "julia threads=$(Threads.nthreads())  host=$(gethostname())"

rng = MersenneTwister(20261209)
# Synthetic observation record drawn from the fold's own prior (values only set the Cholesky inputs)
Hfull, _ = obs_operator_and_base_R(ms, basis, domain, MVAR)
Y = Hfull * Float64.(mdl.μ_α0) .+ sqrt(SIGMA^2) .* randn(rng, m, K)

blas_settings = unique([1, NTHR])

# ---------------------------------------------------------------------------
# ROKF family (+ reconstruction): per rank; R_rep loaded one rank at a time (7 GB each)
# ---------------------------------------------------------------------------
function bench_rokf(Φ, basis, mdl, ms, domain, bdir, Hfull, Rsen, Y, regrows, blas_settings, K, d)
Φreg_full = Φ[regrows, :]                                       # offline: region rows of the basis
for r in RANKS
    rep  = load_rep_error_lr(joinpath(bdir, "rep_lr_r$r.jld2"))
    km   = KFModel(mdl, r)
    for nb in blas_settings
        BLAS.set_num_threads(nb)
        # --- per sensor layout ---
        rec!("layout", "rokf", "H", r, bench(() -> build_measurement_operator(ms, basis, domain); reps=min(REPS, 50)))
        rec!("layout", "rokf_rep", "Rrep", r, bench(() -> build_rep_covariance(ms, rep, domain); reps=min(REPS, 50)))
        Rrep = Float64.(build_rep_covariance(ms, rep, domain))
        Hr   = Hfull[:, 1:r]
        rec!("layout", "rokf", "obs_factor", r, bench(() -> StaticObs(Hr, Rsen .+ Rrep)))
        obs_rep   = rank_r_obs(Hfull, Rsen .+ Rrep, mdl.Σ_α0, r; rep=rep)
        obs_norep = StaticObs(Hr, Rsen)
        # --- online, per step: run_filter over the K-step record ÷ K ---
        for (meth, obs) in (("rokf_norep", obs_norep), ("rokf_rep", obs_rep))
            b = bench(() -> run_filter(km, Y, obs); reps=max(REPS ÷ 4, 20))
            rec!("online", meth, "update", r, map(x -> x isa Float64 ? x / K : x, b);
                 note="run_filter over $K steps / $K")
        end
        m0 = KFModel(km.μ0, km.Σ0, zero(km.Q))
        y1 = Y[:, 1:1]
        rec!("online", "rokf_static", "update", r, bench(() -> run_filter(m0, y1, obs_rep));
             note="one-step run_filter from prior")
        # --- reconstruction ---
        α  = Float32.(km.μ0)
        x  = Vector{Float32}(undef, d)
        Φr = Φ[:, 1:r]
        rec!("online", "rokf", "reconstruct_full", r, bench(() -> mul!(x, Φr, α); reps=min(REPS, 50)))
        xr = Vector{Float32}(undef, length(regrows)); Φrr = Φreg_full[:, 1:r]
        rec!("online", "rokf", "reconstruct_region", r, bench(() -> mul!(xr, Φrr, α); reps=min(REPS, 50)))
        # --- matched-output steps, end to end (update + field) ---
        α0, P0, y = km.μ0, km.Σ0, Y[:, 1]
        rec!("online", "rokf_rep", "step_full", r,
             bench(() -> rokf_step!(x, Φr, α0, P0, km.Q, y, obs_rep); reps=min(REPS, 50));
             note="update + Phi_r alpha (d rows)")
        rec!("online", "rokf_rep", "step_region", r,
             bench(() -> rokf_step!(xr, Φrr, α0, P0, km.Q, y, obs_rep); reps=min(REPS, 50));
             note="update + Phi_reg alpha")
        # --- moving sensors: new H and R_rep every step (rows precomputed) ---
        rec!("online", "rokf_rep", "moving_step", r,
             bench(() -> rokf_moving_step(Φ, rep, obsrows, r, Rsen, α0, P0, km.Q, y));
             note="gather H + R_rep rows; gain-form update")
        rec!("online", "rokf_rep", "moving_step_full", r,
             bench(() -> mul!(x, Φr, Float32.(rokf_moving_step(Φ, rep, obsrows, r, Rsen, α0, P0, km.Q, y)));
                   reps=min(REPS, 50));
             note="moving_step + Phi_r alpha (d rows)")
        # --- sensor-count sweep (m/r scaling): random cells, synthetic obs ---
        if r in SWEEP_RANKS
            for ms_ in SWEEP_M
                rows = random_obsrows(domain.n_grid, ms_ ÷ 3)
                Rs   = Matrix{Float64}(SIGMA^2 * I, ms_, ms_)
                Hm   = Float64.(Φ[rows, 1:r])
                Rm   = rep_rows(rep, rows) .+ Rs
                obsm = StaticObs(Hm, Rm)
                Ym   = Hm * km.μ0 .+ SIGMA .* randn(MersenneTwister(SWEEP_SEED), ms_, K)
                b = bench(() -> run_filter(km, Ym, obsm); reps=max(REPS ÷ 4, 20))
                rec!("online", "rokf_rep", "update", r, map(v -> v isa Float64 ? v / K : v, b);
                     m=ms_, note="sweep; run_filter over $K steps / $K")
                rec!("layout", "rokf_rep", "layout_gather", r,
                     bench(() -> StaticObs(Float64.(Φ[rows, 1:r]), rep_rows(rep, rows) .+ Rs); reps=min(REPS, 50));
                     m=ms_, note="sweep; gather H + R_rep rows + factorize")
                rec!("online", "rokf_rep", "moving_step", r,
                     bench(() -> rokf_moving_step(Φ, rep, rows, r, Rs, α0, P0, km.Q, Ym[:, 1]));
                     m=ms_, note="sweep; gather H + R_rep rows; gain-form update")
            end
        end
    end
    GC.gc()
end
end

"One cycled ROKF step from (α, P): predict P + Q, information-form update, then x = Φr α⁺."
function rokf_step!(x, Φr, α, P, Q, y, obs)
    α⁺, _, _, _ = _update_information(α, P + Q, y, obs)
    mul!(x, Φr, Float32.(α⁺))
    return x
end

"R_rep = F_s F_sᵀ + diag(nugget_s) at state rows `rows` (as build_rep_covariance, rows given)."
function rep_rows(rep, rows)
    Fs = Float64.(rep.F[rows, :])
    R  = Fs * Fs'
    @inbounds for (i, j) in enumerate(rows); R[i, i] += rep.nugget[j]; end
    return R
end

"Moving-sensor ROKF step: this step's H = Φ[rows,1:r] and R_rep gathered, gain-form update → α⁺."
function rokf_moving_step(Φ, rep, rows, r, Rsen, α, P, Q, y)
    H = Float64.(Φ[rows, 1:r])
    R = rep_rows(rep, rows) .+ Rsen
    α⁺, _, _, _ = _update_gain(α, P + Q, y, H, R)
    return α⁺
end
bench_rokf(Φ, basis, mdl, ms, domain, bdir, Hfull, Rsen, Y, regrows, blas_settings, K, d)
GC.gc()

# rokf_single: same algebra and shapes as rokf_norep, with the single run's own μ0/Σ0/Q/H
sdir = joinpath(EXP_DIR, "bases", "single_" * SINGLE)
if isfile(joinpath(sdir, "basis.jld2"))
    sb   = load_pod_basis(joinpath(sdir, "basis.jld2")); smdl = load_models(joinpath(sdir, "models.jld2"))
    Hs   = Float64.(build_measurement_operator(ms, sb, domain)); sb = nothing; GC.gc()
    for r in RANKS, nb in blas_settings
        BLAS.set_num_threads(nb)
        kms, obs_s = KFModel(smdl, r), StaticObs(Hs[:, 1:r], Rsen)
        b = bench(() -> run_filter(kms, Y, obs_s); reps=max(REPS ÷ 4, 20))
        rec!("online", "rokf_single", "update", r, map(x -> x isa Float64 ? x / K : x, b);
             note="run_filter over $K steps / $K")
    end
else
    @warn "no single-run basis in $sdir — rokf_single skipped (cost = rokf_norep's)"
end

# ---------------------------------------------------------------------------
# Full-state methods (rank-independent). Shapes as the driver; values synthetic.
# ---------------------------------------------------------------------------
basis = nothing; Φ = nothing; GC.gc()

"One cycle of the driver's EnKF loop body (scripts/paper-experiments-1.jl), in place on E."
function enkf_cycle!(E, BHe, inc, μinc, obsrows, Rsen, Lr, yk, xm, xv, rng)
    d, Ne = size(E); m = length(obsrows)
    for j in 1:Ne
        @views E[:, j] .+= inc[:, 1] .- inc[:, 2] .- μinc       # persistence + a pool increment
    end
    HE  = Float64.(E[obsrows, :])
    hm  = vec(mean(HE; dims=2))
    HAe = HE .- hm
    mul!(BHe, E, Float32.(HAe' ./ (Ne - 1)))
    Sf  = cholesky(Symmetric(HAe * HAe' ./ (Ne - 1) + Rsen))
    dk  = yk .- hm
    nis = dot(dk, Sf \ dk) / m
    ε   = Lr * randn(rng, m, Ne); ε .-= mean(ε; dims=2)
    mul!(E, BHe, Float32.(Sf \ (yk .+ ε .- HE)), true, true)
    Threads.@threads for ch in collect(Iterators.partition(1:d, 1 << 16))
        @inbounds for r in ch
            s = 0.0
            for j in 1:Ne; s += E[r, j]; end
            μ = s / Ne; q = 0.0
            for j in 1:Ne; q += (E[r, j] - μ)^2; end
            xm[r] = μ; xv[r] = q / (Ne - 1)
        end
    end
    return nis
end

"Library step: misfit of all Np pool snapshots at the sensors, then copy the pick's full field."
function library_step!(xo, Ylib, yk, snaps)
    best = 0; bm = Inf32
    @inbounds for i in axes(Ylib, 2)
        s = 0.0f0
        for j in axes(Ylib, 1); s += (Ylib[j, i] - Float32(yk[j]))^2; end
        s < bm && (bm = s; best = i)
    end
    copyto!(xo, snaps)                                          # the pick (one d-vector) from RAM
    return best
end

function bench_enoi(rng, d, m, K, npool, Rsen, y, regrows)
    xbar = randn(rng, Float32, d); Hxb = randn(rng, m)
    Kg = randn(rng, Float32, d, m); x = similar(xbar)
    rec!("online", "enoi", "update", 0,
         bench(() -> (x .= xbar; mul!(x, Kg, Float32.(y .- Hxb), true, true)); reps=min(REPS, 50)))
    # matched outputs: wake region only (gain rows precomputed per layout) …
    Kreg = Kg[regrows, :]; xbreg = xbar[regrows]; xr = similar(xbreg)
    rec!("online", "enoi", "update_region", 0,
         bench(() -> (xr .= xbreg; mul!(xr, Kreg, Float32.(y .- Hxb), true, true)); reps=min(REPS, 50));
         note="K rows of the region only")
    Kreg = nothing; xbreg = nothing
    # … and the r POD coefficients (EnOI projected on the fold modes, as the driver's αe)
    for r in SWEEP_RANKS
        G = randn(rng, r, m); cbar = randn(rng, r); Sinv = inv(Symmetric(Rsen + I))
        rec!("online", "enoi", "update_alpha", r,
             bench(() -> cbar .+ G * (Sinv * (y .- Hxb))); note="c̄ + (ΦᵀBH) S⁻¹ d")
    end
    # gain: BH = Σ_members X_i A_iᵀ/(Np-1) on a row chunk, scaled by d/chunk × members; then BH S⁻¹
    chunk = 1 << 20
    Xc = randn(rng, Float32, chunk, K); Ac = randn(rng, Float32, K, m); Bc = zeros(Float32, chunk, m)
    bBH = bench(() -> mul!(Bc, Xc, Ac, true, true); reps=min(REPS, 20))
    scale = (d / chunk) * npool
    rec!("layout", "enoi", "gain_BH", 0, map(v -> v isa Float64 ? v * scale : v, bBH);
         note="chunk of $chunk rows x $npool members scaled by d/chunk")
    A   = randn(rng, m, 4m); HBH = A * A' ./ 4m
    rec!("layout", "enoi", "gain_solve", 0,
         bench(() -> Kg * Float32.(inv(Symmetric(HBH + Rsen))); reps=min(REPS, 20)))
end

"EnOI full-field update at each sweep m (cost ∝ d·m; values synthetic, one gain alive at a time)."
function bench_enoi_sweep(rng, d)
    for ms_ in SWEEP_M
        ms_ == M_RAKE[] && continue                             # the rake row above is this m
        xbar = randn(rng, Float32, d); Kg = randn(rng, Float32, d, ms_); x = similar(xbar)
        dk   = randn(rng, Float32, ms_)
        rec!("online", "enoi", "update", 0,
             bench(() -> (x .= xbar; mul!(x, Kg, dk, true, true)); reps=min(REPS, 50));
             m=ms_, note="sweep")
        Kg = nothing; GC.gc()
    end
end

function bench_enkf(rng, d, m, obsrows, Rsen, y)
    E    = randn(rng, Float32, d, NE)
    BHe  = Matrix{Float32}(undef, d, m)
    inc  = randn(rng, Float32, d, 2) .* 0.01f0                  # stand-ins for X[:,t+1] - X[:,t]
    μinc = zeros(Float32, d)
    Lr   = cholesky(Symmetric(Rsen)).L
    xm = Vector{Float32}(undef, d); xv = Vector{Float32}(undef, d)
    rec!("online", "enkf", "cycle", 0,
         bench(() -> enkf_cycle!(E, BHe, inc, μinc, obsrows, Rsen, Lr, y, xm, xv, rng); reps=min(REPS, 20));
         note="Ne=$NE")
end

function bench_library(rng, d, m, Np, y)
    Ylib = randn(rng, Float32, m, Np); snap = randn(rng, Float32, d); xo = similar(snap)
    rec!("online", "library", "select_fetch", 0, bench(() -> library_step!(xo, Ylib, y, snap); reps=min(REPS, 50));
         note="fetch from RAM; the library holds Np x d")
end

# each in its own function so its d-sized buffers are freed before the next (peak ≈ one method)
dfs = SMOKE ? min(d, 1 << 22) : d                               # smoke: shapes only, not the paper's d
SMOKE && @warn "smoke: full-state methods timed at d=$dfs, not $d — numbers NOT for the paper"
obsrows_fs = SMOKE ? collect(1:m) : obsrows
for nb in blas_settings
    BLAS.set_num_threads(nb)
    bench_enoi(rng, dfs, m, K, length(pool), Rsen, Y[:, 1], filter(<=(dfs), regrows)); GC.gc()
    bench_enoi_sweep(rng, dfs);                              GC.gc()
    bench_enkf(rng, dfs, m, obsrows_fs, Rsen, Y[:, 1]);      GC.gc()
    bench_library(rng, dfs, m, Np, Y[:, 1]);                 GC.gc()
end

open(io -> write(io, take!(ONLINE)), joinpath(OUT_DIR, "online.csv"), "w")

# ---------------------------------------------------------------------------
# Memory each method must hold ONLINE (Float32 fields, Float64 small matrices), in GB
# ---------------------------------------------------------------------------
gb(x) = x / 1e9
rP = CFG["primary_rank"]
open(joinpath(OUT_DIR, "memory.csv"), "w") do io
    println(io, "method,held_online,gb")
    nreg = length(regrows); q = Int(CFG["rep_q"])
    for r in SWEEP_RANKS
        @printf(io, "rokf_*,\"Φ[:,1:r] for full-field output (r=%d)\",%.3f\n", r, gb(4d * r))
        @printf(io, "rokf_*,\"Φ_reg[:,1:r] for region output (r=%d)\",%.3f\n", r, gb(4nreg * r))
        @printf(io, "rokf_*,\"H, R, r×r state only (sensor-point output, r=%d)\",%.6f\n", r, gb(8 * (m * r + m^2 + 2r^2)))
        @printf(io, "rokf_rep,\"moving sensors: Φ[:,1:r] + R_rep F d×q + nugget (r=%d, q=%d)\",%.3f\n",
                r, q, gb(4d * (r + q + 1)))
    end
    @printf(io, "enoi,\"gain d×m + x̄\",%.3f\n", gb(4d * (m + 1)))
    @printf(io, "enoi,\"region gain + x̄_reg\",%.3f\n", gb(4nreg * (m + 1)))
    @printf(io, "enoi,\"moving sensors: pool anomalies d×Np (gain rebuilt per step)\",%.3f\n", gb(4d * (Np + 1)))
    @printf(io, "enkf,\"ensemble d×Ne + BHᵀ d×m + pool increments d×Np (driver's forecast)\",%.3f\n",
            gb(4d * (NE + m + Np)))
    @printf(io, "library,\"all pool snapshots d×Np\",%.3f\n", gb(4d * Np))
end

# ---------------------------------------------------------------------------
# Offline: FastEddy runs (sacct) and fold offline products (fold_info.toml)
# ---------------------------------------------------------------------------
function sacct_elapsed_s(job)
    s = try strip(read(`sacct -j $job -X -n -o Elapsed`, String)) catch; "" end
    isempty(s) && return NaN
    s = split(s)[1]
    days = occursin('-', s) ? parse(Int, split(s, '-')[1]) : 0
    hms  = parse.(Int, split(occursin('-', s) ? split(s, '-')[2] : s, ':'))
    return 86400days + 3600hms[1] + 60hms[2] + hms[3]
end
open(joinpath(OUT_DIR, "offline.csv"), "w") do io
    println(io, "item,id,seconds,resource")
    for id in vcat(MEMBERS, "truth")
        logs = filter(f -> occursin(r"^FastEddy_\d+\.log$", f),
                      readdir(joinpath(ENSEMBLE_DIR, "member_$id", "log"); join=false))
        for f in logs
            job = match(r"\d+", f).match
            @printf(io, "fasteddy_member,%s,%.0f,1 GPU\n", id, sacct_elapsed_s(job))
        end
    end
    for f in sort(readdir(joinpath(EXP_DIR, "folds")))
        fi = joinpath(EXP_DIR, "folds", f, "fold_info.toml")
        isfile(fi) || continue
        t = get(TOML.parsefile(fi), "timings_s", Dict())
        haskey(t, "offline") && @printf(io, "fold_offline_basis_sigma_rep,%s,%.1f,92 CPU\n", f, t["offline"])
    end
end

# ---------------------------------------------------------------------------
# Summary: primary rank, all-thread BLAS
# ---------------------------------------------------------------------------
@info "wrote $(OUT_DIR)/{online,offline,memory}.csv"
println("\n==== online per-step cost (median, primary rank r=$rP where rank-dependent) ====")
for line in readlines(joinpath(OUT_DIR, "online.csv"))[2:end]
    f = split(line, ",")
    (f[1] == "online" && (f[4] == string(rP) || f[4] == "0") && f[5] == string(M_RAKE[])) || continue
    @printf("  %-12s %-20s blas=%-3s %12.3e s\n", f[2], f[3], f[6], parse(Float64, f[8]))
end
off = readlines(joinpath(OUT_DIR, "offline.csv"))[2:end]
fe  = [parse(Float64, split(l, ",")[3]) for l in off if startswith(l, "fasteddy_member")]
fo  = [parse(Float64, split(l, ",")[3]) for l in off if startswith(l, "fold_offline")]
fe = filter(!isnan, fe)
isempty(fe) || @printf("\n  FastEddy: %d runs, median %.1f h each, total %.0f GPU-h\n",
                       length(fe), median(fe) / 3600, sum(fe) / 3600)
isempty(fo) || @printf("  Fold offline (basis+Σ0/Q+RepErrorLR, all ranks): median %.2f h × 92 CPU over %d folds\n",
                       median(fo) / 3600, length(fo))
