# bench_offline.jl
# cgf cego6160@colorado.edu 12.15.26
#
# OFFLINE cost of ROKF vs EnOI, stage by stage, on ONE fold's real pool (companion to
# bench_runtime.jl, which times the online steps). The fold driver's fold_info [timings_s].offline
# lumps POD + Σ0/Q + RepErrorLR for all 8 ranks; this splits it, and times EnOI's offline/per-layout
# work on the real member cache instead of a scaled synthetic block.
#
#   julia --threads=92 scripts/bench_offline.jl [config.toml] [fold] [--smoke] [--all-ranks]
#   sbatch slurm/bench_offline.sh [config.toml] [fold] [--smoke] [--all-ranks]
# --smoke     3 pool members × 10 snapshots → runtime_smoke/ (code check only, ~10 GB)
# --all-ranks also time RepErrorLR for the config's full rank list in one call (the driver's path)
#
# Stages (wall-clock seconds, BLAS on all job CPUs as the fold driver; one run each unless noted):
#   shared   cache_load         pool members' masked snapshots into RAM (both methods need it)
#   rokf     pod_basis          compute_pod_streaming: Gram pass + eigen + modes (L = max rank)
#   rokf     prior_Q            get_prior_and_process_noise (μ0, Σ0, Q)
#   rokf     rep_error          build_rep_error_lowrank for ONE rank (inner LOO bases + 2 residual
#                               passes): the cost of deploying at that rank, per BENCH_REP_RANKS
#   rokf     rep_error_all      (--all-ranks) every config rank in one call, as the driver does
#   enoi     pool_mean          x̄ over the pool
#   enoi     HBH                pool at the sensors: Yens, HA, HBH          (per layout)
#   enoi     BH                 BH = Σ_i X_i HA_iᵀ/(Np−1), the driver's loop (per layout; 3 reps)
#   enoi     gain               K = BH (HBH + R)⁻¹                         (per layout; 3 reps)
#   enoi     moving_step        sensors move every step → no precomputed gain: ensemble-space update
#                               x = x̄ + A w, w = (HA)ᵀ S⁻¹ d/(Np−1), a pass over the whole d×Np pool
#                               (the cheapest exact moving-sensor EnOI; 3 reps)
# EnOI stages run at m = 45 (rake) and at the random-sensor sweep m of bench_runtime.jl (same seed).
#
# Products are NOT saved (nothing in bases/ is touched). Output:
#   results/<tag>/<name>/runtime/offline_stages.csv  (method,stage,rank,m,seconds,cpus,note)
# Memory (lowvar, fold 00): 11-member cache ≈ 432 GB + Gram/inner bases/R_rep ≈ 60 GB + largest
# EnOI BH (d × 180 Float32) 26 GB → ≈ 520 GB; request 752G as the fold driver.
using TOML, LinearAlgebra, Random, Statistics, JLD2, Printf, Dates

const POS_ARGS = filter(a -> !startswith(a, "--"), ARGS)
const CFG_PATH = abspath(get(POS_ARGS, 1, joinpath(@__DIR__, "configs", "paper-experiments-1.toml")))
const CFG      = TOML.parsefile(CFG_PATH)
ENV["SESP_ENSEMBLE"] = CFG["ensemble"]
include(joinpath(@__DIR__, "paths.jl"))
include(joinpath(SRC_DIR, "kf_adapters.jl"))
include(joinpath(SRC_DIR, "experiment.jl"))     # T_SPINUP, MARGIN_M, rake_locations

const NAME      = CFG["name"]
const MEMBERS   = String.(CFG["members"])
const FOLD      = String(get(POS_ARGS, 2, "00"))
const SMOKE     = "--smoke" in ARGS
const ALL_RANKS = "--all-ranks" in ARGS
const RANKS     = sort(Int.(CFG["ranks"]))
const RMAX      = maximum(RANKS)
const PRANK     = Int(CFG["primary_rank"])
const REP_Q     = Int(CFG["rep_q"])
const SIGMA     = Float64(first(CFG["sigmas"]))
const BENCH_REP_RANKS = SMOKE ? [2] : sort(unique([4, PRANK]))
const SWEEP_M   = SMOKE ? Int[] : [15, 180]        # rake (45) always; the rest as bench_runtime.jl
const SWEEP_SEED = 20261215                         # = bench_runtime.jl
const NCPU      = parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Threads.nthreads())))
const EXP_DIR   = joinpath(RESULTS_DIR, NAME)
const OUT_DIR   = joinpath(EXP_DIR, SMOKE ? "runtime_smoke" : "runtime"); mkpath(OUT_DIR)
const OUT_CSV   = joinpath(OUT_DIR, "offline_stages.csv")
BLAS.set_num_threads(NCPU)

const IO_CSV = open(OUT_CSV, "w"); println(IO_CSV, "method,stage,rank,m,seconds,cpus,note")
function rec!(method, stage, r, m, s; note="")
    @printf(IO_CSV, "%s,%s,%d,%d,%.2f,%d,%s\n", method, stage, r, m, s, NCPU, note); flush(IO_CSV)
    @info @sprintf("  %-6s %-14s r=%2d m=%3d  %10.2f s  %s", method, stage, r, m, s, note); flush(stderr)
end
timed(f) = (t0 = time(); y = f(); (y, time() - t0))
"Median wall-clock of `reps` calls after one warm-up (for the per-layout EnOI stages)."
function med(f; reps=3)
    f(); GC.gc()
    return median([(t0 = time(); f(); time() - t0) for _ in 1:reps])
end
"Observation rows ([u;v;w] per sensor) of `ns` distinct random cells — identical to bench_runtime.jl."
function random_obsrows(n, ns; seed=SWEEP_SEED)
    p = sort(randperm(MersenneTwister(seed + ns), n)[1:ns])
    return vec(permutedims(hcat(p, p .+ n, p .+ 2n)))
end

# ---------------------------------------------------------------------------
# Members, geometry
# ---------------------------------------------------------------------------
config = load_ensemble_config(CONFIG_PATH; include_ids=MEMBERS)
if SMOKE        # first 10 post-spin-up snapshots of 3 pool members (as the driver's n_snap cut)
    cutm(m) = (keep = findall(t -> t >= T_SPINUP, m.sim_times)[1:10];
               MemberInfo(m.id, m.output_dir, m.met_dir_deg, m.U_g_ms, m.V_g_ms,
                          m.files[keep], m.timesteps[keep], m.sim_times[keep]))
    config = EnsembleConfig(config.n_members, cutm.(config.prior_members), cutm(config.truth_member))
end
grid   = load_grid(config.prior_members[1].files[1])
domain = AnalysisDomain(grid; margin_m=MARGIN_M)
n, d   = domain.n_grid, domain.state_dim
pool_members = [m for m in config.prior_members if m.id != FOLD]
SMOKE && (pool_members = pool_members[1:3])
pool   = [m.id for m in pool_members]
lin    = _masked_linear_index(domain, grid)
sp     = [lin[loc2idx(l, grid)...] for l in rake_locations(grid, domain)]
rake   = vec(permutedims(hcat(sp, sp .+ n, sp .+ 2n)))
layouts = vcat([("rake", rake)], [("random", random_obsrows(n, m ÷ 3)) for m in SWEEP_M])
@info "bench_offline: $NAME fold $FOLD  d=$d  pool=$pool  cpus=$NCPU  rep ranks=$BENCH_REP_RANKS  " *
      "host=$(gethostname())  smoke=$SMOKE"

# ---------------------------------------------------------------------------
# Shared: member cache
# ---------------------------------------------------------------------------
cache, t = timed(() -> load_member_cache(pool_members, domain; t_spinup=T_SPINUP))
K  = size(cache[pool[1]], 2)
Np = length(pool) * K
rec!("shared", "cache_load", 0, 0, t; note="$(length(pool)) members x $K snapshots from disk")

# ---------------------------------------------------------------------------
# EnOI (fast; first, so its numbers survive if a long ROKF stage dies)
# ---------------------------------------------------------------------------
function enoi_pool_mean(cache, pool, d, Np)
    xbar = zeros(Float32, d)
    for id in pool; xbar .+= vec(sum(cache[id]; dims=2)); end
    return xbar ./= Np
end
"The driver's per-layout EnOI products (scripts/paper-experiments-1.jl)."
function enoi_HBH(cache, pool, rows, Np)
    Yens = Float64.(reduce(hcat, [cache[id][rows, :] for id in pool]))
    Hxb  = vec(mean(Yens; dims=2)); HA = Yens .- Hxb
    return Hxb, HA, HA * HA' ./ (Np - 1)
end
function enoi_BH!(BH, cache, pool, HA, K, Np)
    fill!(BH, 0)
    for (i, id) in enumerate(pool)
        mul!(BH, cache[id], Float32.(HA[:, (i-1)*K+1:i*K]' ./ (Np - 1)), true, true)
    end
    return BH
end
"Moving sensors: ensemble-space EnOI step, x = x̄ + A w with A the pool anomalies (never formed)."
function enoi_moving_step!(x, cache, pool, xbar, rows, Rs, y, K, Np)
    Hxb, HA, HBH = enoi_HBH(cache, pool, rows, Np)
    S = cholesky(Symmetric(HBH + Rs))
    w = Float32.(HA' * (S \ (y .- Hxb)) ./ (Np - 1))            # (Np,)
    x .= xbar .* (1 - sum(w))                                   # A w = Σ_i X_i w_i − x̄ Σ w
    for (i, id) in enumerate(pool)
        mul!(x, cache[id], view(w, (i-1)*K+1:i*K), true, true)
    end
    return x
end

xbar, t = timed(() -> enoi_pool_mean(cache, pool, d, Np))
rec!("enoi", "pool_mean", 0, 0, t)
x = similar(xbar)
for (lname, rows) in layouts
    m  = length(rows)
    Rs = Matrix{Float64}(SIGMA^2 * I, m, m)
    y  = randn(MersenneTwister(SWEEP_SEED), m)
    rec!("enoi", "HBH", 0, m, med(() -> enoi_HBH(cache, pool, rows, Np)); note=lname)
    Hxb, HA, HBH = enoi_HBH(cache, pool, rows, Np)
    BH = zeros(Float32, d, m)
    rec!("enoi", "BH", 0, m, med(() -> enoi_BH!(BH, cache, pool, HA, K, Np)); note="$lname; driver loop")
    gr = SMOKE ? min(d, 1 << 22) : d                            # smoke: BH + K don't fit in 16G
    Kg = Matrix{Float32}(undef, gr, m)                          # in place: no d×m garbage per rep
    rec!("enoi", "gain", 0, m, med(() -> mul!(Kg, view(BH, 1:gr, :), Float32.(inv(Symmetric(HBH + Rs)))));
         note=SMOKE ? "$lname; SMOKE: first $gr rows only" : lname)
    BH = nothing; Kg = nothing; GC.gc()
    rec!("enoi", "moving_step", 0, m, med(() -> enoi_moving_step!(x, cache, pool, xbar, rows, Rs, y, K, Np));
         note="$lname; ensemble-space x̄ + A w; full field")
end
xbar = nothing; x = nothing; GC.gc()

# ---------------------------------------------------------------------------
# ROKF: POD basis, Σ0/Q, rep error per rank
# ---------------------------------------------------------------------------
L = SMOKE ? min(RMAX, Np - 1) : RMAX
(basis, gram), t = timed(() -> compute_pod_streaming(pool_members, grid, domain; L, t_spinup=T_SPINUP,
                                                    truth_id=FOLD, cache))
rec!("rokf", "pod_basis", L, 0, t; note="Gram + eigen + modes")
_, t = timed(() -> get_prior_and_process_noise(basis))
rec!("rokf", "prior_Q", L, 0, t)
for r in BENCH_REP_RANKS
    GC.gc()
    rep, t = timed(() -> build_rep_error_lowrank(basis, pool_members, domain; gram, cache, ranks=[r],
                                                 q=REP_Q, t_spinup=T_SPINUP))
    rec!("rokf", "rep_error", r, 0, t; note="one rank: inner LOO bases + 2 residual passes")
    rep = nothing
end
if ALL_RANKS
    GC.gc()
    _, t = timed(() -> build_rep_error_lowrank(basis, pool_members, domain; gram, cache, ranks=RANKS,
                                               q=REP_Q, t_spinup=T_SPINUP))
    rec!("rokf", "rep_error_all", RMAX, 0, t; note="ranks $(join(RANKS, ' ')) in one call (driver path)")
end
close(IO_CSV)
@info "wrote $OUT_CSV"
