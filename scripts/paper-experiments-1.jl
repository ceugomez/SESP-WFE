# paper-experiments-1.jl
# cgf cego6160@colorado.edu 11.20.26
#
# THE lowvar paper experiment set: leave-one-member-out comparison of field estimators for the
# wake, with every input fixed by a TOML config (scripts/configs/paper-experiments-1.toml).
#
#   julia --threads=32 scripts/paper-experiments-1.jl <config.toml> [fold[,fold...]] [--only=m1,m2]
#   sbatch slurm/paper-experiments-1.sh <config.toml>      (SLURM array: one fold per task)
#
# Fold selection: [fold] argument (comma list allowed) > SLURM_ARRAY_TASK_ID (index into the
# config's folds; tasks past the end exit cleanly) > every fold in sequence.
#
# Add-on mode (--only=<methods>): run only the listed methods on folds whose main run already
# finished (fold bases must be cached), and write steps_<m>.csv / bins_<m>.csv / coeffs_<m>.csv /
# fold_info_<m>.toml beside the main outputs instead of overwriting them. pod_oracle and field
# snapshots are skipped (the main run has them). The member cache is loaded only if a listed
# method needs the pool. Used to add rokf_single to folds run before it existed (2026-12-08):
#   sbatch --array=0 slurm/paper-experiments-1.sh <cfg> 00,01,02 --only=rokf_single
#
# Per fold f (truth = member f; prior pool = the other configured members):
#   offline  POD basis (L = max rank) + Σ0/Q from the pool; RepErrorLR per rank (nested LOO over
#            the pool, src/reperror.jl). Cached in bases/<f>/ and reused when their inputs match.
#   online   for every sensor set × σ (same NOISE_SEED draws, so σ levels are paired):
#              rokf_rep, rokf_norep, rokf_static (per rank), enoi, enkf, library, obs_mean, prior_mean
#            rokf_static = rokf_rep with no cycling: every step analyzed from the prior (μ0, Σ0)
#            alone (static gappy-POD regression + R_rep); isolates what the sequential update buys.
#            plus pod_oracle (projection of the truth onto the leading r modes: the rank-r floor).
#            rokf_single = the same filter as rokf_norep (R = R_sensor) but basis, μ0, Σ0 and Q all
#            from ONE run (config `single_member`, default the nature run forced at the forcing-
#            distribution mean): the ROM one would regress from a single deterministic forecast.
#            Paired with rokf_norep it isolates what building the basis from the ensemble buys.
#            Fold-independent, so built once (bases/single_<id>/). Its coefficients/covariance are
#            mapped onto the fold modes (α_f = ΦᵀΦ_s α) for coeffs.csv and NEES.
#   scoring  identical for every method: per-step RMSE over the full analysis domain and the
#            scoring region (src/regions.jl), per distance-to-nearest-sensor bin; spread (the
#            method's own variance where it has one: ROKF = in-subspace ΦPΦᵀ + the rep model's
#            unrepresented variance for rokf_rep; EnOI = diag Pa; EnKF = ensemble variance;
#            prior = diag B); NIS; NEES in the leading-r POD-coefficient space (every method's
#            estimate projected on the same fold modes; covariance projected likewise).
#
# Output layout (results/<tag>/<name>/, figures by viz/paper_experiments_1_figures.py):
#   config.toml                      the config of the most recent run
#   bases/<f>/                       basis.jld2, models.jld2, rep_lr_r<r>.jld2, spectrum.csv, meta.toml
#   bases/single_<id>/               basis.jld2, models.jld2, spectrum.csv, meta.toml (rokf_single)
#   folds/<f>/config.toml            the config this fold was run with
#   folds/<f>/fold_info.toml         truth forcing, pool, git commit, host, timings
#   folds/<f>/steps.csv              long table: sensors,sigma,rank,method,step,... (see STEP_HDR)
#   folds/<f>/bins.csv               RMSE / spread by distance to nearest sensor, over all steps
#   folds/<f>/coeffs.csv             leading POD coefficients: estimate, σ, truth
#   folds/<f>/fields/snap_<sensors>_s<σ×100>.nc   top-down slices (snapshot_folds only)
# Rank-independent methods (everything except rokf_* and pod_oracle) are repeated for every rank
# in steps.csv/bins.csv: their RMSE is the same, their NEES uses that rank's coefficient block.
using TOML, LinearAlgebra, Random, Statistics, JLD2, NCDatasets, Printf, Dates

const POS_ARGS = filter(a -> !startswith(a, "--"), ARGS)
const ONLY     = String[String(x) for a in ARGS if startswith(a, "--only=") for x in split(a[8:end], ",")]
const CFG_PATH = abspath(get(POS_ARGS, 1, joinpath(@__DIR__, "configs", "paper-experiments-1.toml")))
const CFG      = TOML.parsefile(CFG_PATH)
ENV["SESP_ENSEMBLE"] = CFG["ensemble"]          # before paths.jl, which reads it
include(joinpath(@__DIR__, "paths.jl"))
include(joinpath(SRC_DIR, "kf_adapters.jl"))
include(joinpath(SRC_DIR, "experiment.jl"))     # T_SPINUP, MARGIN_M, NOISE_SEED, sensors, regions

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
const NAME        = CFG["name"]
const MEMBERS     = String.(CFG["members"])
const FOLDS       = CFG["folds"] == "all" ? MEMBERS : String.(CFG["folds"])
const N_SNAP      = Int(CFG["n_snap"])
const SIGMAS      = Float64.(CFG["sigmas"])
const SENSORS     = Symbol.(CFG["sensors"])
const ENS_MAX_OBS = Int(get(CFG, "ens_max_obs", 200))
const RANKS       = sort(Int.(CFG["ranks"]))
const RMAX        = maximum(RANKS)
const PRANK       = Int(CFG["primary_rank"])
const REP_Q       = Int(CFG["rep_q"])
const REGION      = String(CFG["region"])
const METHODS     = String.(CFG["methods"])
const ENKF_NE     = Int(CFG["enkf_ne"])
const ENKF_SEED   = Int(CFG["enkf_seed"])
const DIST_BINS   = Float64.(CFG["dist_bins_m"])
const SNAP_FOLDS  = String.(CFG["snapshot_folds"])
const SNAP_STEPS  = Int.(CFG["snapshot_steps"])
const SNAP_Z      = Float32.(CFG["snapshot_z_agl"])
const SINGLE_MEMBER = String(get(CFG, "single_member", "truth"))   # run behind rokf_single
const N_COEFF_OUT = 10                                  # modes written to coeffs.csv
const ROWCHUNK    = 1 << 20

const KNOWN_METHODS = ["rokf_rep", "rokf_norep", "rokf_static", "rokf_single", "enoi", "enkf", "library",
                       "obs_mean", "prior_mean"]
const ROKF_ENS      = ("rokf_rep", "rokf_norep", "rokf_static")   # ROKF variants on the fold basis
all(in(KNOWN_METHODS), METHODS) || error("unknown method(s) $(setdiff(METHODS, KNOWN_METHODS))")
all(in(KNOWN_METHODS), ONLY)    || error("unknown --only method(s) $(setdiff(ONLY, KNOWN_METHODS))")
const ADDON       = !isempty(ONLY)                      # add-on mode: see header
const METHODS_RUN = ADDON ? ONLY : METHODS
const SUF         = ADDON ? "_" * join(ONLY, "+") : ""  # output-file suffix in add-on mode
const NEED_POOL   = any(in(METHODS_RUN), ("prior_mean", "enoi", "enkf", "library"))
PRANK in RANKS || error("primary_rank $PRANK not in ranks $RANKS")
all(in(MEMBERS), filter(!=("truth"), FOLDS)) || error("folds $(FOLDS) not all in members")
issorted(DIST_BINS) && DIST_BINS[1] == 0 || error("dist_bins_m must start at 0 and increase")

const EXP_DIR = joinpath(RESULTS_DIR, NAME)
mkpath(EXP_DIR)
cp(CFG_PATH, joinpath(EXP_DIR, "config.toml"); force=true)
BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "8")))
@info "paper-experiments: $NAME  config=$CFG_PATH  out=$EXP_DIR  threads=$(Threads.nthreads())"

git_commit() = try
    strip(read(`git -C $PKG_ROOT rev-parse --short HEAD`, String)) *
        (isempty(read(`git -C $PKG_ROOT status --porcelain -- src scripts`, String)) ? "" : "+dirty")
catch
    "unknown"
end

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
"Which rows (stacked [u;v;w] state) are in the scoring region and which distance bin each is in."
struct RowInfo
    inreg   :: BitVector
    rowbin  :: Vector{Int8}
    regrows :: Vector{Int}
    binrows :: Vector{Vector{Int}}
end
nbins(ri::RowInfo) = length(ri.binrows)

"Per-step SSE accumulators: full domain, region, distance bins."
struct Acc
    full :: Vector{Float64}
    reg  :: Vector{Float64}
    bin  :: Matrix{Float64}
end
Acc(nb::Int, K::Int) = Acc(zeros(K), zeros(K), zeros(nb, K))

# b: (|ch| × |ks|) estimate rows `ch` for steps `ks`; X: truth (d × K)
function _accum!(acc::Acc, b::AbstractMatrix{Float32}, X::AbstractMatrix{Float32}, ch, ks, ri::RowInfo)
    nb = nbins(ri)
    Threads.@threads for kk in eachindex(ks)
        k = ks[kk]; sf = 0.0; sr = 0.0; sb = zeros(nb)
        @inbounds for (ii, r) in enumerate(ch)
            e = Float64(b[ii, kk]) - Float64(X[r, k]); e2 = e * e
            sf += e2
            ri.inreg[r] && (sr += e2)
            sb[ri.rowbin[r]] += e2
        end
        acc.full[k] += sf; acc.reg[k] += sr
        @views acc.bin[:, k] .+= sb
    end
end

"Score est = x0 + G·D (x0 = nothing → 0) at every step, chunked over rows."
function score_linear(x0, G::AbstractMatrix{Float32}, D::AbstractMatrix, X, ri::RowInfo)
    d, K = size(X)
    acc = Acc(nbins(ri), K)
    Df  = Float32.(D)
    buf = Matrix{Float32}(undef, ROWCHUNK, K)
    for ch in Iterators.partition(1:d, ROWCHUNK)
        b = view(buf, 1:length(ch), :)
        mul!(b, view(G, ch, :), Df)
        isnothing(x0) || (b .+= view(x0, ch))
        _accum!(acc, b, X, ch, 1:K, ri)
    end
    return acc
end

"Score one step's full estimate vector x at step k."
score_col!(acc::Acc, k::Int, x::AbstractVector{Float32}, X, ri::RowInfo) =
    _accum!(acc, reshape(x, :, 1), X, 1:length(x), [k], ri)

"Mean of a per-row variance over full / region / each bin → (full, region, bins) std."
function spread_of(v::AbstractVector, ri::RowInfo)
    sf = sqrt(max(mean(Float64, v), 0.0))
    sr = sqrt(max(mean(Float64, view(v, ri.regrows)), 0.0))
    sb = [isempty(rows) ? NaN : sqrt(max(mean(Float64, view(v, rows)), 0.0)) for rows in ri.binrows]
    return sf, sr, sb
end

"NEES of coefficient error e under covariance P (r × r), per dimension."
function nees_r(e::AbstractVector, P::AbstractMatrix)
    C = cholesky(Symmetric(Matrix{Float64}(P)); check=false)
    issuccess(C) || return NaN
    return dot(e, C \ e) / length(e)
end

# ---------------------------------------------------------------------------
# Method results → table rows
# ---------------------------------------------------------------------------
# One method's outcome on one (sensors, σ) case. α/σα are coefficient estimates on the leading
# modes (rows 1:nα), Pα(k) their covariance at step k (nothing → no NEES); spreads are std (m/s).
struct MethodOut
    method :: String
    rank   :: Int                       # filter rank for rokf_*/pod_oracle, 0 = rank-independent
    acc    :: Acc
    sp_full :: Vector{Float64}          # (K,)
    sp_reg  :: Vector{Float64}          # (K,)
    sp_bin  :: Matrix{Float64}          # (nbin, K), std per bin; NaN if none
    nis    :: Vector{Float64}           # (K,) NaN if none
    α      :: Union{Matrix{Float64},Nothing}
    σα     :: Union{Matrix{Float64},Nothing}
    Pα     :: Union{Function,Nothing}
    member :: Vector{String}            # library pick per step ("" otherwise)
end

const STEP_HDR = "fold,sensors,sigma,rank,method,step,time,rmse_full,rmse_region,spread_full," *
                 "spread_region,nis,nees,library_member"
const BIN_HDR  = "fold,sensors,sigma,rank,method,bin_lo_m,bin_hi_m,n_rows,rmse,spread"
const COEF_HDR = "fold,sensors,sigma,rank,method,step,time,mode,alpha,sigma_alpha,truth"

function write_method!(io_s, io_b, io_c, fold, sens, σ, mo::MethodOut, ranks_out, a_truth, times,
                       d, ri::RowInfo)
    K  = length(mo.acc.full)
    nr = length(ri.regrows)
    nb = nbins(ri)
    for r in ranks_out
        for k in 1:K
            nees = (isnothing(mo.Pα) || isnothing(mo.α)) ? NaN :
                   nees_r(mo.α[1:r, k] .- a_truth[1:r, k], mo.Pα(k)[1:r, 1:r])
            @printf(io_s, "%s,%s,%g,%d,%s,%d,%g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%s\n", fold, sens, σ, r,
                    mo.method, k, times[k], sqrt(mo.acc.full[k] / d), sqrt(mo.acc.reg[k] / (nr)),
                    mo.sp_full[k], mo.sp_reg[k], mo.nis[k], nees, mo.member[k])
        end
        for b in 1:nb
            nrow = length(ri.binrows[b])
            rm   = nrow == 0 ? NaN : sqrt(sum(view(mo.acc.bin, b, :)) / (nrow * K))
            sp   = sqrt(mean(abs2, view(mo.sp_bin, b, :)))
            @printf(io_b, "%s,%s,%g,%d,%s,%g,%g,%d,%.6g,%.6g\n", fold, sens, σ, r, mo.method,
                    DIST_BINS[b], DIST_BINS[b+1], nrow, rm, sp)
        end
    end
    if !isnothing(mo.α)
        nm = min(N_COEFF_OUT, size(mo.α, 1))
        for k in 1:K, i in 1:nm
            @printf(io_c, "%s,%s,%g,%d,%s,%d,%g,%d,%.8g,%.8g,%.8g\n", fold, sens, σ, mo.rank, mo.method,
                    k, times[k], i, mo.α[i, k], isnothing(mo.σα) ? NaN : mo.σα[i, k], a_truth[i, k])
        end
    end
    flush(io_s); flush(io_b); flush(io_c)
end

"""
    run_static(model, Y, obs) -> KFHistory

Static (non-sequential) counterpart of run_filter: each step k is analyzed independently from
the prior N(μ0, Σ0) with y_k alone, i.e. per-step gappy-POD regression with the same H and R.
Implemented as K one-step run_filter calls with Q = 0, so the update algebra is THE filter's.
"""
function run_static(model::KFModel, Y::AbstractMatrix, obs::ObsModel)
    m0 = KFModel(model.μ0, model.Σ0, zero(model.Q))
    hs = [run_filter(m0, Y[:, k:k], obs) for k in axes(Y, 2)]
    return KFHistory(reduce(hcat, [h.α_pred for h in hs]), cat([h.P_pred for h in hs]...; dims=3),
                     reduce(hcat, [h.α_post for h in hs]), cat([h.P_post for h in hs]...; dims=3),
                     reduce(hcat, [h.innov for h in hs]), reduce(vcat, [h.chi2 for h in hs]),
                     hs[1].m, hs[1].form)
end

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
sensor_locs(s::Symbol, grid, domain) = s === :rake  ? rake_locations(grid, domain) :
                                       s === :dense ? dense_lattice_locations(grid, domain) :
                                       error("unknown sensor set $s")

# Top-down slices at fixed height AGL (as run_partial_kf.jl): rows of u,v,w + the (i,j) cells.
function make_slices(grid::GridInfo, domain::AnalysisDomain, zs)
    lin  = _masked_linear_index(domain, grid)
    n    = domain.n_grid
    topo = grid.zPos[:, :, 1]
    map(zs) do z
        p = [lin[i, j, argmin(abs.(grid.zPos[i, j, :] .- (topo[i, j] + z)))]
             for i in 1:grid.Nx, j in 1:grid.Ny]
        valid = findall(>(0), vec(p))
        pv    = vec(p)[valid]
        (z=z, valid=valid, rows=[pv, pv .+ n, pv .+ 2n])
    end
end

function to2d(vals::AbstractVector, valid, grid::GridInfo)
    a = fill(NaN32, grid.Nx * grid.Ny)
    a[valid] = vals
    return reshape(a, grid.Nx, grid.Ny)
end

# ---------------------------------------------------------------------------
# Offline: basis, models, rep-error per fold (cached)
# ---------------------------------------------------------------------------
function fold_offline(fold, pool_members, cache, grid, domain)
    dir  = joinpath(EXP_DIR, "bases", fold); mkpath(dir)
    meta = Dict("pool" => [m.id for m in pool_members], "n_snap" => N_SNAP, "L" => RMAX,
                "ranks" => RANKS, "rep_q" => REP_Q, "margin_m" => Float64(MARGIN_M),
                "t_spinup" => T_SPINUP, "ensemble" => CFG["ensemble"])
    files = [joinpath(dir, "basis.jld2"), joinpath(dir, "models.jld2"),
             [joinpath(dir, "rep_lr_r$r.jld2") for r in RANKS]...]
    mfile = joinpath(dir, "meta.toml")
    if all(isfile, files) && isfile(mfile) && TOML.parsefile(mfile) == meta
        @info "fold $fold: reusing offline products in $dir"
        basis = load_pod_basis(files[1]); mdl = load_models(files[2])
        rep   = Dict(r => load_rep_error_lr(joinpath(dir, "rep_lr_r$r.jld2")) for r in RANKS)
        return basis, mdl, rep
    end
    ADDON && error("fold $fold: no cached offline products matching $meta in $dir — add-on mode " *
                   "(--only) needs the fold's main run first")
    @info "fold $fold: building basis (L=$RMAX) + RepErrorLR (ranks $RANKS, q=$REP_Q) on pool $(meta["pool"])"
    basis, gram = compute_pod_streaming(pool_members, grid, domain; L=RMAX, t_spinup=T_SPINUP,
                                        truth_id=fold, spectrum_csv=joinpath(dir, "spectrum.csv"), cache)
    basis.L == RMAX || error("fold $fold: basis has only $(basis.L) modes < $RMAX")
    mdl = get_prior_and_process_noise(basis)
    rep = build_rep_error_lowrank(basis, pool_members, domain; gram, cache, ranks=RANKS, q=REP_Q,
                                  t_spinup=T_SPINUP)
    save_pod_basis(basis, files[1]); save_models(mdl, files[2])
    for r in RANKS; save_rep_error_lr(rep[r], joinpath(dir, "rep_lr_r$r.jld2")); end
    open(io -> TOML.print(io, meta), mfile, "w")
    return basis, mdl, rep
end

"""
    single_offline(config, grid, domain) -> (basis=PODBasis, mdl=models)

Basis for rokf_single: uncentered POD (L = RMAX) of ONE run's post-spin-up snapshots
(SINGLE_MEMBER), with μ0, Σ0 and Q from that run's own coefficient statistics, exactly as
get_prior_and_process_noise does for a pool (here M = 1): the ROM one would regress from a single
deterministic forecast. Independent of the fold, so built once and cached in bases/single_<id>/.
"""
function single_offline(config, grid, domain)
    sm    = resolve_member(config, SINGLE_MEMBER)
    dir   = joinpath(EXP_DIR, "bases", "single_" * SINGLE_MEMBER); mkpath(dir)
    meta  = Dict("member" => SINGLE_MEMBER, "met_dir_deg" => Float64(sm.met_dir_deg),
                 "speed_ms" => Float64(hypot(sm.U_g_ms, sm.V_g_ms)), "n_snap" => N_SNAP, "L" => RMAX,
                 "margin_m" => Float64(MARGIN_M), "t_spinup" => T_SPINUP, "ensemble" => CFG["ensemble"])
    files = [joinpath(dir, "basis.jld2"), joinpath(dir, "models.jld2")]
    mfile = joinpath(dir, "meta.toml")
    if all(isfile, files) && isfile(mfile) && TOML.parsefile(mfile) == meta
        @info "rokf_single: reusing single-run basis in $dir"
        return (basis=load_pod_basis(files[1]), mdl=load_models(files[2]))
    end
    @info "rokf_single: building single-run basis (L=$RMAX) from member $SINGLE_MEMBER " *
          "($(sm.met_dir_deg)°, $(round(meta["speed_ms"], digits=3)) m/s)"
    basis, _ = compute_pod_streaming([sm], grid, domain; L=RMAX, t_spinup=T_SPINUP,
                                     truth_id="single_" * SINGLE_MEMBER,
                                     spectrum_csv=joinpath(dir, "spectrum.csv"))
    basis.L == RMAX || error("single-run basis has only $(basis.L) modes < $RMAX")
    mdl = get_prior_and_process_noise(basis)
    save_pod_basis(basis, files[1]); save_models(mdl, files[2])
    open(io -> TOML.print(io, meta), mfile, "w")
    return (basis=basis, mdl=mdl)
end

# ---------------------------------------------------------------------------
# One fold
# ---------------------------------------------------------------------------
function run_fold(fold::String, config::EnsembleConfig, grid, domain, cache, single)
    t_start = now()
    timings = Dict{String,Float64}()
    tic = time()
    lap!(name) = (timings[name] = round(time() - tic; digits=1); tic = time())

    tm    = resolve_member(config, fold)
    pool_members = [m for m in config.prior_members if m.id != fold]
    pool  = [m.id for m in pool_members]
    n, d  = domain.n_grid, domain.state_dim
    fdir  = joinpath(EXP_DIR, "folds", fold); mkpath(joinpath(fdir, "fields"))
    cp(CFG_PATH, joinpath(fdir, "config$SUF.toml"); force=true)
    @info "================ fold $fold: truth forcing $(tm.met_dir_deg)° " *
          "$(round(hypot(tm.U_g_ms, tm.V_g_ms), digits=3)) m/s; pool $pool ================"

    basis, mdl, rep = fold_offline(fold, pool_members, cache, grid, domain)
    lap!("offline")

    truth_U = haskey(cache, fold) ? cache[fold] : load_member_snapshots(tm; t_spinup=T_SPINUP, domain)
    times   = tm.sim_times[_spinup_mask(tm, T_SPINUP)]
    K       = length(times)
    Φ       = basis.modes                                   # (d × RMAX), orthonormal
    a_truth = Float64.(Φ' * truth_U)                        # (RMAX × K) oracle coefficients
    region  = make_region(REGION, grid, domain)
    regrows = region_rows(region, domain)
    inreg   = falses(d); inreg[regrows] .= true
    G_reg   = Float64.(Φ[regrows, :]' * Φ[regrows, :])      # tr(P_r G_reg[1:r,1:r]) = Σ_reg diag ΦPΦᵀ
    repvar  = Dict(r => vec(sum(abs2, rep[r].F; dims=2)) .+ rep[r].nugget for r in RANKS)  # unrepresented var

    # ---- pool moments (sensor-independent; only for methods that use the pool) ----
    if NEED_POOL
    all(size(cache[id], 2) == K for id in pool) || error("pool members and truth differ in length")
    Np    = length(pool) * K
    xbar  = zeros(Float32, d)
    for id in pool; xbar .+= vec(sum(cache[id]; dims=2)); end
    xbar ./= Np
    varB  = zeros(Float64, d)
    for id in pool
        X = cache[id]
        Threads.@threads for ch in collect(Iterators.partition(1:d, 1 << 16))
            @inbounds for t in 1:K, r in ch
                v = Float64(X[r, t]) - Float64(xbar[r]); varB[r] += v * v
            end
        end
    end
    varB ./= (Np - 1)
    Cpool = Float64.(reduce(hcat, [Φ' * cache[id] for id in pool]))   # (RMAX × Np)
    cbar  = vec(mean(Cpool; dims=2))
    ΦBΦ   = (Cpool .- cbar) * (Cpool .- cbar)' ./ (Np - 1)
    μinc  = zeros(Float32, d)                                         # EnKF forecast increments
    for id in pool; μinc .+= (view(cache[id], :, K) .- view(cache[id], :, 1)); end
    μinc ./= length(pool) * (K - 1)
    incr  = [(id, t) for id in pool for t in 1:K-1]
    end

    # ---- single-run basis (rokf_single): geometry in its own modes + map onto the fold modes ----
    if !isnothing(single)
        Φs     = single.basis.modes                             # (d × RMAX), orthonormal
        Gs_reg = Float64.(Φs[regrows, :]' * Φs[regrows, :])
        Tfs    = Float64.(Φ' * Φs)                              # (RMAX × RMAX): α_f = Tfs α_s
    end

    slices  = (fold in SNAP_FOLDS && !ADDON) ? make_slices(grid, domain, SNAP_Z) : nothing
    snapk   = sort(unique(filter(<=(K), SNAP_STEPS)))
    U4      = unpack_to_NCfield(truth_U, times, grid, domain)        # full-grid copy for the sampler
    lin     = _masked_linear_index(domain, grid)
    cx, cy, cz = grid.xPos[domain.mask], grid.yPos[domain.mask], grid.zPos[domain.mask]
    lap!("setup")

    io_s = open(joinpath(fdir, "steps$SUF.csv"), "w");  println(io_s, STEP_HDR)
    io_b = open(joinpath(fdir, "bins$SUF.csv"), "w");   println(io_b, BIN_HDR)
    io_c = open(joinpath(fdir, "coeffs$SUF.csv"), "w"); println(io_c, COEF_HDR)

    for sens in SENSORS
        locs = sensor_locs(sens, grid, domain)
        ns, m = length(locs), 3length(locs)
        Random.seed!(NOISE_SEED)
        seq0 = get_static_measurement_sequence(U4, grid, locs, domain, ns, sensor_mvar(), [1])
        sp   = [lin[mm.locidx...] for mm in seq0[1].measurements]
        any(==(0), sp) && error("sensor outside analysis domain")
        obsrows = vec(permutedims(hcat(sp, sp .+ n, sp .+ 2n)))      # [u;v;w] per sensor

        # distance-to-nearest-sensor bins
        dmin = fill(Inf32, n)
        Threads.@threads for p in 1:n
            @inbounds for s in sp
                dd = sqrt((cx[p] - cx[s])^2 + (cy[p] - cy[s])^2 + (cz[p] - cz[s])^2)
                dd < dmin[p] && (dmin[p] = dd)
            end
        end
        cellbin = Int8[clamp(searchsortedlast(DIST_BINS, dmin[p]), 1, length(DIST_BINS) - 1) for p in 1:n]
        rowbin  = vcat(cellbin, cellbin, cellbin)
        binrows = [findall(==(Int8(b)), rowbin) for b in 1:length(DIST_BINS)-1]
        ri      = RowInfo(inreg, rowbin, regrows, binrows)
        nb      = nbins(ri)
        G_bin   = [Float64.(Φ[rows, :]' * Φ[rows, :]) for rows in binrows]
        Gs_bin  = isnothing(single) ? nothing : [Float64.(Φs[rows, :]' * Φs[rows, :]) for rows in binrows]
        repvar_bin = Dict(r => [isempty(rows) ? 0.0 : mean(Float64, view(repvar[r], rows)) for rows in binrows]
                          for r in RANKS)

        # EnOI / EnKF need d × m gain matrices
        ens_ok = m <= ENS_MAX_OBS
        ens_ok || any(in(("enoi", "enkf")), METHODS_RUN) &&
            @warn "sensors=$sens: $m obs > ens_max_obs=$ENS_MAX_OBS — skipping enoi/enkf"
        if ens_ok && any(in(("enoi", "enkf")), METHODS_RUN)
            Yens = Float64.(reduce(hcat, [cache[id][obsrows, :] for id in pool]))   # (m × Np)
            Hxb  = vec(mean(Yens; dims=2))
            HA   = Yens .- Hxb
            HBH  = HA * HA' ./ (Np - 1)
            BH   = zeros(Float32, d, m)
            for (i, id) in enumerate(pool)
                mul!(BH, cache[id], Float32.(HA[:, (i-1)*K+1:i*K]' ./ (Np - 1)), true, true)
            end
            ΦBH  = Float64.(Φ' * BH)                                        # (RMAX × m)
        end

        for σ in SIGMAS
            @info "---- fold $fold  sensors=$sens ($m obs)  σ=$σ ----"; flush(stderr)
            MVAR = Matrix{Float32}(Float32(σ^2) * I, 3, 3)
            Random.seed!(NOISE_SEED)
            seq  = get_static_measurement_sequence(U4, grid, locs, domain, ns, MVAR, collect(1:K))
            Y    = observation_matrix(seq)
            Rsen = Float64.(build_measurement_covariance(ns, MVAR))
            outs = MethodOut[]
            nanK = fill(NaN, K); nanB = fill(NaN, nb, K); noM = fill("", K)
            snaps = Dict{String,Array{Float32,5}}()          # method => (Nx,Ny,nz,nsnap,3)
            want_snap = !isnothing(slices)
            newsnap() = fill(NaN32, grid.Nx, grid.Ny, length(SNAP_Z), length(snapk), 3)
            function put_snap!(name, si, c, vals)            # vals for slice si, component c
                A = get!(newsnap, snaps, name)
                for (is, k) in enumerate(snapk)
                    A[:, :, si, is, c] = to2d(vals(k), slices[si].valid, grid)
                end
            end
            if want_snap
                for (si, s) in enumerate(slices), c in 1:3
                    put_snap!("truth", si, c, k -> truth_U[s.rows[c], k])
                end
            end

            # ---- pod_oracle + ROKF per rank ----
            for r in RANKS
                Φr = view(Φ, :, 1:r)
                ADDON || push!(outs, MethodOut("pod_oracle", r, score_linear(nothing, Φ[:, 1:r], a_truth[1:r, :], truth_U, ri),
                                               nanK, nanK, nanB, nanK, nothing, nothing, nothing, noM))
                if want_snap && r == PRANK
                    for (si, s) in enumerate(slices), c in 1:3
                        put_snap!("pod_oracle", si, c, k -> Φ[s.rows[c], 1:r] * Float32.(a_truth[1:r, k]))
                    end
                end
                for meth in filter(in(ROKF_ENS), METHODS_RUN)
                    withrep = meth in ("rokf_rep", "rokf_static")     # static uses the same R_rep
                    Hfull, R_base = obs_operator_and_base_R(seq[1], basis, domain, MVAR;
                                                            rep = withrep ? rep[r] : nothing)
                    # rep: rank-matched RepErrorLR, no tail clutter; norep: R_sensor only, no tail clutter
                    obs = withrep ? rank_r_obs(Hfull, R_base, mdl.Σ_α0, r; rep=rep[r]) :
                                    StaticObs(Hfull[:, 1:r], Rsen)
                    res = meth == "rokf_static" ? run_static(KFModel(mdl, r), Y, obs) :
                                                  run_filter(KFModel(mdl, r), Y, obs)
                    α   = res.α_post
                    acc = score_linear(nothing, Φ[:, 1:r], α, truth_U, ri)
                    rvr = withrep ? mean(Float64, view(repvar[r], regrows)) : 0.0
                    rvf = withrep ? mean(Float64, repvar[r]) : 0.0
                    P   = res.P_post
                    spf = [sqrt(tr(P[:, :, k]) / d + rvf) for k in 1:K]
                    spr = [sqrt(max(sum(P[:, :, k] .* G_reg[1:r, 1:r]), 0.0) / length(regrows) + rvr) for k in 1:K]
                    spb = [isempty(binrows[b]) ? NaN :
                           sqrt(max(sum(P[:, :, k] .* G_bin[b][1:r, 1:r]), 0.0) / length(binrows[b]) +
                                (withrep ? repvar_bin[r][b] : 0.0)) for b in 1:nb, k in 1:K]
                    σα  = reduce(hcat, [sqrt.(max.(diag(P[:, :, k]), 0.0)) for k in 1:K])
                    push!(outs, MethodOut(meth, r, acc, spf, spr, spb, nis(res), α, σα,
                                          k -> P[:, :, k], noM))
                    @info @sprintf("  %-10s r=%2d  RMSE full %.4f region %.4f | spread region %.4f | NIS %.2f | min eig R %.4f",
                                   meth, r, mean(sqrt.(acc.full ./ d)), mean(sqrt.(acc.reg ./ length(regrows))),
                                   mean(spr), mean(nis(res)), eigmin(Symmetric(obs.R))); flush(stderr)
                    if want_snap && r == PRANK
                        for (si, s) in enumerate(slices), c in 1:3
                            put_snap!(meth, si, c, k -> Φ[s.rows[c], 1:r] * Float32.(α[:, k]))
                        end
                        if meth == "rokf_rep"   # posterior std of u, v (in-subspace + unrepresented)
                            for (si, s) in enumerate(slices), c in 1:2
                                Ps = Float64.(Φ[s.rows[c], 1:r])
                                put_snap!(meth * "_std", si, c,
                                          k -> Float32.(sqrt.(max.(vec(sum((Ps * P[:, :, k]) .* Ps; dims=2)) .+
                                                                    repvar[r][s.rows[c]], 0.0))))
                            end
                        end
                    end
                end
            end

            # ---- rokf_single: the rokf_norep filter on the single-run basis ----
            # try/catch: a failure here must not cost a ~34 h fold (the other methods still write).
            if !isnothing(single) && "rokf_single" in METHODS_RUN
                try
                    Hs, _ = obs_operator_and_base_R(seq[1], single.basis, domain, MVAR)
                    for r in RANKS
                        res = run_filter(KFModel(single.mdl, r), Y, StaticObs(Hs[:, 1:r], Rsen))
                        α   = res.α_post
                        P   = res.P_post
                        acc = score_linear(nothing, Φs[:, 1:r], α, truth_U, ri)
                        spf = [sqrt(max(tr(P[:, :, k]), 0.0) / d) for k in 1:K]
                        spr = [sqrt(max(sum(P[:, :, k] .* Gs_reg[1:r, 1:r]), 0.0) / length(regrows)) for k in 1:K]
                        spb = [isempty(binrows[b]) ? NaN :
                               sqrt(max(sum(P[:, :, k] .* Gs_bin[b][1:r, 1:r]), 0.0) / length(binrows[b]))
                               for b in 1:nb, k in 1:K]
                        Tr  = Tfs[:, 1:r]                                    # single → fold modes
                        αf  = Tr * α
                        Pf  = [Tr * P[:, :, k] * Tr' for k in 1:K]
                        σαf = reduce(hcat, [sqrt.(max.(diag(Pf[k]), 0.0)) for k in 1:K])
                        push!(outs, MethodOut("rokf_single", r, acc, spf, spr, spb, nis(res), αf, σαf,
                                              k -> Pf[k], noM))
                        @info @sprintf("  %-11s r=%2d  RMSE full %.4f region %.4f | spread region %.4f | NIS %.2f",
                                       "rokf_single", r, mean(sqrt.(acc.full ./ d)),
                                       mean(sqrt.(acc.reg ./ length(regrows))), mean(spr), mean(nis(res)))
                        flush(stderr)
                        if want_snap && r == PRANK
                            for (si, s) in enumerate(slices), c in 1:3
                                put_snap!("rokf_single", si, c, k -> Φs[s.rows[c], 1:r] * Float32.(α[:, k]))
                            end
                        end
                    end
                catch err
                    @error "fold $fold sensors=$sens σ=$σ: rokf_single failed; continuing without it" exception=(err, catch_backtrace())
                end
            end

            # ---- prior mean (climatology) ----
            if "prior_mean" in METHODS_RUN
                acc = score_linear(xbar, zeros(Float32, d, 1), zeros(1, K), truth_U, ri)
                f, rr, bb = spread_of(varB, ri)
                push!(outs, MethodOut("prior_mean", 0, acc, fill(f, K), fill(rr, K), repeat(bb, 1, K), nanK,
                                      repeat(Float64.(Φ' * xbar), 1, K), repeat(sqrt.(diag(ΦBΦ)), 1, K),
                                      k -> ΦBΦ, noM))
                if want_snap
                    for (si, s) in enumerate(slices), c in 1:3
                        put_snap!("prior_mean", si, c, k -> xbar[s.rows[c]])
                    end
                end
            end

            # ---- EnOI (unlocalized, static) ----
            if ens_ok && "enoi" in METHODS_RUN
                Sinv = inv(Symmetric(HBH + Rsen))
                Kg   = BH * Float32.(Sinv)                                      # (d × m)
                Dinn = Y .- Hxb
                acc  = score_linear(xbar, Kg, Dinn, truth_U, ri)
                diagPa = zeros(Float64, d)
                Threads.@threads for ch in collect(Iterators.partition(1:d, 1 << 16))
                    @inbounds for r in ch
                        s = 0.0
                        for j in 1:m; s += Float64(Kg[r, j]) * Float64(BH[r, j]); end
                        diagPa[r] = varB[r] - s
                    end
                end
                f, rr, bb = spread_of(max.(diagPa, 0.0), ri)
                nisv = [dot(Dinn[:, k], Sinv * Dinn[:, k]) / m for k in 1:K]
                αe   = Float64.(Φ' * xbar) .+ ΦBH * Sinv * Dinn
                Pαe  = Matrix(Symmetric(ΦBΦ - ΦBH * Sinv * ΦBH'))
                push!(outs, MethodOut("enoi", 0, acc, fill(f, K), fill(rr, K), repeat(bb, 1, K), nisv, αe,
                                      repeat(sqrt.(max.(diag(Pαe), 0.0)), 1, K), k -> Pαe, noM))
                @info @sprintf("  %-10s       RMSE full %.4f region %.4f | spread region %.4f | NIS %.2f", "enoi",
                               mean(sqrt.(acc.full ./ d)), mean(sqrt.(acc.reg ./ length(regrows))), rr, mean(nisv))
                if want_snap
                    for (si, s) in enumerate(slices), c in 1:3
                        put_snap!("enoi", si, c, k -> xbar[s.rows[c]] .+ Kg[s.rows[c], :] * Float32.(Dinn[:, k]))
                    end
                end
                Kg = nothing; GC.gc()
            end

            # ---- EnKF (cycled, perturbed obs, unlocalized, full state) ----
            if ens_ok && "enkf" in METHODS_RUN
                rng  = MersenneTwister(ENKF_SEED)
                allc = [(id, t) for id in pool for t in 1:K]
                init = ENKF_NE <= Np ? allc[randperm(rng, Np)[1:ENKF_NE]] : allc[rand(rng, 1:Np, ENKF_NE)]
                E    = Matrix{Float32}(undef, d, ENKF_NE)
                for (j, (id, t)) in enumerate(init); E[:, j] = view(cache[id], :, t); end
                BHe  = Matrix{Float32}(undef, d, m)
                Lr   = cholesky(Symmetric(Rsen)).L
                acc  = Acc(nb, K)
                spf = zeros(K); spr = zeros(K); spb = zeros(nb, K); nisv = zeros(K)
                αk = zeros(RMAX, K); σk = zeros(RMAX, K); Pk = zeros(RMAX, RMAX, K)
                xm = Vector{Float32}(undef, d); xv = Vector{Float32}(undef, d)
                for k in 1:K
                    if k > 1
                        for j in 1:ENKF_NE
                            id, t = incr[rand(rng, eachindex(incr))]
                            X = cache[id]
                            @views E[:, j] .+= X[:, t+1] .- X[:, t] .- μinc
                        end
                    end
                    HE  = Float64.(E[obsrows, :])
                    hm  = vec(mean(HE; dims=2))
                    HAe = HE .- hm
                    mul!(BHe, E, Float32.(HAe' ./ (ENKF_NE - 1)))
                    Sf  = cholesky(Symmetric(HAe * HAe' ./ (ENKF_NE - 1) + Rsen))
                    dk  = Y[:, k] .- hm
                    nisv[k] = dot(dk, Sf \ dk) / m
                    ε   = Lr * randn(rng, m, ENKF_NE); ε .-= mean(ε; dims=2)
                    mul!(E, BHe, Float32.(Sf \ (Y[:, k] .+ ε .- HE)), true, true)
                    Threads.@threads for ch in collect(Iterators.partition(1:d, 1 << 16))
                        @inbounds for r in ch
                            s = 0.0
                            for j in 1:ENKF_NE; s += E[r, j]; end
                            μ = s / ENKF_NE; q = 0.0
                            for j in 1:ENKF_NE; q += (E[r, j] - μ)^2; end
                            xm[r] = μ; xv[r] = q / (ENKF_NE - 1)
                        end
                    end
                    score_col!(acc, k, xm, truth_U, ri)
                    f, rr, bb = spread_of(xv, ri)
                    spf[k] = f; spr[k] = rr; spb[:, k] = bb
                    Ce = Float64.(Φ' * E)                                    # (RMAX × Ne)
                    αk[:, k] = vec(mean(Ce; dims=2))
                    Pk[:, :, k] = cov(Ce; dims=2)
                    σk[:, k] = sqrt.(max.(diag(Pk[:, :, k]), 0.0))
                    if want_snap && k in snapk
                        is = findfirst(==(k), snapk)
                        A  = get!(newsnap, snaps, "enkf")
                        for (si, s) in enumerate(slices), c in 1:3
                            A[:, :, si, is, c] = to2d(xm[s.rows[c]], s.valid, grid)
                        end
                    end
                end
                push!(outs, MethodOut("enkf", 0, acc, spf, spr, spb, nisv, αk, σk, k -> Pk[:, :, k], noM))
                @info @sprintf("  %-10s       RMSE full %.4f region %.4f | spread region %.4f | NIS %.2f", "enkf",
                               mean(sqrt.(acc.full ./ d)), mean(sqrt.(acc.reg ./ length(regrows))), mean(spr), mean(nisv))
                E = nothing; BHe = nothing; GC.gc()
            end

            # ---- library: per step, the pool member whose snapshot best fits the obs ----
            if "library" in METHODS_RUN
                acc  = Acc(nb, K); pick = Vector{String}(undef, K); αl = zeros(RMAX, K)
                for k in 1:K
                    mis = [sum(abs2, Float64.(view(cache[id], obsrows, k)) .- view(Y, :, k)) for id in pool]
                    i   = argmin(mis); pick[k] = pool[i]
                    score_col!(acc, k, view(cache[pool[i]], :, k), truth_U, ri)
                    αl[:, k] = Cpool[:, (i-1)*K + k]
                end
                push!(outs, MethodOut("library", 0, acc, nanK, nanK, nanB, nanK, αl, nothing, nothing, pick))
                @info @sprintf("  %-10s       RMSE full %.4f region %.4f | picks %s", "library",
                               mean(sqrt.(acc.full ./ d)), mean(sqrt.(acc.reg ./ length(regrows))),
                               join(sort(unique(pick)), " "))
                if want_snap
                    for (si, s) in enumerate(slices), c in 1:3
                        put_snap!("library", si, c, k -> cache[pick[k]][s.rows[c], k])
                    end
                end
            end

            # ---- obs_mean: per step, per component mean of the observations, uniform field ----
            if "obs_mean" in METHODS_RUN
                acc = Acc(nb, K); αo = zeros(RMAX, K); x = Vector{Float32}(undef, d)
                Φsum = [vec(sum(Float64.(view(Φ, (c-1)*n+1:c*n, :)); dims=1)) for c in 1:3]
                cmean = zeros(3, K)
                for k in 1:K
                    for c in 1:3
                        cmean[c, k] = mean(view(Y, c:3:m, k))
                        x[(c-1)*n+1:c*n] .= Float32(cmean[c, k])
                    end
                    score_col!(acc, k, x, truth_U, ri)
                    αo[:, k] = sum(cmean[c, k] .* Φsum[c] for c in 1:3)
                end
                push!(outs, MethodOut("obs_mean", 0, acc, nanK, nanK, nanB, nanK, αo, nothing, nothing, noM))
                if want_snap
                    for (si, s) in enumerate(slices), c in 1:3
                        put_snap!("obs_mean", si, c, k -> fill(Float32(cmean[c, k]), length(s.valid)))
                    end
                end
            end

            # ---- write ----
            for mo in outs
                write_method!(io_s, io_b, io_c, fold, String(sens), σ, mo, mo.rank == 0 ? RANKS : [mo.rank],
                              a_truth, times, d, ri)
            end
            if want_snap
                f = joinpath(fdir, "fields", @sprintf("snap_%s_s%03d.nc", sens, round(Int, 100σ)))
                isfile(f) && rm(f)
                NCDataset(f, "c") do ds
                    defDim(ds, "x", grid.Nx); defDim(ds, "y", grid.Ny)
                    defDim(ds, "zlev", length(SNAP_Z)); defDim(ds, "snap", length(snapk))
                    defDim(ds, "sensor", ns); defDim(ds, "xyz", 3)
                    defVar(ds, "xPos", Float32, ("x", "y"))[:, :] = grid.xPos[:, :, 1]
                    defVar(ds, "yPos", Float32, ("x", "y"))[:, :] = grid.yPos[:, :, 1]
                    defVar(ds, "topo", Float32, ("x", "y"))[:, :] = grid.zPos[:, :, 1]
                    defVar(ds, "z_agl", Float32, ("zlev",))[:] = SNAP_Z
                    defVar(ds, "step", Int32, ("snap",))[:] = snapk
                    defVar(ds, "time", Float32, ("snap",))[:] = times[snapk]
                    defVar(ds, "sensor_xyz", Float32, ("sensor", "xyz"))[:, :] = permutedims(reduce(hcat, locs))
                    for (nm, A) in snaps, (c, comp) in enumerate(("u", "v", "w"))
                        all(isnan, view(A, :, :, :, :, c)) && continue
                        defVar(ds, "$(nm)_$(comp)", Float32, ("x", "y", "zlev", "snap"); fillvalue=NaN32)[:, :, :, :] =
                            A[:, :, :, :, c]
                    end
                    ds.attrib["fold"] = fold; ds.attrib["sensors"] = String(sens); ds.attrib["sigma"] = σ
                    ds.attrib["rank"] = PRANK; ds.attrib["region"] = REGION
                end
                @info "wrote $f"
            end
            GC.gc()
        end
        lap!("online_$sens")
    end
    close(io_s); close(io_b); close(io_c)
    U4 = nothing; GC.gc()

    info = Dict("fold" => fold, "truth_met_dir_deg" => tm.met_dir_deg,
                "truth_speed_ms" => hypot(tm.U_g_ms, tm.V_g_ms), "pool" => pool,
                "region" => REGION, "region_description" => region.description,
                "region_cells" => n_cells(region), "domain_cells" => n,
                "git_commit" => git_commit(), "host" => gethostname(), "julia" => string(VERSION),
                "started" => string(t_start), "finished" => string(now()),
                "timings_s" => timings, "config" => CFG_PATH)
    ADDON && (info["only_methods"] = METHODS_RUN)
    !isnothing(single) && (info["single_member"] = SINGLE_MEMBER)
    open(io -> TOML.print(io, info), joinpath(fdir, "fold_info$SUF.toml"), "w")
    @info "fold $fold done in $(round(sum(values(timings))/60, digits=1)) min → $fdir"
end

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
folds_to_run = if length(POS_ARGS) >= 2
    String.(split(POS_ARGS[2], ","))
elseif haskey(ENV, "SLURM_ARRAY_TASK_ID")
    i = parse(Int, ENV["SLURM_ARRAY_TASK_ID"]) + 1
    i <= length(FOLDS) || (@info "array task $(i-1) ≥ $(length(FOLDS)) folds — nothing to do"; exit(0))
    [FOLDS[i]]
else
    FOLDS
end
@info "folds to run: $folds_to_run"

config = load_ensemble_config(CONFIG_PATH; include_ids=MEMBERS)
length(config.prior_members) == length(MEMBERS) ||
    error("ensemble config has $(length(config.prior_members)) of the $(length(MEMBERS)) configured members")
if N_SNAP > 0
    cutm(m) = (keep = findall(t -> t >= T_SPINUP, m.sim_times);
               length(keep) >= N_SNAP || error("member $(m.id): only $(length(keep)) post-spin-up snapshots < n_snap=$N_SNAP");
               keep = keep[1:N_SNAP];
               MemberInfo(m.id, m.output_dir, m.met_dir_deg, m.U_g_ms, m.V_g_ms,
                          m.files[keep], m.timesteps[keep], m.sim_times[keep]))
    config = EnsembleConfig(config.n_members, cutm.(config.prior_members), cutm(config.truth_member))
end
grid   = load_grid(config.prior_members[1].files[1])
domain = AnalysisDomain(grid; margin_m=MARGIN_M)
# single-run basis first (transient load of one run), so its memory is freed before the cache
single = "rokf_single" in METHODS_RUN ? single_offline(config, grid, domain) : nothing
GC.gc()
# every member once; add-on mode without pool methods needs only each fold's truth (read per fold)
cache  = (ADDON && !NEED_POOL) ? SnapshotCache() :
         load_member_cache(config.prior_members, domain; t_spinup=T_SPINUP)
for f in folds_to_run
    run_fold(f, config, grid, domain, cache, single)
    GC.gc()
end
@info "=== $NAME: done ($(length(folds_to_run)) fold(s)) ==="
