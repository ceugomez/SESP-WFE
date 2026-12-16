# nullspace_r10.jl — one-off (2026-12-08): what a rank-r ensemble POD basis cannot represent, and
# whether the representation-error model predicts it. Motivates R_rep in the paper.
#
#   julia --threads=4 oneoff/nullspace_r10_2026-12-08/nullspace_r10.jl [fold=04] [r=10]
#
# Leave-one-out: the basis and the RepErrorLR come from paper-experiments-1's cached fold
# products (pool = the other 11 lowvar members); member <fold> is the unseen truth. For truth
# snapshots x_k (every STRIDE-th post-spin-up snapshot) it forms the null-space component
#     n_k = (I − Φ_r Φ_rᵀ) x_k
# and writes horizontal slices (z AGL = 10, 50, 100 m, the rake heights) of
#   truth_spd, proj_spd   horizontal speed of x_k and Φ_r Φ_rᵀ x_k at SHOW_STEP
#   null_mag              |n_k| (3 components) at SHOW_STEP
#   null_rms              sqrt(mean_k |n_k|²): realised null-space magnitude over time
#   rep_std               sqrt(Σ_c diag R_rep): the rep model's predicted magnitude (pool-built)
# plus per-sensor/component RMS of n_k vs the model std (sensors.csv). Streams snapshots one at a
# time: peak memory ≈ RepErrorLR F (7.5 GB, freed) or Φ_r + accumulators (~3 GB).
ENV["SESP_ENSEMBLE"] = "ensemble-lowvar"
include(joinpath(@__DIR__, "..", "..", "scripts", "paths.jl"))
include(joinpath(SRC_DIR, "kf_adapters.jl"))
include(joinpath(SRC_DIR, "experiment.jl"))
using JLD2, NCDatasets, Statistics, LinearAlgebra, Printf, TOML

const FOLD      = get(ARGS, 1, "04")
const R         = parse(Int, get(ARGS, 2, "10"))
const STRIDE    = 4                     # every 4th snapshot (24 s) for the time statistics
const SHOW_STEP = 134                   # instantaneous panels: mid-record
const ZS        = Float32[10, 50, 100]
const OUT       = @__DIR__
const BDIR      = joinpath(RESULTS_DIR, "paper-experiments-1", "bases", FOLD)

config = load_ensemble_config(CONFIG_PATH)
tm     = resolve_member(config, FOLD)
grid   = load_grid(tm.files[1])
domain = AnalysisDomain(grid; margin_m=MARGIN_M)
n, d   = domain.n_grid, domain.state_dim

# ---- rep model variance per state row (then drop F) ----
@info "loading RepErrorLR r=$R"; flush(stderr)
rep = load_rep_error_lr(joinpath(BDIR, "rep_lr_r$R.jld2"))
rep.rank == R || error("rep rank $(rep.rank) ≠ $R")
FOLD in rep.member_ids && error("fold $FOLD is in the rep-error pool: leakage")
repvar = Vector{Float64}(undef, d)
for ch in Iterators.partition(1:d, 1 << 20)
    repvar[ch] .= vec(sum(abs2, Float64.(view(rep.F, ch, :)); dims=2)) .+ rep.nugget[ch]
end
rep = nothing; GC.gc()

# ---- basis: keep only Φ_r ----
@info "loading basis"; flush(stderr)
basis = load_pod_basis(joinpath(BDIR, "basis.jld2"))
FOLD in basis.member_ids && error("fold $FOLD is in the basis pool: leakage")
pool = basis.member_ids
Φ = basis.modes[:, 1:R]
basis = nothing; GC.gc()

# ---- slices (as the driver's make_slices) and sensors ----
lin  = _masked_linear_index(domain, grid)
topo = grid.zPos[:, :, 1]
slices = map(ZS) do z
    p = [lin[i, j, argmin(abs.(grid.zPos[i, j, :] .- (topo[i, j] + z)))] for i in 1:grid.Nx, j in 1:grid.Ny]
    valid = findall(>(0), vec(p))
    (valid=valid, cells=vec(p)[valid])
end
cx, cy, cz = grid.xPos[domain.mask], grid.yPos[domain.mask], grid.zPos[domain.mask]
locs = rake_locations(grid, domain)
scell = [argmin((cx .- l[1]) .^ 2 .+ (cy .- l[2]) .^ 2 .+ (cz .- l[3]) .^ 2) for l in locs]
region = make_region("wake", grid, domain)

# ---- stream truth snapshots ----
files = tm.files[_spinup_mask(tm, T_SPINUP)]
K  = length(files)
ks = sort(unique([collect(1:STRIDE:K); SHOW_STEP]))
ss = zeros(Float64, d)                  # Σ_k n_k² per row
energy_tot = 0.0; energy_null = 0.0
show = nothing
for (i, k) in enumerate(ks)
    x  = load_snapshot(files[k], domain)
    px = Φ * (Φ' * x)
    nk = x .- px
    ss .+= Float64.(nk) .^ 2
    global energy_tot  += sum(abs2, Float64.(x))
    global energy_null += sum(abs2, Float64.(nk))
    k == SHOW_STEP && (global show = (x=x, px=px, nk=nk))
    i % 10 == 0 && (@info "  snapshot $i/$(length(ks))"; flush(stderr))
end
nk_used = length(ks)
nullvar = ss ./ nk_used

hspd(x, c) = sqrt.(x[c] .^ 2 .+ x[c .+ n] .^ 2)
mag3(v, c) = sqrt.(v[c] .+ v[c .+ n] .+ v[c .+ 2n])          # v holds squares / variances

f = joinpath(OUT, "nullspace_fold$(FOLD)_r$(R).nc")
isfile(f) && rm(f)
NCDataset(f, "c") do ds
    defDim(ds, "x", grid.Nx); defDim(ds, "y", grid.Ny); defDim(ds, "zlev", length(ZS))
    defDim(ds, "sensor", length(locs)); defDim(ds, "xyz", 3)
    defVar(ds, "xPos", Float32, ("x", "y"))[:, :] = grid.xPos[:, :, 1]
    defVar(ds, "yPos", Float32, ("x", "y"))[:, :] = grid.yPos[:, :, 1]
    defVar(ds, "topo", Float32, ("x", "y"))[:, :] = topo
    defVar(ds, "z_agl", Float32, ("zlev",))[:] = ZS
    defVar(ds, "sensor_xyz", Float32, ("sensor", "xyz"))[:, :] = permutedims(reduce(hcat, locs))
    for (nm, fn) in (("truth_spd", c -> hspd(show.x, c)), ("proj_spd", c -> hspd(show.px, c)),
                     ("null_mag", c -> sqrt.(show.nk[c] .^ 2 .+ show.nk[c .+ n] .^ 2 .+ show.nk[c .+ 2n] .^ 2)),
                     ("null_rms", c -> mag3(nullvar, c)), ("rep_std", c -> mag3(repvar, c)))
        v = defVar(ds, nm, Float32, ("x", "y", "zlev"); fillvalue=NaN32)
        for (iz, s) in enumerate(slices)
            a = fill(NaN32, grid.Nx * grid.Ny)
            a[s.valid] = Float32.(fn(s.cells))
            v[:, :, iz] = reshape(a, grid.Nx, grid.Ny)
        end
    end
    ds.attrib["fold"] = FOLD; ds.attrib["rank"] = R; ds.attrib["pool"] = join(pool, " ")
    ds.attrib["show_step"] = SHOW_STEP; ds.attrib["n_time"] = nk_used; ds.attrib["stride"] = STRIDE
    ds.attrib["region_description"] = region.description
    ds.attrib["truth_dir_deg"] = Float64(tm.met_dir_deg); ds.attrib["truth_speed"] = Float64(hypot(tm.U_g_ms, tm.V_g_ms))
    ds.attrib["null_energy_frac"] = energy_null / energy_tot
end
@info "wrote $f"

open(joinpath(OUT, "sensors_fold$(FOLD)_r$(R).csv"), "w") do io
    println(io, "sensor,x_m,y_m,z_m,comp,null_rms,rep_std")
    for (i, p) in enumerate(scell), (c, comp) in enumerate(("u", "v", "w"))
        row = p + (c - 1) * n
        @printf(io, "%d,%.1f,%.1f,%.1f,%s,%.6g,%.6g\n", i, locs[i][1], locs[i][2], locs[i][3], comp,
                sqrt(nullvar[row]), sqrt(repvar[row]))
    end
end
regrows = region_rows(region, domain)
@info @sprintf("fold %s r=%d: null-space energy fraction %.2e (of total, mean flow incl.); domain RMS |n| %.3f, model %.3f; wake RMS |n| %.3f, model %.3f m/s (3-comp magnitude)",
               FOLD, R, energy_null / energy_tot,
               sqrt(3mean(nullvar)), sqrt(3mean(repvar)),
               sqrt(3mean(view(nullvar, regrows))), sqrt(3mean(view(repvar, regrows))))
