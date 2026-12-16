# wake_yz.jl — one-off (2026-12-15): y–z cross-section ("down the barrel") of the truth, ROKF and EnOI
# fields in fold FOLD of paper-experiments-1 (leave-one-out: truth = member FOLD, prior = the other 11).
#
#   julia --threads=4 oneoff/wake_yz_rokf_enoi_2026-12-15/wake_yz.jl [fold=04] [sigma=0.1] [r=10] [step=134] [x_m=3000]
#
# Nothing is re-fit. Everything is rebuilt from the paper-experiments-1 products:
#   ROKF (rokf_rep, rank r): x̂ = Φ_r α_post, α_post[step] read from folds/<fold>/coeffs.csv; Φ from bases/<fold>.
#   EnOI (unlocalized, static): x̂ = x̄ + BHᵀ (HBHᵀ+R)⁻¹ (y − H x̄) as in paper-experiments-1.jl, B = pool covariance
#     (11 members, all post-spin-up snapshots). Only the y–z plane rows of x̄ and BHᵀ are needed, so every
#     snapshot is read as a hyperslab (u,v,w at i = plane, all j,k) instead of the full 3-D field.
#   y: the noisy rake observations are regenerated exactly as the driver did (truth at the sensor cell +
#     σ·randn(Float32,3) per sensor per step, global RNG seeded with NOISE_SEED; the draw is field-independent).
# The sensors are all at one x (the rake), so the same hyperslab holds the plane and the sensor cells when x_m = rake x.
ENV["SESP_ENSEMBLE"] = "ensemble-lowvar"
include(joinpath(@__DIR__, "..", "..", "scripts", "paths.jl"))
include(joinpath(SRC_DIR, "kf_adapters.jl"))
include(joinpath(SRC_DIR, "experiment.jl"))
using JLD2, NCDatasets, Statistics, LinearAlgebra, Printf, Random

const FOLD  = get(ARGS, 1, "04")
const SIGMA = parse(Float64, get(ARGS, 2, "0.1"))
const R     = parse(Int, get(ARGS, 3, "10"))
const STEP  = parse(Int, get(ARGS, 4, "134"))
const X_M   = parse(Float32, get(ARGS, 5, "3000"))
const OUT   = @__DIR__
const EXPD  = joinpath(RESULTS_DIR, "paper-experiments-1")
const BDIR  = joinpath(EXPD, "bases", FOLD)

config = load_ensemble_config(CONFIG_PATH)
tm     = resolve_member(config, FOLD)
grid   = load_grid(tm.files[1])
domain = AnalysisDomain(grid; margin_m=MARGIN_M)
n      = domain.n_grid
lin    = _masked_linear_index(domain, grid)
@info "grid" Nx=grid.Nx Ny=grid.Ny Nz=grid.Nz n

# ---- plane + sensors ----
ip      = argmin(abs.(grid.xPos[:, 1, 1] .- X_M))
locs    = rake_locations(grid, domain)
locidx  = [loc2idx(l, grid) for l in locs]
irake   = unique(li[1] for li in locidx); length(irake) == 1 || error("rake spans several x indices: $irake")
irake[1] == ip || error("plane i=$ip ≠ rake i=$(irake[1]); pass x_m = rake x (3000)")
pl      = lin[ip, :, :]                                     # (Ny, Nz) → flat state index or 0
valid   = findall(>(0), vec(pl)); pv = vec(pl)[valid]; np = length(pv)
sp_flat = [lin[li...] for li in locidx]; any(==(0), sp_flat) && error("sensor outside domain")
spos    = [findfirst(==(s), pv) for s in sp_flat]; any(isnothing, spos) && error("sensor not on plane")
obsrows = vec(permutedims(hcat(spos, spos .+ np, spos .+ 2np)))   # rows of the plane vector, [u;v;w] per sensor
ns, m   = length(locs), 3length(locs)
@info "plane" x=grid.xPos[ip, 1, 1] cells=np sensors=ns

function plane_vec(f)
    NCDataset(f, "r") do ds
        u = ds["u"][ip, :, :, 1]; v = ds["v"][ip, :, :, 1]; w = ds["w"][ip, :, :, 1]
        vcat(u[valid], v[valid], w[valid])
    end
end

function member_plane(tmem)
    files = tmem.files[_spinup_mask(tmem, T_SPINUP)]
    X = Matrix{Float32}(undef, 3np, length(files))
    for (k, f) in enumerate(files)
        X[:, k] = plane_vec(f)
        k % 50 == 0 && (@info "  $(tmem.id): $k/$(length(files))"; flush(stderr))
    end
    X
end

# ---- truth member and pool ----
basis = load_pod_basis(joinpath(BDIR, "basis.jld2"))
pool  = basis.member_ids
FOLD in pool && error("fold $FOLD is in the basis pool: leakage")
Φp = Float64.(basis.modes[[pv; pv .+ n; pv .+ 2n], 1:R])       # plane rows of Φ_r
basis = nothing; GC.gc()

t0 = time(); Xt = member_plane(tm); K = size(Xt, 2)
@info @sprintf("truth plane: K=%d, %.1f s", K, time() - t0); flush(stderr)
STEP <= K || error("step $STEP > K=$K")
Xs = Dict(id => member_plane(resolve_member(config, id)) for id in pool)
all(size(Xs[id], 2) == K for id in pool) || error("pool and truth lengths differ")

# ---- ROKF: Φ_r α_post (rokf_rep, rank R, this σ and step) ----
α = Float64[]
pre = @sprintf("%s,rake,%s,%d,rokf_rep,%d,", FOLD, string(SIGMA), R, STEP)
α = let a = zeros(R)
    for l in eachline(joinpath(EXPD, "folds", FOLD, "coeffs.csv"))
        startswith(l, pre) || continue
        f = split(l, ','); a[parse(Int, f[8])] = parse(Float64, f[9])
    end
    a
end
all(!=(0), α) || error("no/partial α_post found for prefix $pre")
x_rokf = Φp * α

# ---- noisy rake observations, as the driver drew them ----
Random.seed!(NOISE_SEED)
sd = sqrt.(diag(Matrix{Float32}(Float32(SIGMA^2) * I, 3, 3)))
Y = Matrix{Float64}(undef, m, K)
for k in 1:K, s in 1:ns
    val = Float32[Xt[spos[s], k], Xt[spos[s] + np, k], Xt[spos[s] + 2np, k]] + randn(Float32, 3) .* sd
    Y[3(s-1)+1:3s, k] = val
end

# ---- EnOI on the plane ----
Np   = length(pool) * K
xbar = zeros(Float64, 3np)
for id in pool; xbar .+= vec(sum(Float64.(Xs[id]); dims=2)); end
xbar ./= Np
Yens = reduce(hcat, [Float64.(Xs[id][obsrows, :]) for id in pool])         # (m × Np)
Hxb  = vec(mean(Yens; dims=2)); HA = Yens .- Hxb
HBH  = HA * HA' ./ (Np - 1)
BHp  = zeros(Float64, 3np, m)
for (i, id) in enumerate(pool)
    mul!(BHp, Float64.(Xs[id]), HA[:, (i-1)*K+1:i*K]' ./ (Np - 1), 1.0, 1.0)
end
Sinv   = inv(Symmetric(HBH + SIGMA^2 * I(m)))
x_enoi = xbar .+ BHp * (Sinv * (Y[:, STEP] .- Hxb))
x_true = Float64.(Xt[:, STEP])
x_prior = xbar

hs(x) = sqrt.(x[1:np] .^ 2 .+ x[np+1:2np] .^ 2)
e3(x) = sqrt.((x[1:np] .- x_true[1:np]) .^ 2 .+ (x[np+1:2np] .- x_true[np+1:2np]) .^ 2 .+ (x[2np+1:3np] .- x_true[2np+1:3np]) .^ 2)
@info @sprintf("plane RMS |x̂−x| (3-comp):  ROKF %.3f   EnOI %.3f   prior mean %.3f m/s",
               sqrt(mean(abs2, e3(x_rokf))), sqrt(mean(abs2, e3(x_enoi))), sqrt(mean(abs2, e3(x_prior))))

# ---- write ----
jj = [Tuple(CartesianIndices(pl)[v])[1] for v in valid]; kk = [Tuple(CartesianIndices(pl)[v])[2] for v in valid]
topo = grid.zPos[ip, :, 1]
f = joinpath(OUT, @sprintf("wake_yz_fold%s_r%d_s%03d_x%d.nc", FOLD, R, round(Int, 100SIGMA), round(Int, X_M)))
isfile(f) && rm(f)
NCDataset(f, "c") do ds
    defDim(ds, "y", grid.Ny); defDim(ds, "k", grid.Nz); defDim(ds, "sensor", ns)
    scat(a) = (A = fill(NaN32, grid.Ny, grid.Nz); for (c, v) in enumerate(valid); A[v] = Float32(a[c]); end; A)
    defVar(ds, "yPos", Float32, ("y", "k"))[:, :]   = grid.yPos[ip, :, :]
    defVar(ds, "zAGL", Float32, ("y", "k"))[:, :]   = grid.zPos[ip, :, :] .- topo
    defVar(ds, "valid", Int8, ("y", "k"))[:, :]     = Int8.(pl .> 0)
    defVar(ds, "sensor_y", Float32, ("sensor",))[:] = [grid.yPos[ip, li[2], 1] for li in locidx]
    defVar(ds, "sensor_zAGL", Float32, ("sensor",))[:] = [grid.zPos[ip, li[2], li[3]] - topo[li[2]] for li in locidx]
    for (nm, x) in (("truth", x_true), ("rokf", x_rokf), ("enoi", x_enoi), ("prior", x_prior))
        for (c, comp) in enumerate(("u", "v", "w"))
            defVar(ds, "$(nm)_$comp", Float32, ("y", "k"); fillvalue=NaN32)[:, :] = scat(x[(c-1)*np+1:c*np])
        end
    end
    ds.attrib["fold"] = FOLD; ds.attrib["rank"] = R; ds.attrib["sigma"] = SIGMA; ds.attrib["step"] = STEP
    ds.attrib["x_m"] = Float64(grid.xPos[ip, 1, 1]); ds.attrib["pool"] = join(pool, " ")
    ds.attrib["truth_dir_deg"] = Float64(tm.met_dir_deg); ds.attrib["truth_speed"] = Float64(hypot(tm.U_g_ms, tm.V_g_ms))
    ds.attrib["rms_rokf"] = sqrt(mean(abs2, e3(x_rokf))); ds.attrib["rms_enoi"] = sqrt(mean(abs2, e3(x_enoi)))
end
@info "wrote $f"
