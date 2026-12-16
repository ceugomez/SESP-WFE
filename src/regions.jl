# regions.jl
# cgf cego6160@colorado.edu 11.4.26
#
# THE scoring regions for SESP-WFE. Every script that reports an error over a spatial region
# gets it from here — never by redefining a box inline. A Region selects a subset of the
# analysis-domain cells (the masked state layout of fasteddy_io.jl), so in the stacked
# [u; v; w] state a region's rows are `region_rows(region, domain)`.
#
# Regions:
#   "full" — the whole analysis domain (sponge margin excluded).
#   "wake" — (2026-11-20) the middle third of the analysis domain in y, every x and z of the
#            domain (so x already excludes the sponge + buffer margin). The previous wake box
#            was removed 2026-11-05; this is its replacement for the lowvar paper experiments.
include("fasteddy_io.jl")   # GridInfo, AnalysisDomain

struct Region
    name        :: String
    description :: String
    cells       :: BitVector   # (domain.n_grid,) true = cell in region, masked-cell order
end

n_cells(r::Region) = count(r.cells)

"Row indices of `region` in the stacked [u; v; w] state vector (length 3·n_cells), ascending."
function region_rows(region::Region, domain::AnalysisDomain)
    length(region.cells) == domain.n_grid ||
        error("region '$(region.name)' was built for a different domain")
    p = findall(region.cells)
    n = domain.n_grid
    return vcat(p, p .+ n, p .+ 2n)
end

"(x, y) in metres of the hill crest = the highest terrain cell."
function hill_crest(grid::GridInfo)
    c = argmax(grid.zPos[:, :, 1])
    return grid.xPos[c[1], c[2], 1], grid.yPos[c[1], c[2], 1]
end

"Whole analysis domain (every masked cell)."
region_full(domain::AnalysisDomain) =
    Region("full", "entire analysis domain (sponge margin excluded)", trues(domain.n_grid))

"""
    region_wake(grid, domain) -> Region

Middle third in y of the analysis domain, all x and all z inside it. Cell y positions are
grid.yPos (masked order), so the box follows the domain, not the full grid: with the 600 m
lateral margin the domain spans [y_lo, y_hi] and the region keeps y_lo + (y_hi − y_lo)/3 ≤ y ≤
y_lo + 2(y_hi − y_lo)/3.
"""
function region_wake(grid::GridInfo, domain::AnalysisDomain)
    y  = grid.yPos[domain.mask]
    lo, hi = extrema(y)
    a, b = lo + (hi - lo) / 3, lo + 2(hi - lo) / 3
    cells = BitVector((y .>= a) .& (y .<= b))
    Region("wake", "middle third of the analysis domain in y ($(round(a)) to $(round(b)) m), all x, all z",
           cells)
end

"Look up a region by name. The single entry point drivers should use."
function make_region(name::AbstractString, grid::GridInfo, domain::AnalysisDomain)
    name == "full" && return region_full(domain)
    name == "wake" && return region_wake(grid, domain)
    error("unknown region '$name' (defined: full, wake)")
end
