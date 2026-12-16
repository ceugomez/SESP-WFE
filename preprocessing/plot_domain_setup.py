# plot_domain_setup.py
# cgf cego6160@colorado.edu
#
# Plan view of the shared FastEddy domain used by every ensemble run: terrain
# height contours, the 4-face lateral Rayleigh sponge (fringe), and the analysis
# domain left after the LOO state excludes the sponge margin. Terrain and sponge
# settings are read from the run inputs themselves (topoFile binary + namelist),
# so the figure tracks whatever the ensemble actually ran with.
#
# usage: python plot_domain_setup.py [ensemble-lowvar] [--margin 600]
#   writes preprocessing/domain_setup.{png,pdf} and domain_setup_body.{png,pdf}

import argparse
import glob
import json
import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "viz"))
import ams_style as ams

REPO_ROOT = "/home/cego6160/workspace/ensemble_runs_paper"
FIG_DIR   = os.path.join(REPO_ROOT, "SESP-WFE", "preprocessing")
MARGIN_M  = 600.0   # analysis-domain margin; matches MARGIN_M in src/experiment.jl
# rake sensors: mirror rake_locations() defaults in src/experiment.jl
RAKE_X_M  = 3000.0
RAKE_DY_M = (-500.0, -250.0, 0.0, 250.0, 500.0)
RAKE_Z_M  = (10, 50, 100)


def read_namelist(path):
    """key = value pairs from a FastEddy .in file (comments stripped)."""
    out = {}
    for ln in open(path):
        ln = ln.split("#", 1)[0]
        m = re.match(r"\s*(\w+)\s*=\s*(\S+)", ln)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def read_terrain(path):
    """FastEddy terrain binary: [int32 Nx][int32 Ny][float32 topo(Ny, Nx)]."""
    with open(path, "rb") as f:
        nx, ny = np.fromfile(f, dtype=np.int32, count=2)
        topo = np.fromfile(f, dtype=np.float32, count=nx * ny).reshape(ny, nx)
    return topo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ensemble", nargs="?",
                    default=os.environ.get("SESP_ENSEMBLE", "ensemble-lowvar"))
    ap.add_argument("--margin", type=float, default=MARGIN_M,
                    help="analysis-domain margin from each lateral face [m]")
    args = ap.parse_args()

    ens_dir = os.path.join(REPO_ROOT, args.ensemble)
    nml_path = sorted(glob.glob(os.path.join(ens_dir, "member_00", "*.in")))[0]
    nml = read_namelist(nml_path)
    print(f"reading {nml_path}")
    with open(os.path.join(ens_dir, "ensemble_config.json")) as f:
        mu_dir = json.load(f)["ensemble"]["mu_dir_deg"]

    Nx, Ny = int(nml["Nx"]), int(nml["Ny"])
    dx, dy = float(nml["d_xi"]), float(nml["d_eta"])
    sp_w   = int(nml["lateralDampingWidth"]) * dx          # m
    sp_c   = float(nml["lateralDampingCoeff"])            # 1/s
    topo   = read_terrain(nml["topoFile"])
    assert topo.shape == (Ny, Nx), f"terrain {topo.shape} != namelist ({Ny}, {Nx})"

    Lx, Ly = Nx * dx / 1e3, Ny * dy / 1e3                 # km
    x = np.arange(Nx) * dx / 1e3
    y = np.arange(Ny) * dy / 1e3
    X, Y = np.meshgrid(x, y)
    sw = sp_w / 1e3

    # --- figure: AMS single column, legend + metadata in croppable key strip ---
    ams.use()
    info = (f"{Lx:g} $\\times$ {Ly:g} km, $\\Delta x$ = {dx:g} m; "
            f"peak height {topo.max():.0f} m, contours every 20 m (40 and 80 m labelled); "
            f"sponge {sp_w:g} m ({int(nml['lateralDampingWidth'])} cells), "
            f"sin$^2$ ramp to {sp_c:g} s$^{{-1}}$; "
            f"state excludes a {args.margin:g} m lateral margin; "
            f"each tower has sensors at {', '.join(str(z) for z in RAKE_Z_M)} m AGL")
    fig, body, key = ams.figure(ams.W1, body_h=3.0,
                                key_h=ams.key_height(4, ncol=2, info=info, width=ams.W1))
    ax = body.subplots()

    # terrain: light grey fill + labelled contours (reads in greyscale)
    lev = np.arange(20, topo.max() + 1e-3, 20)
    ax.contourf(X, Y, topo, levels=np.r_[lev, topo.max() + 1], cmap="Greys",
                vmin=0, vmax=3.5 * topo.max(), zorder=0)
    cs = ax.contour(X, Y, topo, levels=lev, colors="0.25", linewidths=0.5, zorder=1)
    # label each contour where it crosses the crest column on the south flank, where the
    # spanwise spacing (sigma_y) leaves room between neighbouring contours
    jc, ic = np.unravel_index(np.argmax(topo), topo.shape)
    col = topo[:jc + 1, ic]
    for lv in lev[1::2]:                              # every other contour (40, 80 m)
        yi = np.interp(lv, col, y[:jc + 1])          # col is monotone up to the crest
        ax.text(x[ic], yi, f"{lv:.0f}", fontsize=6, color="0.25", ha="center",
                va="center", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85),
                zorder=2)

    # lateral sponge: hatched fringe on all four faces (frame = outer minus inner rect)
    sp_col = "#0072B2"
    for (x0, y0, w, h) in [(0, 0, Lx, sw), (0, Ly - sw, Lx, sw),
                           (0, sw, sw, Ly - 2 * sw), (Lx - sw, sw, sw, Ly - 2 * sw)]:
        ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=sp_col, lw=0,
                               hatch="////", alpha=0.6, zorder=2))
    ax.add_patch(Rectangle((sw, sw), Lx - 2 * sw, Ly - 2 * sw, fc="none", ec=sp_col,
                           lw=0.6, zorder=3))

    # scoring region "wake" (src/regions.jl): middle third in y of the masked analysis
    # domain, all x of the domain. Mask rows are cy..Ny-cy-1 (AnalysisDomain, fasteddy_io.jl)
    cy = int(round(args.margin / dy))
    cx = int(round(args.margin / dx))
    ylo, yhi = y[cy], y[Ny - cy - 1]
    wa, wb = ylo + (yhi - ylo) / 3, ylo + 2 * (yhi - ylo) / 3
    # (the analysis domain itself is not drawn: no full-domain score is reported; its
    # 600 m margin is stated in the metadata line / caption)
    ax.add_patch(Rectangle((x[cx], wa), x[Nx - cx - 1] - x[cx], wb - wa, fc="none",
                           ec="k", lw=0.8, ls=(0, (4, 2)), zorder=4))

    # rake sensors: 5 towers at x = 3 km, crest_y + offsets, snapped to nearest cell
    sx = np.array([x[np.argmin(abs(x * 1e3 - RAKE_X_M))]] * len(RAKE_DY_M))
    sy = np.array([y[np.argmin(abs(y * 1e3 - (y[jc] * 1e3 + d)))] for d in RAKE_DY_M])
    ax.plot(sx, sy, ls="none", marker="^", ms=4, mfc="#D55E00", mec="k", mew=0.4,
            zorder=6)

    # prior-mean forcing direction (meteorological: direction wind blows FROM)
    th = np.deg2rad(mu_dir)
    u, v = -np.sin(th), -np.cos(th)
    x0, y0, L = 2.4, 4.0, 0.8
    ax.annotate("", xy=(x0 + L / 2 * u, y0 + L / 2 * v),
                xytext=(x0 - L / 2 * u, y0 - L / 2 * v),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9, mutation_scale=8),
                zorder=5)

    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (km)")
    ax.set_ylabel("$y$ (km)")
    ax.tick_params(direction="out")
    for s in ("top", "right"):       # closed frame: the domain edge is physical here
        ax.spines[s].set_visible(True)

    handles = [Patch(fc="none", ec=sp_col, hatch="////", lw=0.6),
               Line2D([], [], color="k", lw=0.8, ls=(0, (4, 2))),
               Line2D([], [], color="k", lw=0.9, marker=">", ms=3.5, markevery=[-1]),
               Line2D([], [], ls="none", marker="^", ms=4, mfc="#D55E00", mec="k", mew=0.4)]
    labels = ["Lateral sponge", "Scoring region", f"Prior-mean wind ({mu_dir:g}°)",
              f"Sensor tower ({len(RAKE_DY_M)})"]
    ams.key_strip(key, handles, labels, info=info, ncol=2)

    stem = os.path.join(FIG_DIR, "domain_setup")
    ams.save(fig, stem, body=body)
    print(f"wrote {stem}[_body].pdf|png")


if __name__ == "__main__":
    main()
