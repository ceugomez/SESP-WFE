"""plot_basis_modes.py — leading POD basis vectors of one LOO fold, as horizontal slices.

Reads <results>/<name>/bases/<fold>/basis.jld2 (HDF5) written by paper-experiments-1.jl and plots
modes 1..N as u | v | w slices at a constant height AGL (one row per mode).

Layout of `modes` (Julia (state_dim, L), so h5py sees (L, state_dim)): state = [u; v; w], each
block the analysis-domain interior (margin_m sponge stripped) in Julia column-major order
(x fastest, then y, then z) -> numpy reshape (3, Nz, Ny_i, Nx_i).

The POD is UNCENTERED, so mode 1 is ~ the (normalised) ensemble-mean flow. Each mode is scaled by
its RMS modal amplitude sqrt(lambda_k / n_snapshots), so panels are in m s^-1: the typical wind
contribution of that mode. The sign of each mode is arbitrary. Each panel has its own symmetric
colour limit, printed in the panel corner.

Usage (fasteddy env):
    SESP_ENSEMBLE=ensemble-lowvar python viz/plot_basis_modes.py --fold 07 [--nmodes 10] [--zagl 50]
"""
import argparse
import glob
import os
import sys

import h5py
import netCDF4 as nc
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ams_style as ams
from plot_xy_slices import interp_to_zagl_fast
from sesp_paths import ENSEMBLE_DIR, ENSEMBLE_TAG, RESULTS_DIR, figure_dir

COMPS = ["u", "v", "w"]


def load_topo():
    """Terrain height (Ny, Nx) from member 00's initial-condition file (identical for all members)."""
    f = sorted(glob.glob(str(ENSEMBLE_DIR / "member_00" / "output" / "FE_*.0")))[0]
    with nc.Dataset(f) as ds:
        return np.array(ds["topoPos"][0], dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fold", default="07", help="LOO fold (held-out member id)")
    p.add_argument("--name", default="paper-experiments-1", help="experiment name under results/<tag>/")
    p.add_argument("--nmodes", type=int, default=10)
    p.add_argument("--zagl", type=float, default=50.0, help="slice height AGL (m)")
    a = p.parse_args()

    bdir = RESULTS_DIR / a.name / "bases" / a.fold
    with h5py.File(bdir / "basis.jld2", "r") as f:
        Nx, Ny, Nz = int(f["grid_Nx"][()]), int(f["grid_Ny"][()]), int(f["grid_Nz"][()])
        dx = float(f["grid_dx"][()])
        lam = np.array(f["eigenvalues"])
        nsnap = int(f["n_snapshots"][()])
        xpos = np.array(f["grid_xPos"][0])           # (Ny, Nx)
        ypos = np.array(f["grid_yPos"][0])
        zpos = np.array(f["grid_zPos"])              # (Nz, Ny, Nx)
        L = f["modes"].shape[0]
        nm = min(a.nmodes, L)

        # margin from the stored state size: 3*Nz*(Nx-2c)*(Ny-2c) = state_dim
        n_int = f["modes"].shape[1] // (3 * Nz)
        ni = int(round(np.sqrt(n_int)))
        c = (Nx - ni) // 2
        assert ni * ni == n_int and Nx == Ny and Nx - 2 * c == ni, "unexpected domain shape"
        sl = np.s_[c:Nx - c]
        topo = load_topo()[sl, sl]
        zc, xkm, ykm = zpos[:, sl, sl], xpos[sl, sl] / 1e3, ypos[sl, sl] / 1e3

        slices = []
        for k in range(nm):
            m = np.array(f["modes"][k], dtype=np.float32).reshape(3, Nz, ni, ni)
            amp = np.sqrt(lam[k] / nsnap)            # RMS modal coefficient
            slices.append({cmp: amp * interp_to_zagl_fast(m[i], zc, topo, a.zagl)
                           for i, cmp in enumerate(COMPS)})
    efrac = lam / lam.sum()  # fraction of energy in the first L modes (≈ total; see spectrum.csv)

    ams.use()
    info = (f"{ENSEMBLE_TAG}, {a.name}, fold {a.fold} basis ({nsnap} snapshots); "
            f"slices at {a.zagl:.0f} m AGL; mode × sqrt(λ/n_snap); terrain contours every 20 m; "
            f"sign of each mode arbitrary; colour limits per panel (±value in corner)")
    panel = ams.W2 / 3
    fig, body, key = ams.figure(ams.W2, body_h=panel * nm * 0.93,
                                key_h=ams.key_height(0, info=info))
    axs = body.subplots(nm, 3, sharex=True, sharey=True, squeeze=False)
    levels = np.arange(20, topo.max(), 20)
    for r in range(nm):
        for ci, cmp in enumerate(COMPS):
            ax = axs[r, ci]
            fld = slices[r][cmp]
            lim = float(np.nanpercentile(np.abs(fld), 99.5)) or 1.0
            ax.pcolormesh(xkm, ykm, fld, cmap="RdBu_r", vmin=-lim, vmax=lim,
                          shading="auto", rasterized=True)
            if levels.size:
                ax.contour(xkm, ykm, topo, levels=levels, colors="k", linewidths=0.3, alpha=0.5)
            ax.set_aspect("equal")
            ax.text(0.98, 0.03, f"±{lim:.2g}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=6, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
            if r == 0:
                ax.set_title(f"${cmp}$ ({ams.MS})")
            if ci == 0:
                ax.set_ylabel(f"Mode {r + 1} ({100 * efrac[r]:.3g}%)\ny (km)")
            if r == nm - 1:
                ax.set_xlabel("x (km)")
    ams.key_strip(key, info=info)
    out = figure_dir(f"{a.name}/basis_modes") / f"basis_modes_fold{a.fold}_z{a.zagl:.0f}"
    ams.save(fig, out, body=body)
    print(f"saved {out}.png")


if __name__ == "__main__":
    main()
