"""plot_wake_yz.py — one-off (2026-12-15): y–z cross-section of the wake, truth vs ROKF vs EnOI.

    python oneoff/wake_yz_rokf_enoi_2026-12-15/plot_wake_yz.py <wake_yz_fold04_r10_s010_x3000.nc> [zmax_m=400]

Reads the NetCDF written by wake_yz.jl. Plane normal to the mean flow at the rake (x = 3 km), seen from
downstream looking back up the wake (x toward the viewer, so y increases to the right). Top: horizontal
wind speed of the truth, the ROKF estimate and the EnOI estimate. Bottom: magnitude of the 3-component
error of each estimate. Height is AGL (terrain-following) with vertical exaggeration. AMS style via
viz/ams_style.py (full figure + _body crop).
"""
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
from netCDF4 import Dataset

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "viz"))
import ams_style as ams  # noqa: E402
from ams_style import MS  # noqa: E402


def main(nc, zmax=400.0):
    nc = pathlib.Path(nc)
    ams.use()
    with Dataset(nc) as ds:
        g = lambda k: np.ma.filled(np.ma.asarray(ds[k][:], dtype=float), np.nan)
        Y, Z = g("yPos") / 1e3, g("zAGL")
        sy, sz = g("sensor_y") / 1e3, g("sensor_zAGL")
        comp = {nm: np.stack([g(f"{nm}_{c}") for c in "uvw"]) for nm in ("truth", "rokf", "enoi", "prior")}
        A = {k: ds.getncattr(k) for k in ds.ncattrs()}
    fold, r, sig = A["fold"], int(A["rank"]), float(A["sigma"])
    spd = {k: np.hypot(v[0], v[1]) for k, v in comp.items()}
    err = {k: np.sqrt(((comp[k] - comp["truth"]) ** 2).sum(0)) for k in ("rokf", "enoi")}

    # wake scoring region (y limits) from the fold's metadata
    ylo = yhi = None
    ti = HERE.parents[1] / "results" / "lowvar" / "paper-experiments-1" / "folds" / fold / "fold_info.toml"
    if ti.exists():
        m = re.search(r"\(?([-\d.]+) to ([-\d.]+) m", ti.read_text())
        if m:
            ylo, yhi = float(m.group(1)) / 1e3, float(m.group(2)) / 1e3

    zmax = float(zmax)
    keep = np.nanmin(Z, axis=0) <= zmax                          # trim levels above the plotted window
    Ys, Zs = Y[:, keep], Z[:, keep]
    ext_y = (np.nanmin(Y), np.nanmax(Y))
    rms = {k: np.sqrt(np.nanmean(err[k][:, keep] ** 2)) for k in err}
    below = Zs <= zmax
    rms_w = {k: np.sqrt(np.nanmean(np.where(below, err[k][:, keep], np.nan) ** 2)) for k in err}

    ncol, pw = 3, (ams.W2 - 0.9) / 3
    ph = pw * 0.5
    meta = (f"Fold {fold}: truth = member {fold} ({A['truth_dir_deg']:.1f}°, {A['truth_speed']:.1f} {MS}); "
            f"ROKF = rokf_rep, rank r = {r}; EnOI = unlocalized ensemble OI; both from the other 11 members "
            f"({A['pool']}); rake observations with σ = {sig:g} {MS}; step {A['step']}; plane x = {A['x_m'] / 1e3:.2f} km, "
            "viewed from downstream (x toward the viewer); height AGL, vertically exaggerated; "
            r"error: magnitude of all three components of $\hat{x} - x$; triangles: rake sensors; dashed: wake scoring region; "
            f"RMS error over the plane below {zmax:g} m: ROKF {rms_w['rokf']:.2f}, EnOI {rms_w['enoi']:.2f} {MS}")
    fig, body, key = ams.figure(ams.W2, 2 * ph + 1.0, ams.key_height(0, info=meta))
    axs = body.subplots(2, ncol, squeeze=False,
                        gridspec_kw=dict(wspace=0.05, hspace=0.04))

    lim = np.nanpercentile(np.concatenate([spd[k][:, keep].ravel() for k in ("truth", "rokf", "enoi")]), [1, 99])
    elim = (0, np.nanpercentile(np.concatenate([err[k][:, keep].ravel() for k in err]), 99))

    def draw(a, F, cmap, lm):
        im = a.pcolormesh(Ys, Zs, F[:, keep], cmap=cmap, vmin=lm[0], vmax=lm[1], shading="nearest", rasterized=True)
        a.plot(sy, sz, "^", color="w", ms=2.6, mec="k", mew=0.3, zorder=5)
        for yy in (ylo, yhi):
            if yy is not None:
                a.axvline(yy, color="w", lw=0.5, ls=(0, (3, 2)))
        a.set_xlim(*ext_y); a.set_ylim(0, zmax); a.set_aspect("auto")
        for s in a.spines.values():
            s.set_linewidth(0.4)
        return im

    top = [("Truth", "truth"), (f"ROKF, rank {r}", "rokf"), ("EnOI", "enoi")]
    for j, (lab, k) in enumerate(top):
        im1 = draw(axs[0, j], spd[k], "viridis", lim)
        axs[0, j].set_title(f"({chr(97 + j)}) {lab}", fontsize=7, pad=3, loc="left")
    # bottom row: errors under ROKF / EnOI; the first slot carries the error colourbar
    a0 = axs[1, 0]
    for s in a0.spines.values():
        s.set_visible(False)
    a0.set_xticks([]); a0.set_yticks([]); a0.patch.set_alpha(0)
    for j, (lab, k) in zip((1, 2), (("ROKF", "rokf"), ("EnOI", "enoi"))):
        im2 = draw(axs[1, j], err[k], "magma", elim)
        axs[1, j].set_title(rf"({chr(97 + j + 2)}) {lab} error $|\hat{{x}} - x|$", fontsize=7, pad=3, loc="left")
    for a in list(axs[0]) + list(axs[1, 1:]):
        a.tick_params(length=2, labelsize=6, labelbottom=False, labelleft=False)
    for a in (axs[0, 0], axs[1, 1]):                         # leftmost panel of each row carries the height axis
        a.tick_params(labelleft=True)
        a.set_ylabel("Height AGL (m)", fontsize=7, labelpad=1)
    for a in axs[1, 1:]:
        a.tick_params(labelbottom=True)
        a.set_xlabel("y (km)", fontsize=7, labelpad=1)
    for a in axs[0]:                                         # y axis labelled on the top row too (no sharing)
        a.tick_params(labelbottom=True)
    axs[0, 0].set_xlabel("y (km)", fontsize=7, labelpad=1)
    axs[0, 1].set_xlabel("y (km)", fontsize=7, labelpad=1)
    axs[0, 2].set_xlabel("y (km)", fontsize=7, labelpad=1)

    cax1 = a0.inset_axes([0.08, 0.80, 0.84, 0.07])
    cb1 = fig.colorbar(im1, cax=cax1, orientation="horizontal"); cb1.set_label(f"Horizontal wind speed ({MS})")
    cax2 = a0.inset_axes([0.08, 0.28, 0.84, 0.07])
    cb2 = fig.colorbar(im2, cax=cax2, orientation="horizontal", extend="max"); cb2.set_label(f"Error magnitude ({MS})")
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=6, length=2)

    ams.key_strip(key, info=meta)
    stem = nc.with_suffix("")
    ams.save(fig, stem, body=body)
    print(f"wrote {stem}.png/.pdf (+ _body)")
    print(f"  RMS error (3-comp, plane below {zmax:g} m): ROKF {rms_w['rokf']:.3f}, EnOI {rms_w['enoi']:.3f} {MS}")


if __name__ == "__main__":
    main(*sys.argv[1:])
