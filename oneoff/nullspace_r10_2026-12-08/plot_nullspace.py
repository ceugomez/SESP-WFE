"""plot_nullspace.py — one-off (2026-12-08): the null space of the rank-r ensemble POD basis.

    python oneoff/nullspace_r10_2026-12-08/plot_nullspace.py <nullspace_fold04_r10.nc>

Reads the NetCDF + sensors CSV written by nullspace_r10.jl. Rows: z = 10, 50, 100 m AGL (the rake
heights). Columns: truth speed; its rank-r projection; the null-space component |n| at the same
instant; RMS |n| over the record (what the basis misses, realised on the unseen member); the
rep-error model's predicted std (built from the 11-member pool only). Bottom: the same two
quantities at each rake sensor and component against the sensor noise levels. AMS style via
viz/ams_style.py (full figure + _body crop).
"""
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from netCDF4 import Dataset

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "viz"))
import ams_style as ams  # noqa: E402
from ams_style import MS  # noqa: E402

COMP = {"u": "#0072B2", "v": "#D55E00", "w": "#009E73"}


def main(nc):
    nc = pathlib.Path(nc)
    ams.use()
    with Dataset(nc) as ds:
        g = lambda k: np.ma.filled(np.ma.asarray(ds[k][:], dtype=float), np.nan)
        x, y = g("xPos") / 1e3, g("yPos") / 1e3          # python dims (y, x)
        zs = ds["z_agl"][:]
        sxyz = ds["sensor_xyz"][:].T / 1e3                # (sensor, xyz)
        F = {k: g(k) for k in ("truth_spd", "proj_spd", "null_mag", "null_rms", "rep_std")}  # (zlev, y, x)
        A = {k: ds.getncattr(k) for k in ds.ncattrs()}
    fold, r = A["fold"], int(A["rank"])
    sens = pd.read_csv(nc.with_name(nc.name.replace("nullspace_", "sensors_").replace(".nc", ".csv")))

    ok = np.isfinite(F["truth_spd"][0])
    ext = (x[ok].min(), x[ok].max(), y[ok].min(), y[ok].max())
    aspect = (ext[3] - ext[2]) / (ext[1] - ext[0])
    ncol, nrow = 5, len(zs)
    pw = (ams.W2 - 0.9) / ncol
    maps_h = nrow * pw * aspect + 0.75
    meta = (f"Fold {fold}: truth = member {fold} ({A['truth_dir_deg']:.1f}°, {A['truth_speed']:.1f} {MS}), "
            f"basis and rep-error model from the other 11 members ({A['pool']}); rank r = {r}; "
            f"(a)–(c) at step {A['show_step']}; RMS over {A['n_time']} snapshots ({6 * A['stride']} s apart); "
            r"$|n|$: magnitude of all three components of $n = (I - \Phi_r\Phi_r^{\mathsf{T}})x$; "
            r"model: $\sqrt{\mathrm{tr}\,R_{\mathrm{rep}}}$ per cell; triangles: rake sensors; "
            "dashed: wake scoring region; "
            "(bottom) filled: realised RMS of n at the sensor; open: rep-model std; dashed: sensor noise σ")
    fig, body, key = ams.figure(ams.W2, maps_h + 1.9, ams.key_height(0, info=meta))
    top, bot = body.subfigures(2, 1, height_ratios=[maps_h, 1.9], hspace=0)
    axs = top.subplots(nrow, ncol, squeeze=False, sharex=True, sharey=True,
                       gridspec_kw=dict(wspace=0.03, hspace=0.04))

    spd_lim = np.nanpercentile(np.concatenate([F["truth_spd"].ravel(), F["proj_spd"].ravel()]), [1, 99])
    err_hi = np.nanpercentile(np.concatenate([F[k].ravel() for k in ("null_mag", "null_rms", "rep_std")]), 99)
    cols = [("truth_spd", "Truth speed", "viridis", spd_lim),
            ("proj_spd", f"Rank-{r} projection", "viridis", spd_lim),
            ("null_mag", r"Null space $|n|$ (instant)", "magma", (0, err_hi)),
            ("null_rms", r"Null space, RMS $|n|$", "magma", (0, err_hi)),
            ("rep_std", "Rep-error model std", "magma", (0, err_hi))]
    m = re.search(r"\(([-\d.]+) to ([-\d.]+) m\)", A.get("region_description", ""))
    ylo, yhi = (float(m.group(1)) / 1e3, float(m.group(2)) / 1e3) if m else (None, None)
    ims = {}
    for iz, z in enumerate(zs):
        for jc, (k, lab, cmap, lim) in enumerate(cols):
            a = axs[iz, jc]
            ims[jc] = a.pcolormesh(x, y, F[k][iz], cmap=cmap, vmin=lim[0], vmax=lim[1],
                                   shading="auto", rasterized=True)
            a.plot(sxyz[:, 0], sxyz[:, 1], "^", color="w", ms=2.2, mec="k", mew=0.3)
            if ylo is not None:
                for yy in (ylo, yhi):
                    a.axhline(yy, color="w", lw=0.5, ls=(0, (3, 2)))
            a.set_aspect("equal"); a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])
            a.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            for s in a.spines.values():
                s.set_visible(True); s.set_linewidth(0.4)
            if iz == 0:
                a.set_title(f"({chr(97 + jc)}) {lab}", fontsize=7, pad=3, loc="left")
        axs[iz, 0].set_ylabel(f"{z:g} m AGL", fontsize=7)
    a = axs[-1, 0]
    a.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True, length=2, labelsize=6)
    a.set_xlabel("x (km)", fontsize=7, labelpad=1)
    cb1 = top.colorbar(ims[0], ax=axs[:, :2], location="bottom", shrink=0.8, aspect=25, pad=0.02)
    cb1.set_label(f"Horizontal wind speed ({MS})")
    cb2 = top.colorbar(ims[2], ax=axs[:, 2:], location="bottom", shrink=0.8, aspect=35, pad=0.02,
                       extend="max")
    cb2.set_label(f"Unrepresented wind ({MS})")

    # ---- sensors ----
    ax = bot.subplots(1, 1)
    sens = sens.sort_values(["z_m", "y_m"])
    order = sens.drop_duplicates("sensor")[["sensor", "z_m", "y_m"]].reset_index(drop=True)
    pos = {s: i for i, s in enumerate(order.sensor)}
    off = {"u": -0.2, "v": 0.0, "w": 0.2}
    for c, col in COMP.items():
        d = sens[sens.comp == c]
        xs = d.sensor.map(pos) + off[c]
        ax.scatter(xs, d.null_rms, s=9, color=col, lw=0, zorder=3)
        ax.scatter(xs, d.rep_std, s=11, facecolor="none", edgecolor=col, lw=0.7, zorder=3)
    for sig in (0.1, 0.5):
        ax.axhline(sig, color="0.3", lw=0.6, ls="--", zorder=1)
        ax.text(len(order) - 0.5, sig * 1.05, rf"sensor $\sigma$ = {sig:g}", va="bottom", ha="right",
                fontsize=6.5, color="0.3")
    # tower labels: group by height
    zg = order.groupby("z_m").groups
    ax.set_xticks(range(len(order)), [f"{yy / 1e3:+.2f}" for yy in order.y_m], fontsize=6)
    sep = [max(list(i)) + 0.5 for i in list(zg.values())[:-1]]
    for s in sep:
        ax.axvline(s, color="0.8", lw=0.5)
    for z, idx in zg.items():
        ax.text(np.mean(list(idx)), 1.02, f"{z:.0f} m AGL", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Rake tower y (km)")
    ax.set_yscale("log"); ax.set_ylabel(f"Std. dev. ({MS})")
    ax.set_xlim(-0.6, len(order) + 0.6)
    h = [Line2D([], [], ls="", marker="o", ms=3.5, color=col, label=c) for c, col in COMP.items()] + \
        [Line2D([], [], ls="", marker="o", ms=3.5, color="0.3", label="realised RMS of n"),
         Line2D([], [], ls="", marker="o", ms=3.5, mfc="none", mec="0.3", label="rep-model std")]
    ax.legend(handles=h, ncol=5, loc="lower left", fontsize=6.5, handletextpad=0.2, columnspacing=1.0)
    ams.log_ticks(ax)
    ax.text(0, 1.02, f"({chr(97 + ncol)})", transform=ax.transAxes, ha="left", va="bottom")
    ams.key_strip(key, info=meta)
    stem = nc.with_suffix("")
    ams.save(fig, stem, body=body)
    print(f"wrote {stem}.png/.pdf (+ _body)")
    for c in COMP:
        d = sens[sens.comp == c]
        print(f"  {c}: sensor null RMS median {d.null_rms.median():.3f}, model {d.rep_std.median():.3f} {MS}")


if __name__ == "__main__":
    main(sys.argv[1])
