"""plot_skill_vs_forcing_offset.py — per-fold skill & calibration vs how atypical the truth's forcing is.

    python viz/plot_skill_vs_forcing_offset.py [scripts/configs/paper-experiments-1.toml]

For each finished LOO fold, x = truth member's forcing minus the mean forcing of its prior pool
(the other members), for direction (deg, circular mean) and speed (m/s). y = time-mean wake RMSE
and spread/RMSE (calibration; 1 = calibrated) from combined/summary.csv at the primary rank.
One figure per σ:  figure/<tag>/<name>/skill_vs_forcing_offset_<sens>_s<σ>{,_body}.{png,pdf}
(AMS style, viz/ams_style.py; _body = key strip cropped off).
"""
import json
import pathlib
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "viz"))
import ams_style as ams  # noqa: E402
from ams_style import LABEL, COLOR, MS  # noqa: E402

METHODS = ["rokf_rep", "rokf_norep", "rokf_static", "enoi"]  # EnKF diverges; library, prior mean off-scale: omitted


def circmean_deg(a):
    r = np.deg2rad(a)
    return np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360


def wrap180(d):
    return (d + 180) % 360 - 180


def main(cfg_path):
    ams.use()
    cfg = tomllib.loads(pathlib.Path(cfg_path).read_text())
    tag = cfg["ensemble"].removeprefix("ensemble-")
    exp = PKG_ROOT / "results" / tag / cfg["name"]
    figdir = PKG_ROOT / "figure" / tag / cfg["name"]
    figdir.mkdir(parents=True, exist_ok=True)
    rank = next(v["primary_rank"] for v in [cfg, *cfg.values()] if isinstance(v, dict) and "primary_rank" in v)

    ens = json.loads((PKG_ROOT.parent / cfg["ensemble"] / "ensemble_config.json").read_text())
    forc = pd.DataFrame([{"fold": m["id"], "dir": m["met_dir_deg"], "spd": m["spd_ms"]}
                         for m in ens["prior_members"]]).set_index("fold")

    s = pd.read_csv(exp / "combined" / "summary.csv", dtype={"fold": str})
    s = s[(s["rank"] == rank) & s["method"].isin(METHODS)]
    off = {}
    for f in s["fold"].unique():
        pool = forc.drop(index=f)
        off[f] = (wrap180(forc.at[f, "dir"] - circmean_deg(pool["dir"].values)),
                  forc.at[f, "spd"] - pool["spd"].mean())
    s = s.assign(ddir=s["fold"].map(lambda f: off[f][0]), dspd=s["fold"].map(lambda f: off[f][1]))
    sd_dir, sd_spd = ens["ensemble"]["sigma_dir_deg"], ens["ensemble"]["sigma_spd_ms"]
    nf = s["fold"].nunique()

    for (sens, sig), g in s.groupby(["sensors", "sigma"]):
        meta = (rf"sensors: {sens}; sensor noise $\sigma$ = {sig:g} {MS}; rank $r$ = {rank}; "
                f"{nf} of {len(forc)} leave-one-out folds, one marker per fold (numbers: truth "
                f"member); top axes: offset in units of the sampling standard deviation "
                f"({sd_dir:g}°, {sd_spd:g} {MS}); dashed: 1 (calibrated)")
        hh, ll = ams.handles(METHODS, marker=True)
        for h in hh:
            h.set_linestyle("none")
        fig, body, key = ams.figure(ams.W2, 4.6, ams.key_height(len(METHODS), ncol=4, info=meta))
        ax = body.subplots(2, 2, sharex="col", sharey="row")
        for j, (xc, xl, sd) in enumerate([("ddir", r"Direction offset, truth $-$ pool mean (°)", sd_dir),
                                          ("dspd", rf"Speed offset, truth $-$ pool mean ({MS})", sd_spd)]):
            for m in METHODS:
                gm = g[g["method"] == m].sort_values(xc)
                if gm.empty:
                    continue
                kw = dict(color=COLOR[m], marker=ams.METHOD[m]["marker"], ms=4.5, ls="none",
                          mec="white", mew=0.4, zorder=ams.METHOD[m]["z"], label=LABEL[m])  # folds independent: no lines
                ax[0, j].plot(gm[xc], gm["rmse_region"], **kw)
                if gm["spread_over_rmse_region"].notna().any():
                    ax[1, j].plot(gm[xc], gm["spread_over_rmse_region"], **kw)
            for i in range(2):
                ax[i, j].axvline(0, color="0.8", lw=0.5, zorder=0)
            ams.unity(ax[1, j])
            ax[1, j].set_xlabel(xl)
            # secondary axis in units of the sampling σ
            sec = ax[0, j].secondary_xaxis("top", functions=(lambda x, sd=sd: x / sd, lambda x, sd=sd: x * sd))
            sec.set_xlabel(r"Offset / sampling $\sigma$", labelpad=3)
            # label each fold at its ROKF+rep point; a label whose right-hand neighbour sits close
            # by (in axes fraction) goes on the left so the two do not overlap
            pts = g[g["method"] == "rokf_rep"].sort_values(xc)
            xs, ys = pts[xc].to_numpy(), pts["rmse_region"].to_numpy()
            xspan = np.ptp(g[xc]) or 1.0
            yspan = np.ptp(g["rmse_region"]) or 1.0
            for k, f in enumerate(pts["fold"]):
                close = k + 1 < len(xs) and abs(xs[k + 1] - xs[k]) / xspan < 0.08 \
                    and abs(ys[k + 1] - ys[k]) / yspan < 0.08
                ax[0, j].annotate(f, (xs[k], ys[k]), xytext=(-4 if close else 4, -2),
                                  textcoords="offset points", fontsize=6, color="0.3",
                                  ha="right" if close else "left", va="top")
        ax[0, 0].set_ylabel(f"Wake RMSE ({MS})")
        ax[1, 0].set_ylabel("Spread / RMSE")
        ax[0, 0].margins(y=0.1)
        top = g["spread_over_rmse_region"].max()
        ax[1, 0].set_ylim(0, 1.2 * top if np.isfinite(top) else None)   # headroom for (c), (d)
        ams.panel_labels(ax.ravel(), inside=True)
        ams.key_strip(key, hh, ll, info=meta, ncol=4)
        out = figdir / f"skill_vs_forcing_offset_{sens}_s{int(round(sig * 100)):03d}"
        ams.save(fig, out, body=body)
        print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else PKG_ROOT / "scripts/configs/paper-experiments-1.toml")
