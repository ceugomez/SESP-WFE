"""paper_experiments_1_figures.py — figures + combined summary for scripts/paper-experiments-1.jl.

    python viz/paper_experiments_1_figures.py scripts/configs/paper-experiments-1.toml

Reads results/<tag>/<name>/folds/*/{steps,bins,coeffs}.csv, fold_info.toml, fields/*.nc (any
folds finished so far), plus the add-on files {steps,bins,coeffs}_<methods>.csv that the driver's
--only mode writes beside them (a method present in both keeps the main run's rows), and writes

  results/<tag>/<name>/combined/summary.csv     one row per fold × sensors × σ × rank × method
  figure/<tag>/<name>/
    loo_summary_<sens>_s<σ>               per-method region RMSE / NIS / NEES / spread÷RMSE over
                                          folds (primary rank)
    perf_fold<f>_<sens>_s<σ>              time series: region RMSE, spread÷RMSE, NIS, NEES
    coeffs_fold<f>_<sens>_s<σ>            leading POD-coefficient error ± 2σ, per-mode z²
    snapshot_fold<f>_<sens>_s<σ>_z<z>     top-down wind speed, truth vs every method
    bins_<sens>_s<σ>                      RMSE (and ÷ prior) vs distance to nearest sensor
    rank_sweep_<sens>_s<σ>                region RMSE / NIS / NEES vs rank (only if >1 rank)

Every figure is AMS (JTECH) style (viz/ams_style.py) and written four ways: <stem>.png/.pdf is
the full figure, with legend and run metadata in a key strip under a dashed rule; <stem>_body
.png/.pdf is the same figure with that strip cropped off, for the manuscript (the strip's
content goes in the caption).

Time means are means of the per-step values. Spread is each method's own std (m/s); ROKF+rep
includes the unrepresented variance of its rep-error model, ROKF w/o rep does not.
"""
import pathlib
import re
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "viz"))
import ams_style as ams  # noqa: E402
from ams_style import LABEL, COLOR, ORDER, MS  # noqa: E402,F401  (re-exported for other viz scripts)


def load(cfg_path):
    cfg = tomllib.loads(pathlib.Path(cfg_path).read_text())
    tag = cfg["ensemble"].removeprefix("ensemble-")
    exp = PKG_ROOT / "results" / tag / cfg["name"]
    figdir = PKG_ROOT / "figure" / tag / cfg["name"]
    figdir.mkdir(parents=True, exist_ok=True)
    steps, bins, coeffs, info = [], [], [], {}
    for fd in sorted((exp / "folds").glob("*")):
        if not (fd / "fold_info.toml").exists():
            print(f"skip {fd.name}: not finished")
            continue
        info[fd.name] = tomllib.loads((fd / "fold_info.toml").read_text())
        for lst, stem in ((steps, "steps"), (bins, "bins"), (coeffs, "coeffs")):
            main = pd.read_csv(fd / f"{stem}.csv", dtype={"fold": str, "library_member": str})
            lst.append(main)
            for extra in sorted(fd.glob(f"{stem}_*.csv")):      # add-on methods (--only)
                e = pd.read_csv(extra, dtype={"fold": str, "library_member": str})
                lst.append(e[~e.method.isin(set(main.method))])
    if not steps:
        sys.exit(f"no finished folds under {exp}")
    cat = lambda l: pd.concat(l, ignore_index=True)
    return cfg, exp, figdir, cat(steps), cat(bins), cat(coeffs), info


def methods_in(df):
    return [m for m in ORDER if m in set(df.method)]


def stag(s):
    return f"s{int(round(100 * s)):03d}"


def summarize(steps, info):
    g = steps.groupby(["fold", "sensors", "sigma", "rank", "method"])

    def agg(d):
        half = d[d.step > d.step.max() // 2]
        return pd.Series({
            "rmse_full": d.rmse_full.mean(), "rmse_region": d.rmse_region.mean(),
            "rmse_region_2ndhalf": half.rmse_region.mean(),
            "spread_region": d.spread_region.mean(),
            "spread_over_rmse_region": d.spread_region.mean() / d.rmse_region.mean(),
            "nis": d.nis.mean(), "nees": d.nees.mean(),
        })
    s = g.apply(agg).reset_index()
    s["truth_met_dir_deg"] = s.fold.map(lambda f: info[f]["truth_met_dir_deg"])
    s["truth_speed_ms"] = s.fold.map(lambda f: info[f]["truth_speed_ms"])
    return s


# ------------------------------------------------------------------ shared bits
def region_name(cfg):
    return cfg["region"].capitalize()


def run_info(sens, sig, rank=None, fold=None, extra=None):
    """Grey metadata line for the key strip (goes in the caption once cropped)."""
    parts = []
    if fold is not None:
        parts.append(f"Fold {fold} (truth = member {fold})")
    parts.append(f"sensors: {sens}")
    parts.append(rf"sensor noise $\sigma$ = {sig:g} {MS}")
    if rank is not None:
        parts.append(rf"rank $r$ = {rank}")
    if extra:
        parts.append(extra)
    return "; ".join(parts)


# ------------------------------------------------------------------ figures
def fig_loo_summary(summ, cfg, figdir):
    """Per-method distribution over LOO folds; methods on a shared y axis, one panel per metric."""
    pr = cfg["primary_rank"]
    for (sens, sig), d in summ[summ["rank"] == pr].groupby(["sensors", "sigma"]):
        meths = methods_in(d)
        panels = [("rmse_region", f"{region_name(cfg)} RMSE ({MS})"),
                  ("spread_over_rmse_region", "Spread / RMSE"),
                  ("nis", "NIS"),
                  ("nees", rf"NEES (leading {pr} coeff.)")]
        nf = d.fold.nunique()
        meta = run_info(sens, sig, pr, extra=f"{nf} leave-one-out folds, one dot per fold; box: "
                        "quartiles; whiskers: 1.5 IQR; dashed: 1 (consistent / calibrated)")
        fig, body, key = ams.figure(ams.W2, 0.2 * len(meths) + 0.55, ams.key_height(0, info=meta))
        axs = body.subplots(1, 4, sharey=True)
        rng = np.random.default_rng(0)
        for a, (col, lab) in zip(axs, panels):
            for i, m in enumerate(meths):
                v = d[d.method == m][col].dropna()
                if v.empty:
                    a.text(0.5, i, "n/a", transform=a.get_yaxis_transform(), ha="center",
                           va="center", fontsize=6, color="0.6")
                    continue
                a.boxplot(v, positions=[i], widths=0.55, showfliers=False, orientation="horizontal",
                          boxprops=dict(lw=0.6, color="0.3"), whiskerprops=dict(lw=0.6, color="0.3"),
                          capprops=dict(lw=0.6, color="0.3"),
                          medianprops=dict(color=COLOR[m], lw=1.6))
                jit = rng.uniform(-0.16, 0.16, len(v))
                a.scatter(v, i + jit, s=5, color=COLOR[m], lw=0, zorder=3, alpha=0.9)
            a.set_xscale("log")
            a.set_xlabel(lab)
            a.tick_params(axis="y", length=0)
            a.spines["left"].set_visible(False)
            if col != "rmse_region":
                ams.unity(a, axis="x")
            ams.log_ticks(a, "x")
        axs[0].set_yticks(range(len(meths)), [LABEL[m] for m in meths])
        axs[0].set_ylim(len(meths) - 0.5, -0.5)
        for i in range(0, len(meths), 2):            # light row banding for readability
            for a in axs:
                a.axhspan(i - 0.5, i + 0.5, color="0.95", lw=0, zorder=0)
        ams.panel_labels(axs)
        ams.key_strip(key, info=meta)
        ams.save(fig, figdir / f"loo_summary_{sens}_{stag(sig)}", body=body)


def fig_perf(steps, cfg, figdir):
    pr = cfg["primary_rank"]
    d0 = steps[steps["rank"] == pr]
    for (fold, sens, sig), d in d0.groupby(["fold", "sensors", "sigma"]):
        meths = methods_in(d)
        meta = run_info(sens, sig, pr, fold=fold, extra="dashed: 1 (consistent / calibrated)")
        fig, body, key = ams.figure(ams.W2, 4.0, ams.key_height(len(meths), ncol=5, info=meta))
        axs = body.subplots(2, 2, sharex=True)
        ax = axs.ravel()
        for m in meths:
            g = d[d.method == m]
            kw = ams.line(m, lw=ams.METHOD[m]["lw"] * 0.8)
            ax[0].plot(g.time, g.rmse_region, **kw)
            ax[1].plot(g.time, g.spread_region / g.rmse_region, **kw)
            ax[2].plot(g.time, g.nis, **kw)
            ax[3].plot(g.time, g.nees, **kw)
        labs = [f"{region_name(cfg)} RMSE ({MS})", "Spread / RMSE", "NIS",
                rf"NEES (leading {pr} coeff.)"]
        for i, (a, lab) in enumerate(zip(ax, labs)):
            a.set_yscale("log")
            a.set_ylabel(lab)
            if i:
                ams.unity(a)
            ams.log_ticks(a)
        for a in axs[-1]:
            a.set_xlabel("Time (s)")
        ax[0].set_xlim(d.time.min(), d.time.max())
        ams.panel_labels(ax)
        h, l = ams.handles(meths)
        ams.key_strip(key, h, l, info=meta, ncol=5)
        ams.save(fig, figdir / f"perf_fold{fold}_{sens}_{stag(sig)}", body=body)


def fig_coeffs(coeffs, info, cfg, figdir, n_modes=4):
    pr = cfg["primary_rank"]
    c = coeffs[((coeffs["rank"] == pr) & coeffs.method.str.startswith("rokf")) | (coeffs["rank"] == 0)]
    for (fold, sens, sig), d in c.groupby(["fold", "sensors", "sigma"]):
        nrm = np.sqrt(3 * info[fold]["domain_cells"])
        meths = [m for m in methods_in(d) if m not in ("obs_mean",)]
        meta = run_info(sens, sig, pr, fold=fold) + "\n" + (
            r"(a)–(d): $e_k = (\hat\alpha_k - a_k)/\sqrt{d}$, error in POD coefficient $k$; "
            r"shading: $\pm 2\sigma$; ensemble methods projected on the basis; "
            r"(e): $z_k^2 = (\hat\alpha_k - a_k)^2/\sigma_k^2$; dashed: 1")
        fig, body, key = ams.figure(ams.W2, 6.2, ams.key_height(len(meths), ncol=4, info=meta))
        axs = body.subplots(n_modes + 1, 1, height_ratios=[1] * n_modes + [1.25])
        for mode in range(1, n_modes + 1):
            a = axs[mode - 1]
            if mode > 1:
                a.sharex(axs[0])
            for m in meths:
                g = d[(d.method == m) & (d["mode"] == mode)]
                err = (g.alpha - g.truth) / nrm
                a.plot(g.time, err, **ams.line(m, lw=ams.METHOD[m]["lw"] * 0.8))
                if g.sigma_alpha.notna().any():
                    band = 2 * g.sigma_alpha / nrm
                    a.fill_between(g.time, err - band, err + band, color=COLOR[m], lw=0,
                                   alpha=0.07 if m == "prior_mean" else 0.14,
                                   zorder=ams.METHOD[m]["z"] - 1)
            a.axhline(0, color="0.25", lw=0.5, zorder=1)
            a.set_ylabel(rf"$e_{{{mode}}}$ ({MS})")
            if mode < n_modes:
                a.tick_params(labelbottom=False)
        axs[n_modes - 1].set_xlabel("Time (s)")
        axs[0].set_xlim(d.time.min(), d.time.max())
        a = axs[-1]
        withσ = [m for m in meths if d[d.method == m].sigma_alpha.notna().any()]
        modes = np.sort(d["mode"].unique())
        w = 0.8 / max(len(withσ), 1)
        for q, m in enumerate(withσ):
            g = d[d.method == m]
            z2 = (((g.alpha - g.truth) / g.sigma_alpha) ** 2).groupby(g["mode"]).mean()
            a.bar(modes + (q - (len(withσ) - 1) / 2) * w, z2.reindex(modes).values, w,
                  color=COLOR[m], lw=0)
        a.set_yscale("log"); ams.unity(a)
        a.set_xticks(modes); a.set_xlim(modes[0] - 0.6, modes[-1] + 0.6)
        a.tick_params(axis="x", length=0)
        a.set_xlabel(r"POD mode $k$"); a.set_ylabel(r"Mean $z_k^2$")
        body.align_ylabels(axs)
        ams.panel_labels(axs)
        h, l = ams.handles(meths)
        ams.key_strip(key, h, l, ncol=4, info=meta)
        ams.save(fig, figdir / f"coeffs_fold{fold}_{sens}_{stag(sig)}", body=body)


def _nan(a):
    """Masked netCDF slice → float ndarray with NaN outside the analysis domain (np.nanpercentile
    ignores masks, so masked input gives NaN colour limits)."""
    return np.ma.filled(np.ma.asarray(a, dtype=float), np.nan)


def fig_snapshots(exp, info, cfg, figdir):
    import netCDF4
    rows = ["truth", "pod_oracle", "rokf_rep", "rokf_norep", "rokf_single", "rokf_static", "enoi", "enkf", "library",
            "obs_mean", "prior_mean"]
    rowlab = {"truth": "Truth", **LABEL}
    for f in sorted((exp / "folds").glob("*/fields/snap_*.nc")):
        fold = f.parent.parent.name
        m = re.search(r"\(([-\d.]+) to ([-\d.]+) m\)", info[fold]["region_description"])
        ylo, yhi = (float(m.group(1)), float(m.group(2))) if m else (None, None)
        with netCDF4.Dataset(f) as ds:
            x = ds["xPos"][:] / 1e3; y = ds["yPos"][:] / 1e3
            sens, sig = ds.sensors, float(ds.sigma)
            steps = ds["step"][:]; zs = ds["z_agl"][:]
            times = ds["time"][:] if "time" in ds.variables else None
            sxyz = ds["sensor_xyz"][:].T / 1e3   # file dims (xyz, sensor) → (sensor, xyz)
            have = [r for r in rows if f"{r}_u" in ds.variables]
            has_std = "rokf_rep_std_u" in ds.variables
            for iz, z in enumerate(zs):
                nr, nc = len(have) + int(has_std), len(steps)
                panel = min(0.76, (ams.MAX_H - 0.6) / nr)
                ok = np.isfinite(np.hypot(_nan(ds["truth_u"][0, iz]), _nan(ds["truth_v"][0, iz])))
                ext = (x[ok].min(), x[ok].max(), y[ok].min(), y[ok].max())
                meta = run_info(sens, sig, cfg["primary_rank"], fold=fold, extra=f"z = {z:g} m AGL") + \
                    f"\ntriangles: sensors; dashed: {cfg['region']} region bounds; domain " \
                    f"{ext[1] - ext[0]:.1f} km × {ext[3] - ext[2]:.1f} km; colour scale: 1st–99th " \
                    "percentile of truth speed"
                fig, body, key = ams.figure(ams.W2, panel * nr + 0.45, ams.key_height(0, info=meta))
                axs = body.subplots(nr, nc, squeeze=False, sharex=True, sharey=True,
                                    gridspec_kw=dict(wspace=0.02, hspace=0.02))
                # Python sees the Julia-written vars as (snap, zlev, y, x); [:, iz] → (snap, y, x)
                tru = np.hypot(_nan(ds["truth_u"][:, iz]), _nan(ds["truth_v"][:, iz]))
                vmin, vmax = np.nanpercentile(tru, [1, 99])
                for ir, r in enumerate(have):
                    spd = np.hypot(_nan(ds[f"{r}_u"][:, iz]), _nan(ds[f"{r}_v"][:, iz]))
                    for js in range(nc):
                        im = axs[ir, js].pcolormesh(x, y, spd[js], vmin=vmin, vmax=vmax,
                                                    cmap="viridis", shading="auto", rasterized=True)
                    axs[ir, 0].set_ylabel(rowlab.get(r, r), fontsize=7, rotation=0, ha="right",
                                          va="center", labelpad=4)
                cb = body.colorbar(im, ax=axs[:len(have), :], shrink=0.5, aspect=30, pad=0.01)
                cb.set_label(f"Horizontal wind speed ({MS})")
                if has_std:
                    sd = np.hypot(_nan(ds["rokf_rep_std_u"][:, iz]), _nan(ds["rokf_rep_std_v"][:, iz]))
                    for js in range(nc):
                        ims = axs[-1, js].pcolormesh(x, y, sd[js], cmap="magma", shading="auto",
                                                     rasterized=True)
                    axs[-1, 0].set_ylabel("ROKF + rep\nstd. dev.", fontsize=7, rotation=0, ha="right",
                                          va="center", labelpad=4)
                    cbs = body.colorbar(ims, ax=axs[-1, :], shrink=0.9, aspect=8, pad=0.01)
                    cbs.set_label(f"Std. dev. ({MS})", fontsize=7)
                for js in range(nc):
                    tl = f"$t$ = {times[js]:g} s" if times is not None else f"Step {steps[js]}"
                    axs[0, js].set_title(tl, fontsize=7, pad=3)
                for a in axs.ravel():
                    a.plot(sxyz[:, 0], sxyz[:, 1], "^", color="w", ms=2, mec="k", mew=0.3)
                    if ylo is not None:
                        for yy in (ylo, yhi):
                            a.axhline(yy / 1e3, color="w", lw=0.5, ls=(0, (3, 2)))
                    a.set_aspect("equal")
                    a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])
                    a.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
                    for s in a.spines.values():
                        s.set_visible(True); s.set_linewidth(0.4)
                # one set of coordinates, on the bottom-left panel
                a = axs[-1, 0]
                a.tick_params(bottom=True, labelbottom=True, length=2, labelsize=6)
                a.set_xlabel("x (km)", fontsize=7, labelpad=1)
                a.xaxis.set_major_locator(mticker.MultipleLocator(2))
                ams.key_strip(key, info=meta)
                ams.save(fig, figdir / f"snapshot_fold{fold}_{sens}_{stag(sig)}_z{int(z):03d}",
                         body=body)


def fig_bins(bins, cfg, figdir):
    pr = cfg["primary_rank"]
    b = bins[bins["rank"] == pr]
    for (sens, sig), d in b.groupby(["sensors", "sigma"]):
        prior = d[d.method == "prior_mean"].set_index(["fold", "bin_lo_m"]).rmse
        meths = methods_in(d)
        meta = run_info(sens, sig, pr, extra=f"median over {d.fold.nunique()} folds; shading in (a): "
                        "interquartile range; dashed in (b): 1 (no skill)")
        fig, body, key = ams.figure(ams.W2, 2.6, ams.key_height(len(meths), ncol=5, info=meta))
        axs = body.subplots(1, 2)
        for m in meths:
            g = d[d.method == m]
            q = g.groupby("bin_lo_m").rmse.quantile([0.25, 0.5, 0.75]).unstack()
            xs = np.arange(len(q))
            kw = ams.line(m, marker=ams.METHOD[m]["marker"], ms=3.5)
            axs[0].plot(xs, q[0.5], **kw)
            axs[0].fill_between(xs, q[0.25], q[0.75], color=COLOR[m], alpha=0.12, lw=0,
                                zorder=ams.METHOD[m]["z"] - 1)
            if not prior.empty:
                r = (g.set_index(["fold", "bin_lo_m"]).rmse / prior).groupby("bin_lo_m").median()
                axs[1].plot(xs, r.reindex(q.index).values, **kw)
        edges = sorted(d.bin_lo_m.unique())
        hi = d.groupby("bin_lo_m").bin_hi_m.first()
        lab = [f"≥{int(lo)}" if np.isinf(hi[lo]) else f"{int(lo)}–{int(hi[lo])}" for lo in edges]
        for a in axs:
            a.set_xticks(range(len(lab)), lab, rotation=30, ha="right", rotation_mode="anchor")
            a.set_xlabel("Distance to nearest sensor (m)")
            a.set_yscale("log")
        axs[0].set_ylabel(f"RMSE ({MS})")
        axs[1].set_ylabel("RMSE / prior-mean RMSE")
        ams.unity(axs[1])
        ams.panel_labels(axs)
        h, l = ams.handles(meths, marker=True)
        ams.key_strip(key, h, l, ncol=5, info=meta)
        ams.save(fig, figdir / f"bins_{sens}_{stag(sig)}", body=body)


def fig_rank_sweep(summ, cfg, figdir):
    if summ["rank"].nunique() < 2:
        return
    for (sens, sig), d in summ.groupby(["sensors", "sigma"]):
        meths = methods_in(d)
        meta = run_info(sens, sig, extra=f"median and interquartile range over {d.fold.nunique()} "
                        "folds; dashed lines: methods that do not use the rank-$r$ basis; "
                        "dashed grey in (b), (c): 1 (consistent)")
        fig, body, key = ams.figure(ams.W2, 2.3, ams.key_height(len(meths), ncol=5, info=meta))
        axs = body.subplots(1, 3)
        shown = []
        for m in meths:
            g = d[d.method == m]
            for a, col in zip(axs, ["rmse_region", "nis", "nees"]):
                q = g.groupby("rank")[col].quantile([0.25, 0.5, 0.75]).unstack()
                if q[0.5].isna().all():
                    continue
                kw = ams.line(m, marker=ams.METHOD[m]["marker"] if m.startswith("rokf") else None)
                if not (m.startswith("rokf") or m == "pod_oracle"):
                    kw["ls"] = "--"
                a.plot(q.index, q[0.5], **kw)
                a.fill_between(q.index, q[0.25], q[0.75], color=COLOR[m], alpha=0.1, lw=0,
                               zorder=ams.METHOD[m]["z"] - 1)
                if m not in shown:
                    shown.append(m)
        for a, lab in zip(axs, [f"{region_name(cfg)} RMSE ({MS})", "NIS", r"NEES (leading $r$ coeff.)"]):
            a.set_yscale("log"); a.set_ylabel(lab)
            a.set_xscale("log"); a.set_xlabel(r"Rank $r$")
            a.set_xticks(sorted(d["rank"].unique()))
            a.xaxis.set_major_formatter(mticker.ScalarFormatter())
            a.xaxis.set_minor_formatter(mticker.NullFormatter())
            ams.log_ticks(a)
        for a in axs[1:]:
            ams.unity(a)
        ams.panel_labels(axs)
        h, l = [], []
        for m in shown:
            hh, ll = ams.handles([m], marker=m.startswith("rokf"))
            if not (m.startswith("rokf") or m == "pod_oracle"):
                hh[0].set_linestyle("--")
            h += hh; l += ll
        ams.key_strip(key, h, l, ncol=5, info=meta)
        ams.save(fig, figdir / f"rank_sweep_{sens}_{stag(sig)}", body=body)


def main(cfg_path):
    ams.use()
    cfg, exp, figdir, steps, bins, coeffs, info = load(cfg_path)
    summ = summarize(steps, info)
    (exp / "combined").mkdir(exist_ok=True)
    summ.to_csv(exp / "combined" / "summary.csv", index=False)
    print(f"{len(info)} folds → {exp / 'combined' / 'summary.csv'}")
    fig_loo_summary(summ, cfg, figdir)
    fig_perf(steps, cfg, figdir)
    fig_coeffs(coeffs, info, cfg, figdir)
    fig_bins(bins, cfg, figdir)
    fig_rank_sweep(summ, cfg, figdir)
    fig_snapshots(exp, info, cfg, figdir)
    print(f"figures → {figdir}")
    pr = cfg["primary_rank"]
    tbl = summ[summ["rank"] == pr].groupby(["sensors", "sigma", "method"])[
        ["rmse_region", "spread_over_rmse_region", "nis", "nees"]].median()
    print(f"\nmedian over folds, rank {pr}:\n{tbl.to_string(float_format=lambda v: f'{v:.3f}')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else PKG_ROOT / "scripts/configs/paper-experiments-1.toml")
