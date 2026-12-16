"""runtime_skill_cost.py — skill vs computational cost, ROKF vs EnOI (paper-experiments-1).

    python viz/runtime_skill_cost.py [scripts/configs/paper-experiments-1.toml] [--sigma=0.1]

Pairs the LOO skill (folds/*/steps*.csv, rake sensors) with the benchmark timings
(runtime/online.csv from scripts/bench_runtime.jl; runtime/offline_stages.csv from
scripts/bench_offline.jl, if present) on MATCHED OUTPUT: a method's per-step cost is the cost of
producing the field it is scored on, i.e.
    full domain   ROKF: update + Φ[:,1:r] α  (step_full)       EnOI: x̄ + K d          (update)
    wake region   ROKF: update + Φ_reg α     (step_region)     EnOI: x̄_reg + K_reg d  (update_region)
Timings use the benchmark's largest BLAS thread count.

Writes
  figure/<tag>/<name>/runtime_skill_cost_s<σ×100>{,_body}.{png,pdf}
      (a) full-domain RMSE vs per-step cost, (b) wake-region RMSE vs per-step cost,
      (c) EnOI ÷ ROKF full-field step cost vs observation count m, with the bandwidth bound (m+1)/r
  results/<tag>/<name>/runtime/cost_summary.csv
      per method (and rank): offline / per-layout / per-step costs, amortized per-step cost for a
      K-step deployment, and the fixed- and moving-sensor per-step ratios to EnOI
"""
import pathlib
import re
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "viz"))
import ams_style as ams  # noqa: E402

K_DEPLOY = {"record": 268, "week": 7 * 24 * 3600 // 6}     # steps (6 s cadence)
SKILL_METHODS = ["rokf_rep", "rokf_norep", "rokf_static", "enoi"]


def load_skill(exp, sigma):
    frames = []
    for f in sorted((exp / "folds").glob("*/steps*.csv")):
        frames.append(pd.read_csv(f, dtype={"fold": str, "library_member": str},
                                  usecols=["fold", "sensors", "sigma", "rank", "method",
                                           "rmse_full", "rmse_region"]))
    s = pd.concat(frames)
    s = s[(s.sensors == "rake") & np.isclose(s.sigma, sigma) & s.method.isin(SKILL_METHODS)]
    s = s.drop_duplicates(["fold", "rank", "method", "rmse_full", "rmse_region"])
    fold_mean = s.groupby(["method", "rank", "fold"])[["rmse_full", "rmse_region"]].mean()
    out = fold_mean.groupby(["method", "rank"]).mean()
    out["n_folds"] = fold_mean.groupby(["method", "rank"]).size()
    return out.reset_index()


def load_online(rt):
    o = pd.read_csv(rt / "online.csv")
    if "m" not in o.columns:                                   # pre-12.15 schema: rake only
        o.insert(4, "m", 45)
    o = o[o.blas_threads == o.blas_threads.max()]
    return o


def t(o, method, item, rank=0, m=45, sweep=False):
    """Median time of one item. sweep=True prefers the random-sensor sweep row (at m = 45 both the
    rake and the sweep have one); either falls back to the other if its row is missing."""
    r = o[(o.method == method) & (o.item == item) & (o["rank"] == rank) & (o.m == m)]
    is_sw = r.note.fillna("").str.startswith("sweep")
    pick = r[is_sw == sweep]
    pick = pick if len(pick) else r
    return float(pick.median_s.iloc[0]) if len(pick) else np.nan


def main(cfg_path, sigma):
    cfg = tomllib.loads(pathlib.Path(cfg_path).read_text())
    tag = cfg["ensemble"].removeprefix("ensemble-")
    exp = PKG_ROOT / "results" / tag / cfg["name"]
    rt = exp / "runtime"
    figdir = PKG_ROOT / "figure" / tag / cfg["name"]
    figdir.mkdir(parents=True, exist_ok=True)
    ranks = sorted(cfg["ranks"])

    skill = load_skill(exp, sigma)
    o = load_online(rt)
    nthr = int(o.blas_threads.max())
    stages = pd.read_csv(rt / "offline_stages.csv") if (rt / "offline_stages.csv").exists() else None

    # ---- per-step costs on matched output -------------------------------------------------
    cost = {}
    for r in ranks:
        upd = t(o, "rokf_rep", "update", r)
        full = t(o, "rokf_rep", "step_full", r)
        reg = t(o, "rokf_rep", "step_region", r)
        if np.isnan(full):                                     # older benchmark: compose
            full = upd + t(o, "rokf", "reconstruct_full", r)
            reg = upd + t(o, "rokf", "reconstruct_region", r)
        cost[("rokf", r)] = dict(update=upd, full=full, region=reg,
                                 moving_full=t(o, "rokf_rep", "moving_step_full", r),
                                 alpha_enoi=t(o, "enoi", "update_alpha", r))
    enoi = dict(full=t(o, "enoi", "update"), region=t(o, "enoi", "update_region"))

    # ---- figure ---------------------------------------------------------------------------
    ams.use()
    info = (f"lowvar LOO, {skill.n_folds.max()} folds; rake (m = 45); σ = {sigma} {ams.MS}; "
            f"per-step wall clock, BLAS {nthr} threads; ROKF variants share one cost curve "
            f"(same algebra); EnKF omitted (diverges)")
    meths = ["rokf_rep", "rokf_norep", "rokf_static", "enoi"]
    fig, body, key = ams.figure(ams.W2, body_h=2.3, key_h=ams.key_height(len(meths) + 1, 5, info))
    ax = body.subplots(1, 3)
    for k, (col, which) in enumerate((("rmse_full", "full"), ("rmse_region", "region"))):
        a = ax[k]
        for meth in meths[:-1]:
            sk = skill[skill.method == meth].set_index("rank")
            xs = [cost[("rokf", r)][which] for r in ranks if r in sk.index]
            ys = [sk.loc[r, col] for r in ranks if r in sk.index]
            a.plot(xs, ys, **ams.line(meth, marker=ams.METHOD[meth]["marker"]))
            if meth == "rokf_rep":
                for r, x_, y_ in zip([r for r in ranks if r in sk.index], xs, ys):
                    a.annotate(f"{r}", (x_, y_), xytext=(2, 2), textcoords="offset points", fontsize=6,
                               color=ams.COLOR[meth])
        ye = skill[skill.method == "enoi"][col].mean()
        a.plot([enoi[which]], [ye], ls="none", **{kk: v for kk, v in ams.line("enoi").items() if kk != "ls"},
               marker=ams.METHOD["enoi"]["marker"])
        for f_, lab in ((1, None), (10, "÷10")):
            a.axvline(enoi[which] / f_, color="0.6", lw=0.5, ls=":" if f_ > 1 else "-", zorder=1)
            if lab:
                a.text(enoi[which] / f_, 1.0, lab, transform=a.get_xaxis_transform(), fontsize=6,
                       color="0.4", ha="right", va="top")
        a.set_xscale("log")
        a.set_xlabel("Per-step cost (s)")
        a.set_ylabel(("Full-domain" if which == "full" else "Wake-region") + f" RMSE ({ams.MS})")

    # (c) ratio vs m
    a = ax[2]
    sweep_m = sorted(o[(o.method == "enoi") & (o.item == "update")].m.unique())
    sweep_r = sorted(o[(o.method == "rokf_rep") & (o.item == "update") & (o.m != 45)]["rank"].unique())
    for i, r in enumerate(sweep_r):
        rec = t(o, "rokf", "reconstruct_full", r)
        rat = [t(o, "enoi", "update", 0, m, sweep=True) / (t(o, "rokf_rep", "update", r, m, sweep=True) + rec)
               for m in sweep_m]
        c = ["#D55E00", "#E69F00", "#882255"][i % 3]
        a.plot(sweep_m, rat, color=c, marker="o", ms=3, lw=0.9, label=f"$r$ = {r}")
        a.plot(sweep_m, [(m + 1) / r for m in sweep_m], color=c, lw=0.6, ls="--")
    a.axhline(10, color="0.6", lw=0.5, ls=":")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("Observations $m$"); a.set_ylabel("EnOI ÷ ROKF full-field step cost")
    if sweep_r:
        a.legend(loc="upper left", fontsize=6, title="dashed: $(m+1)/r$", title_fontsize=6)
    ams.panel_labels(ax)
    h, lab = ams.handles(meths, marker=True)
    ams.key_strip(key, h, lab, info=info, ncol=4)
    stem = figdir / f"runtime_skill_cost_s{int(round(sigma * 100)):03d}"
    ams.save(fig, stem, body=body)
    print(f"figure → {stem}.png")

    # ---- cost summary ----------------------------------------------------------------------
    def stage(method, name, rank=0, m=0):
        if stages is None:
            return np.nan
        s = stages[(stages.method == method) & (stages.stage == name) & (stages["rank"] == rank) & (stages.m == m)]
        return float((s.seconds * s.cpus).iloc[0]) if len(s) else np.nan

    rows = []
    pod = stage("rokf", "pod_basis", max(ranks)) + stage("rokf", "prior_Q", max(ranks))
    enoi_off = stage("enoi", "pool_mean")
    enoi_lay = stage("enoi", "HBH", m=45) + stage("enoi", "BH", m=45) + stage("enoi", "gain", m=45)
    enoi_mov = stage("enoi", "moving_step", m=45)
    for r in ranks:
        c = cost[("rokf", r)]
        sk = skill[(skill.method == "rokf_rep") & (skill["rank"] == r)]
        lay = (t(o, "rokf", "H", r) + t(o, "rokf_rep", "Rrep", r) + t(o, "rokf", "obs_factor", r)) * nthr
        rows.append(dict(method="rokf_rep", rank=r,
                         rmse_full=float(sk.rmse_full.iloc[0]) if len(sk) else np.nan,
                         rmse_region=float(sk.rmse_region.iloc[0]) if len(sk) else np.nan,
                         offline_cpu_s=pod + stage("rokf", "rep_error", r), layout_cpu_s=lay,
                         step_alpha_s=c["update"], step_full_s=c["full"], step_region_s=c["region"],
                         moving_step_full_s=c["moving_full"],
                         ratio_full=enoi["full"] / c["full"], ratio_region=enoi["region"] / c["region"],
                         ratio_alpha=c["alpha_enoi"] / c["update"],
                         ratio_moving=(enoi_mov / 92) / c["moving_full"] if stages is not None else np.nan))
    ske = skill[skill.method == "enoi"]
    rows.append(dict(method="enoi", rank=0, rmse_full=ske.rmse_full.mean(), rmse_region=ske.rmse_region.mean(),
                     offline_cpu_s=enoi_off, layout_cpu_s=enoi_lay, step_alpha_s=np.nan,
                     step_full_s=enoi["full"], step_region_s=enoi["region"],
                     moving_step_full_s=enoi_mov / 92 if stages is not None else np.nan))
    cs = pd.DataFrame(rows)
    for name, kd in K_DEPLOY.items():                          # CPU-s per step, offline amortized
        cs[f"amortized_cpu_s_per_step_{name}"] = ((cs.offline_cpu_s + cs.layout_cpu_s) / kd
                                                  + cs.step_full_s * nthr)
    cs.to_csv(rt / "cost_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(cs.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"→ {rt / 'cost_summary.csv'}")
    if stages is None:
        print("note: no offline_stages.csv yet (bench_offline.jl) — offline/amortized/moving columns are NaN")


if __name__ == "__main__":
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    m = re.search(r"--sigma=([\d.]+)", " ".join(sys.argv))
    main(pos[0] if pos else PKG_ROOT / "scripts/configs/paper-experiments-1.toml",
         float(m.group(1)) if m else 0.1)
