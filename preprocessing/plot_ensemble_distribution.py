# plot_ensemble_distribution.py
# cgf cego6160@colorado.edu
#
# Plot the 2D Gaussian prior over (wind speed, wind direction) as filled
# contours, and overlay scatter points for the sampled ensemble members
# (all runs, since each is truth once under LOO) and the prior mean. Reads ensemble_config.json written by
# create_synthetic_ensemble_sim.py.

#
# usage: python plot_ensemble_distribution.py [ensemble-lowvar] [--dir-halfwidth 80]
#   ensemble name defaults to $SESP_ENSEMBLE, then ensemble-highvar.
#   --dir-halfwidth fixes the direction axis to mu +/- that many degrees so
#   ensembles with different sigma_dir are visually comparable (the default
#   +/-4 sigma autoscale makes every same-seed LHS ensemble look identical).

import argparse
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "viz"))
import ams_style as ams

REPO_ROOT = "/home/cego6160/workspace/ensemble_runs_paper"
FIG_DIR   = os.path.join(REPO_ROOT, "SESP-WFE", "preprocessing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ensemble", nargs="?",
                    default=os.environ.get("SESP_ENSEMBLE", "ensemble-highvar"))
    ap.add_argument("--dir-halfwidth", type=float, default=None,
                    help="fixed direction-axis half-width [deg] about the prior mean")
    args = ap.parse_args()

    config_in = os.path.join(REPO_ROOT, args.ensemble, "ensemble_config.json")
    tag = args.ensemble.removeprefix("ensemble-")
    fig_out = os.path.join(FIG_DIR, f"ensemble_distribution_{tag}.png")
    print(f"reading {config_in}")
    with open(config_in) as f:
        cfg = json.load(f)

    ens   = cfg["ensemble"]
    mu    = np.array([ens["mu_spd_ms"],   ens["mu_dir_deg"]])
    sigma = np.array([ens["sigma_spd_ms"], ens["sigma_dir_deg"]])

    # Evaluation is leave-one-out: every run (incl. the one labelled "truth" in the
    # config, which sits at the prior mean) is truth exactly once, so all runs are
    # plotted identically as members of one pool.
    members = cfg["prior_members"] + [cfg["truth_member"]]

    m_spd = np.array([m["spd_ms"]      for m in members])
    m_dir = np.array([m["met_dir_deg"] for m in members])

    # --- Gaussian grid (independent dims -> product of 1D Gaussians) ---
    spd = np.linspace(mu[0] - 4 * sigma[0], mu[0] + 4 * sigma[0], 400)
    hw = args.dir_halfwidth if args.dir_halfwidth else 4 * sigma[1]
    dir_ = np.linspace(mu[1] - hw, mu[1] + hw, 400)
    SPD, DIR = np.meshgrid(spd, dir_)
    # Mahalanobis radius in units of sigma (prior is diagonal)
    R = np.hypot((SPD - mu[0]) / sigma[0], (DIR - mu[1]) / sigma[1])

    # --- Plot (AMS single column, no title; legend/metadata in a croppable key strip) ---
    ams.use()
    info = (f"Prior $\\mu$ = ({mu[1]:g}\u00b0, {mu[0]:g} {ams.MS}); "
            f"$\\sigma$ = ({sigma[1]:g}\u00b0, {sigma[0]:g} {ams.MS}); "
            f"{ens['sampler'].replace('gaussian_lhs', 'Gaussian LHS')}; "
            "each run is truth once (LOO)")
    fig, body, key = ams.figure(ams.W1, body_h=3.0,
                                key_h=ams.key_height(2, ncol=2, info=info, width=ams.W1))
    ax = body.subplots()

    # Density is a monotone function of R, so discrete 1/2/3-sigma bands carry the same
    # information as a colorbar of unnormalized density, and read in grayscale.
    bands = ["#c6dbef", "#9ecae1", "#6baed6"]   # 2-3, 1-2, 0-1 sigma
    ax.contourf(DIR, SPD, R, levels=[0, 1, 2, 3], colors=bands[::-1], zorder=0)
    ax.contour(DIR, SPD, R, levels=[1, 2, 3], colors="0.35", linewidths=0.5,
               linestyles="--", zorder=1)
    # label the rings along the +speed axis
    for k in (1, 2, 3):
        ax.annotate(f"{k}$\\sigma$", (mu[1], mu[0] + k * sigma[0]), xytext=(0, 1.5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=6, color="0.3", zorder=2)

    # prior mean drawn under the members: one run sits exactly at the mean, and its dot
    # stays visible inside the cross
    ax.scatter(mu[1], mu[0], marker="+", s=90, c="0.15", linewidths=0.8, zorder=4)
    ax.scatter(m_dir, m_spd, s=12, c="k", zorder=5, linewidths=0)

    ax.set_xlim(dir_[0], dir_[-1])
    ax.set_ylim(spd[0], spd[-1])
    ax.set_box_aspect(1)   # equal sigma-units per axis -> rings render as circles
    ax.set_xlabel("Wind direction (\u00b0)")
    ax.set_ylabel(f"Wind speed ({ams.MS})")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.tick_params(direction="out")

    handles = [Line2D([], [], ls="none", marker="o", ms=3.5, mfc="k", mec="none"),
               Line2D([], [], ls="none", marker="+", ms=6, mec="0.15", mew=0.8)]
    labels = [f"Ensemble runs ($N$ = {len(members)})", "Prior mean"]
    ams.key_strip(key, handles, labels, info=info, ncol=2)

    stem = os.path.splitext(fig_out)[0]
    ams.save(fig, stem, body=body)
    print(f"wrote {stem}[_body].pdf|png")


if __name__ == "__main__":
    main()
