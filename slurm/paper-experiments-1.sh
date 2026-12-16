#!/bin/bash
#SBATCH --job-name=paper-exp-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=92
#SBATCH --mem=752G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-11%1
#SBATCH --output=/home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/log/paper-exp-1_%A_%a.log

# paper-experiments-1 — one LOO fold per array task (task i → the config's i-th fold; tasks past
# the last fold exit cleanly). Then render figures with paper-experiments-1-figures.sh:
#
#   CFG=scripts/configs/paper-experiments-1.toml
#   J=$(sbatch --parsable slurm/paper-experiments-1.sh $CFG)
#   sbatch --dependency=afterany:$J slurm/paper-experiments-1-figures.sh $CFG
#
# Add-on mode (methods added after folds ran; see the driver header), one job over listed folds:
#   sbatch --array=0 --mem=300G slurm/paper-experiments-1.sh <cfg> 00,01,02 --only=rokf_single
#
# Override the array for fewer folds, e.g. the smoke config (2 folds):
#   sbatch --array=0-1 slurm/paper-experiments-1.sh scripts/configs/paper-experiments-1-smoke.toml
#
# Memory (lowvar, 12 members, full record n_snap=0 → 268 post-spin-up snapshots/member, N≈3216):
# member cache ≈ 470 GB (0.146 GB per member-snapshot, measured) + truth grid copy + inner LOO fold
# bases + RepErrorLR factors ≈ 7 GB/rank + EnOI/EnKF gains ≈ 20 GB → ~650 GB. The cluster is one
# 1 TB node, so folds run one at a time (%1). (n_snap = 67 needed ~260 GB.)
# Timing pilot (2026-11-24): sbatch --array=4 slurm/paper-experiments-1.sh <cfg>   (fold 04)
# Sized 92 CPU / 752G (not the 96 / 768G per-user QOS cap) so a 4 CPU / 16G figures job can run
# beside the next fold: chain one figures job per fold with --dependency=afterany:<job>_<task>.
set -euo pipefail
source /home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/slurm/common.sh
CFG=${1:?usage: sbatch slurm/paper-experiments-1.sh <config.toml>}
CFG=$(cd "$SESP_ROOT" && realpath "$CFG")
echo "config: $CFG"
precompile_julia
run_jl paper-experiments-1.jl "$CFG" "${@:2}"   # optional: <folds> --only=<methods>
echo "Job finished at $(date)"
