#!/bin/bash
#SBATCH --job-name=bench-offline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=92
#SBATCH --mem=752G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/log/bench-offline_%j.log

# bench_offline — stage-by-stage OFFLINE cost of ROKF vs EnOI on one fold's real pool (see the
# driver header). Sized as the fold driver (92 CPU / 752G) so its stage times are comparable to
# fold_info [timings_s].offline. Cannot run beside a paper-experiments fold (per-user cap 96/768G).
#
#   sbatch slurm/bench_offline.sh scripts/configs/paper-experiments-1.toml 00
#   sbatch --cpus-per-task=4 --mem=16G --time=01:00:00 slurm/bench_offline.sh <cfg> 00 --smoke
set -euo pipefail
source /home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/slurm/common.sh
CFG=${1:?usage: sbatch slurm/bench_offline.sh <config.toml> [fold] [--smoke] [--all-ranks]}
CFG=$(cd "$SESP_ROOT" && realpath "$CFG")
echo "config: $CFG"
precompile_julia
run_jl bench_offline.jl "$CFG" "${@:2}"
echo "Job finished at $(date)"
