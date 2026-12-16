#!/bin/bash
#SBATCH --job-name=bench-runtime
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/log/bench-runtime_%j.log

# bench_runtime — per-method runtime (offline / per-layout / per-step online) for the paper.
# Needs the fold's cached bases (results/<tag>/<name>/bases/<fold>/). See the driver header.
#
#   sbatch slurm/bench_runtime.sh scripts/configs/paper-experiments-1.toml 00
#   sbatch --cpus-per-task=4 --mem=16G --time=01:00:00 slurm/bench_runtime.sh <cfg> 00 --smoke
#     (smoke fits beside a running 92 CPU / 752G fold under the 96 CPU / 768G per-user cap)
#   sbatch --exclusive slurm/bench_runtime.sh <cfg> 00
#     (paper numbers: the full-state steps are memory-bandwidth bound, so give it the node alone.
#      --exclusive allocates every CPU of the node; BLAS still uses --cpus-per-task threads)
set -euo pipefail
source /home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/slurm/common.sh
CFG=${1:?usage: sbatch slurm/bench_runtime.sh <config.toml> [fold] [--smoke]}
CFG=$(cd "$SESP_ROOT" && realpath "$CFG")
echo "config: $CFG"
precompile_julia
run_jl bench_runtime.jl "$CFG" "${@:2}"
echo "Job finished at $(date)"
