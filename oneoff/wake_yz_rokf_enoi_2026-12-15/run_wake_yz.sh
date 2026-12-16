#!/bin/bash
#SBATCH --job-name=wake-yz
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/oneoff/wake_yz_rokf_enoi_2026-12-15/wake_yz_%j.log
set -euo pipefail
export SESP_ENSEMBLE=ensemble-lowvar
source /home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/slurm/common.sh
D=$SESP_ROOT/oneoff/wake_yz_rokf_enoi_2026-12-15
julia --startup-file=no --threads=4 $D/wake_yz.jl "${1:-04}" "${2:-0.1}" "${3:-10}" "${4:-134}" "${5:-3000}"
