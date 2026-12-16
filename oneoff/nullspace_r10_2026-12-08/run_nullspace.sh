#!/bin/bash
#SBATCH --job-name=nullspace-r10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/oneoff/nullspace_r10_2026-12-08/nullspace_%j.log
# Fits beside a running paper-exp-1 fold (92 CPU / 752G of the 96 / 768G QOS).
set -euo pipefail
export SESP_ENSEMBLE=ensemble-lowvar   # the julia script pins lowvar too; this fixes the banner
source /home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/slurm/common.sh
D=$SESP_ROOT/oneoff/nullspace_r10_2026-12-08
julia --startup-file=no --threads=4 $D/nullspace_r10.jl "${1:-04}" "${2:-10}"
source /opt/miniconda3/etc/profile.d/conda.sh; conda activate fasteddy
python $D/plot_nullspace.py $D/nullspace_fold${1:-04}_r${2:-10}.nc
