#!/bin/bash
#SBATCH --job-name=paper-exp-1-fig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=/home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/log/paper-exp-1-fig_%j.log

# Figures + combined summary for a paper-experiments-1 config (viz/paper_experiments_1_figures.py).
# Works on whatever folds have finished, so it can run after a partial array.
#   sbatch slurm/paper-experiments-1-figures.sh scripts/configs/paper-experiments-1.toml
set -euo pipefail
source /home/cego6160/workspace/ensemble_runs_paper/SESP-WFE/slurm/common.sh
CFG=${1:?usage: sbatch slurm/paper-experiments-1-figures.sh <config.toml>}
CFG=$(cd "$SESP_ROOT" && realpath "$CFG")
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate fasteddy
python "$VIZ_DIR/paper_experiments_1_figures.py" "$CFG"
echo "Job finished at $(date)"
