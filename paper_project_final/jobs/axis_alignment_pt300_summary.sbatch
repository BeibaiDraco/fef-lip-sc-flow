#!/bin/bash
#SBATCH --job-name=pt300_sum
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/pt300_sum_%j.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/pt300_sum_%j.err

# =============================================================================
# PT>300 ALIGNMENT SUMMARY — ALL THREE VERSIONS
#
# Run AFTER:
#   1. train_axes_pt300_all_versions.sbatch
#   2. axis_alignment_pt300_all_versions.sbatch
#
# Generates comparison figures and CSV across all versions.
# Output: out/axis_alignment_pt300_summary/
# =============================================================================

set -euo pipefail

BASE="/project/bdoiron/dracoxu/rct-fsflow"
PROJECT="$BASE/paper_project_final"

module purge
module load python/3.11.9
source "$BASE/runtime/venv/bin/activate"

export PAPER_HOME="$PROJECT"
export PYTHONPATH="$PAPER_HOME/cli:$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"

echo "=============================================================="
echo "PT>300 ALIGNMENT SUMMARY — ALL THREE VERSIONS"
echo "=============================================================="

python cli/pt300_summary.py

echo "[done] Summary complete"
