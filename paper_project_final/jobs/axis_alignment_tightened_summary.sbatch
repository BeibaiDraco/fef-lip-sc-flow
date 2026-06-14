#!/bin/bash
#SBATCH --job-name=align_tight_sum
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/align_tight_sum_%j.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/align_tight_sum_%j.err

# =============================================================================
# TIGHTENED ALIGNMENT SUMMARY — ALL SEVEN CASES
#
# Generates the full set of figures and statistics for the tightened
# 7-case analysis, mirroring the original 6-case summary:
#
#   alignment_summary/:  histograms, scatter, boxplot, bar chart
#   temporal/:           temporal alignment curves
#   window_comparison/:  per-case CS windows, absolute timeline
#
# All output goes to: out/axis_alignment_all_cases_figs_tightened/
# Does NOT overwrite any original figures.
#
# Run AFTER:
#   1. train_axes_tightened.sbatch
#   2. axis_alignment_tightened.sbatch
#   2b. axis_stability_tightened.sbatch (optional, for stability scatter)
#   3. temporal_alignment_tightened.sbatch (optional, for temporal figs)
#
# Usage:
#   sbatch jobs/axis_alignment_tightened_summary.sbatch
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
echo "TIGHTENED ALIGNMENT SUMMARY — ALL SEVEN CASES"
echo "=============================================================="

python cli/tightened_summary.py

echo "[done] Summary complete"
