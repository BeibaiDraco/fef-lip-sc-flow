#!/bin/bash
#SBATCH --job-name=ai_figs
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/ai_figs_%j.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/ai_figs_%j.err

# =============================================================================
# Generate combined AI figures from saved JSON results.
#
# Run AFTER alignment_index_pt300.sbatch array completes:
#
#   JOBID=$(sbatch --parsable jobs/alignment_index_pt300.sbatch)
#   sbatch --dependency=afterok:$JOBID jobs/alignment_index_pt300_figures.sbatch
#
# Or just run standalone after checking all array tasks finished.
# =============================================================================

set -euo pipefail

FILTER_MODE="${FILTER_MODE:-both}"

BASE="/project/bdoiron/dracoxu/rct-fsflow"
PROJECT="$BASE/paper_project_final"

module purge
module load python/3.11.9
source "$BASE/runtime/venv/bin/activate"

export PAPER_HOME="$PROJECT"
export PYTHONPATH="$PAPER_HOME/cli:$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"

echo "=============================================================="
echo "AI FIGURES — regenerating from saved JSONs"
echo "  Filter mode: $FILTER_MODE"
echo "=============================================================="

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  python cli/alignment_index_pooled.py --filter correctonly --cond_mode both --figures_only
fi

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  python cli/alignment_index_pooled.py --filter alltrials --cond_mode both --figures_only
fi

echo "[done] Figures regenerated"
