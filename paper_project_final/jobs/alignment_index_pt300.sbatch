#!/bin/bash
#SBATCH --job-name=ai_pt300
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-6
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/ai_pt300_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/ai_pt300_%A_%a.err

# =============================================================================
# POOLED ALIGNMENT INDEX (AI) — revised null distributions (job array)
#
# Each array task (0-6) runs ONE case. All 7 run in parallel.
# After the array finishes, run figures separately:
#
#   # Submit this array job:
#   sbatch jobs/alignment_index_pt300.sbatch
#
#   # After all 7 tasks finish, generate combined figures:
#   sbatch --dependency=afterok:$JOBID jobs/alignment_index_pt300_figures.sbatch
#
#   Or set FILTER_MODE:
#   FILTER_MODE=alltrials sbatch jobs/alignment_index_pt300.sbatch
#   FILTER_MODE=both sbatch jobs/alignment_index_pt300.sbatch
# =============================================================================

set -euo pipefail

FILTER_MODE="${FILTER_MODE:-both}"

# ------------ Map array index to case name ------------
CASES=(case_i case_ii case_iii case_iv case_v case_vi case_vii)
CASE="${CASES[$SLURM_ARRAY_TASK_ID]}"

# ------------ Paths & env ------------
BASE="/project/bdoiron/dracoxu/rct-fsflow"
PROJECT="$BASE/paper_project_final"

module purge
module load python/3.11.9
source "$BASE/runtime/venv/bin/activate"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PAPER_HOME="$PROJECT"
export PYTHONPATH="$PAPER_HOME/cli:$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"
mkdir -p logs

# ------------ Parameters ------------
K=12
N_NULL=5000
N_NULL_SHUFFLE=1000
SEED=42
PT_MIN=300
NULL_METHOD="both"

echo "=============================================================="
echo "POOLED AI — task $SLURM_ARRAY_TASK_ID → $CASE"
echo "  Filter mode: $FILTER_MODE"
echo "  Null method: $NULL_METHOD"
echo "  K=$K, N_NULL=$N_NULL, N_NULL_SHUFFLE=$N_NULL_SHUFFLE"
echo "=============================================================="

# =============================================================================
# Run one case (both cond_modes), skip figures
# =============================================================================

run_case() {
  local FILTER="$1"
  echo ""
  echo "--- $CASE / $FILTER ---"

  python cli/alignment_index_pooled.py \
    --filter "$FILTER" \
    --cond_mode both \
    --null_method "$NULL_METHOD" \
    --K "$K" \
    --n_null "$N_NULL" \
    --n_null_shuffle "$N_NULL_SHUFFLE" \
    --seed "$SEED" \
    --pt_min_ms "$PT_MIN" \
    --cases "$CASE" \
    --skip_figures
}

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  run_case "correctonly"
fi

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  run_case "alltrials"
fi

echo ""
echo "[done] $CASE complete"
