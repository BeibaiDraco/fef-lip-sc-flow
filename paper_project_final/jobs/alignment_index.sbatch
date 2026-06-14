#!/bin/bash
#SBATCH --job-name=ai_pool
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-6
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/ai_pool_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/ai_pool_%A_%a.err

# =============================================================================
# PARAMETERIZED POOLED ALIGNMENT INDEX (AI) — per monkey, per balance mode
#
# Each array task (0-6) runs ONE case.  Supports monkey separation and
# trial-balancing modes.
#
# Usage:
#   PT_MIN=300 MONKEY=M BALANCE=none sbatch jobs/alignment_index.sbatch
#   PT_MIN=280 MONKEY=S BALANCE=joint sbatch jobs/alignment_index.sbatch
#   PT_MIN=300 MONKEY=both BALANCE=saccade FILTER_MODE=correctonly sbatch jobs/alignment_index.sbatch
# =============================================================================

set -euo pipefail

PT_MIN="${PT_MIN:-300}"
MONKEY="${MONKEY:-both}"
BALANCE="${BALANCE:-none}"
FILTER_MODE="${FILTER_MODE:-both}"

CASES=(case_i case_ii case_iii case_iv case_v case_vi case_vii)
CASE="${CASES[$SLURM_ARRAY_TASK_ID]}"

# ------------ Paths & env ------------
BASE="/project/bdoiron/dracoxu/rct-fsflow"
PROJECT="$BASE/paper_project_final"

module purge
module load python/3.11.9
source "$BASE/runtime/venv/bin/activate"

export PAPER_HOME="$PROJECT"
export PYTHONPATH="$PAPER_HOME/cli:$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"
mkdir -p logs

# ------------ Parameters ------------
K=12
N_NULL=5000
N_NULL_SHUFFLE=1000
SEED=42
NULL_METHOD="both"

echo "=============================================================="
echo "POOLED AI — task $SLURM_ARRAY_TASK_ID → $CASE"
echo "  PT_MIN: $PT_MIN  |  Monkey: $MONKEY  |  Balance: $BALANCE"
echo "  Filter mode: $FILTER_MODE"
echo "  Null method: $NULL_METHOD"
echo "  K=$K, N_NULL=$N_NULL, N_NULL_SHUFFLE=$N_NULL_SHUFFLE"
echo "=============================================================="

run_case() {
  local FILTER="$1"
  echo ""
  echo "--- $CASE / $FILTER / monkey=$MONKEY / bal=$BALANCE ---"

  python cli/alignment_index_pooled.py \
    --filter "$FILTER" \
    --cond_mode both \
    --null_method "$NULL_METHOD" \
    --K "$K" \
    --n_null "$N_NULL" \
    --n_null_shuffle "$N_NULL_SHUFFLE" \
    --seed "$SEED" \
    --pt_min_ms "$PT_MIN" \
    --monkey "$MONKEY" \
    --balance "$BALANCE" \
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
echo "[done] $CASE complete (monkey=$MONKEY, balance=$BALANCE)"
