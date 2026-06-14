#!/bin/bash
#SBATCH --job-name=align_sum
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/align_sum_%j.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/align_sum_%j.err

# =============================================================================
# PARAMETERIZED ALIGNMENT SUMMARY — figures for AI + cosine alignment
#
# Generates per-monkey summary figures from saved results.
#
# Usage:
#   PT_MIN=300 MONKEY=M sbatch jobs/alignment_summary.sbatch
#   PT_MIN=280 MONKEY=both sbatch jobs/alignment_summary.sbatch
#   PT_MIN=300 MONKEY=S BALANCE=joint sbatch jobs/alignment_summary.sbatch
# =============================================================================

set -euo pipefail

PT_MIN="${PT_MIN:-300}"
MONKEY="${MONKEY:-both}"
BALANCE="${BALANCE:-none}"
FILTER_MODE="${FILTER_MODE:-both}"

# ------------ Paths & env ------------
BASE="/project/bdoiron/dracoxu/rct-fsflow"
PROJECT="$BASE/paper_project_final"

module purge
module load python/3.11.9
source "$BASE/runtime/venv/bin/activate"

export PAPER_HOME="$PROJECT"
export PYTHONPATH="$PAPER_HOME/cli:$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"

echo "=============================================================="
echo "ALIGNMENT SUMMARY — PT>$PT_MIN  Monkey: $MONKEY  Balance: $BALANCE"
echo "=============================================================="

# --- AI figures (from saved JSONs) ---
echo ""
echo "--- AI FIGURES ---"

run_ai_figures() {
  local FILTER="$1"
  echo "  [AI] filter=$FILTER monkey=$MONKEY balance=$BALANCE"
  python cli/alignment_index_pooled.py \
    --filter "$FILTER" \
    --cond_mode both \
    --pt_min_ms "$PT_MIN" \
    --monkey "$MONKEY" \
    --balance "$BALANCE" \
    --figures_only
}

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  run_ai_figures "correctonly"
fi

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  run_ai_figures "alltrials"
fi

# --- Cosine alignment summary (per-monkey boxplots) ---
echo ""
echo "--- COSINE ALIGNMENT SUMMARY ---"

# Only run "original" version for non-pt300 thresholds
if [[ "$PT_MIN" == "300" ]]; then
  VERSIONS="original tight tight2"
else
  VERSIONS="original"
fi

python cli/pt300_summary.py \
  --pt_min "$PT_MIN" \
  --monkey "$MONKEY" \
  --versions $VERSIONS

# --- TDR aggregated cross-projection figures ---
# Runs cross_projection.sbatch logic inline (non-array, per-monkey)
echo ""
echo "--- TDR AGGREGATED FIGURES ---"
PT_MIN="$PT_MIN" FILTER_MODE="$FILTER_MODE" \
  bash jobs/cross_projection.sbatch 2>&1 || \
  echo "[WARN] TDR generation had errors (non-fatal)"

echo ""
echo "[done] Summary figures generated for PT>$PT_MIN, Monkey=$MONKEY"
