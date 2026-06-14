#!/bin/bash
#SBATCH --job-name=behav_acc
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/behav_acc_%j.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/behav_acc_%j.err

# =============================================================================
# BEHAVIORAL ACCURACY: C×S Interaction by Orientation
#
# Tests prediction from neural geometry:
#   - Aligned axes (Monkey S vertical) → C×S interaction in accuracy
#   - Orthogonal axes (all other conditions) → no interaction
#
# Uses the SAME session list as the cross-AUC analysis (sid_list.txt).
#
# Usage:
#   sbatch jobs/behavioral_accuracy.sbatch
#   PT_MIN=300 sbatch jobs/behavioral_accuracy.sbatch
#   PT_MIN=0 SID_LIST=all_sessions.txt sbatch jobs/behavioral_accuracy.sbatch
# =============================================================================

set -euo pipefail

PT_MIN="${PT_MIN:-280}"
SID_LIST="${SID_LIST:-}"

# ------------ Paths & env ------------
BASE="/project/bdoiron/dracoxu/rct-fsflow"
PROJECT="$BASE/paper_project_final"

module purge
module load python/3.11.9
source "$BASE/runtime/venv/bin/activate"

export PAPER_HOME="$PROJECT"
export PAPER_DATA="$PROJECT/RCT_02"
export PYTHONPATH="$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"
mkdir -p logs

# ------------ Session list ------------
if [[ -z "$SID_LIST" ]]; then
  SID_LIST="$PROJECT/sid_list.txt"
fi

if [[ ! -f "$SID_LIST" ]]; then
  echo "[error] Session list not found: $SID_LIST"
  exit 1
fi

echo "=============================================================="
echo "BEHAVIORAL ACCURACY ANALYSIS"
echo "=============================================================="
echo "[info] Session list: $SID_LIST"
echo "[info] PT_MIN: $PT_MIN"

# ------------ Run with PT filter ------------
PT_TAG="pt${PT_MIN}"

echo ""
echo "--- Running with PT > ${PT_MIN} ms ---"
python cli/behavioral_accuracy.py \
  --data_root "$PAPER_DATA" \
  --sid_list "$SID_LIST" \
  --out_dir "out/behavioral" \
  --pt_min_ms "$PT_MIN" \
  --tag "${PT_TAG}_correctonly"

# ------------ Also run WITHOUT PT filter for comparison ------------
echo ""
echo "--- Running WITHOUT PT filter (all trials) ---"
python cli/behavioral_accuracy.py \
  --data_root "$PAPER_DATA" \
  --sid_list "$SID_LIST" \
  --out_dir "out/behavioral" \
  --tag "all_trials"

# ------------ All sessions, all trials (for PT-trajectory analysis) ---------
echo ""
echo "--- Running ALL sessions, all trials (PT-trajectory + standard) ---"
python cli/behavioral_accuracy.py \
  --data_root "$PAPER_DATA" \
  --sid_list "$PROJECT/sid_list_all.txt" \
  --out_dir "out/behavioral" \
  --tag "all_sessions_all_trials" \
  --pt_bin_ms 20 --pt_range 0 500 \
  --sw_window_ms 50 --sw_step_ms 1 --sw_range 0 400

echo ""
echo "[done] Behavioral accuracy analysis complete"
