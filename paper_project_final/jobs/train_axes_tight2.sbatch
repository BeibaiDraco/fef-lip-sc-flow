#!/bin/bash
#SBATCH --job-name=train_axes_tight2
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=1-23%23
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/train_axes_tight2_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/train_axes_tight2_%A_%a.err

# =============================================================================
# TRAIN AXES WITH TIGHTENED SEARCH RANGES — ALL SEVEN CASES
#
# Tightened parameters (vs original):
#   Saccade-aligned search: [-150, 0] ms   (was [-200, 0] in tight)
#   Stimulus-aligned search: [0, 200] ms   (was [50, 250] in tight)
#   Max window length: 200 ms              (unchanged)
#
# THE SEVEN CASES:
#   Same-alignment (both C and S sacc-aligned):
#     Case i:   Sacc C&S, horizontal
#     Case ii:  Sacc C&S, pooled
#     Case iii: Sacc C&S, vertical
#   Cross-alignment (stim-C vs sacc-S):
#     Case iv:  Stim-C(horiz) vs Sacc-S(horiz)
#     Case v:   Stim-C(pooled) vs Sacc-S(pooled)
#     Case vi:  Stim-C(vert) vs Sacc-S(horiz)
#   Cross-orientation same-alignment (both sacc, pre-saccade):
#     Case vii: Sacc-C(vert) vs Sacc-S(horiz), both [-200, 0] ms
#
# Required axes (correct-only, out/):
#   Case i:   axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2
#   Case ii:  axes_peakbin_saccCS-sacc-pooled-20mssw-tight2
#   Case iii: axes_peakbin_saccCS-sacc-vertical-20mssw-tight2
#   Case iv:  axes_peakbin_stimC-stim-horizontal-20mssw-tight2 (C)
#             + S from Case i
#   Case v:   axes_peakbin_stimC-stim-pooled-20mssw-tight2 (C)
#             + S from Case ii
#   Case vi:  axes_peakbin_stimC-stim-vertical-20mssw-tight2 (C)
#             + S from Case i
#   Case vii: C from Case iii + S from Case i
#
# Usage:
#   sbatch jobs/train_axes_tightened.sbatch
#   FORCE_RETRAIN=1 sbatch jobs/train_axes_tightened.sbatch
#   FILTER_MODE=correctonly sbatch jobs/train_axes_tightened.sbatch
# =============================================================================

set -euo pipefail

FILTER_MODE="${FILTER_MODE:-both}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"

# ------------ Paths & env ------------
BASE="/project/bdoiron/dracoxu/rct-fsflow"
PROJECT="$BASE/paper_project_final"
SID_LIST="$PROJECT/sid_list.txt"

module purge
module load python/3.11.9
source "$BASE/runtime/venv/bin/activate"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PAPER_HOME="$PROJECT"
export PAPER_DATA="$PROJECT/RCT_02"
export PYTHONPATH="$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"
mkdir -p logs

TASK_ID="${SLURM_ARRAY_TASK_ID:-1}"

if [[ ! -f "$SID_LIST" ]]; then
  ls -1 "$PROJECT/out/sacc" | grep -E '^[0-9]{8}$' > "$SID_LIST" 2>/dev/null || \
  ls -1 "$PAPER_DATA" | grep -E '^[0-9]{8}$' > "$SID_LIST"
fi

SID="$(sed -n "${TASK_ID}p" "$SID_LIST" || true)"
if [[ -z "${SID:-}" ]]; then
  echo "[WARN] No SID for task $TASK_ID" >&2
  exit 0
fi

echo "=============================================================="
echo "TRAIN AXES (TIGHT2) - ALL SEVEN CASES - Session $SID"
echo "Filter mode: $FILTER_MODE, Force retrain: $FORCE_RETRAIN"
echo "=============================================================="

# ------------ Common Parameters ------------
PT_MIN=200
SLIDING_WINDOW_MS=20
SLIDING_STEP_MS=10

# === TIGHTENED SEARCH PARAMETERS ===
SEARCH_RANGE_STIM="0.00:0.20"
SEARCH_RANGE_SACC="-0.15:0.00"

SEARCH_STEP_MS=20
SEARCH_LEN_MS="50 100 150 200"

SEARCH_SCORE_MODE="peak_bin_auc"
SEARCH_TOL="0.01"
STIM_TIEBREAK="shortest_then_earliest"
SACC_TIEBREAK="shortest_then_closest0"

NORM="global"
CLF="logreg"
C_GRID="0.1 0.3 1 3 10"
LDA_SHRINKAGE="auto"

# =============================================================================
# Helper function (same as train_axes_all_cases.sbatch)
# =============================================================================
train_axes() {
  local OUT_ROOT="$1"
  local ALIGN="$2"
  local FEATURES="$3"
  local ORIENTATION="$4"
  local TAG="$5"
  local LABEL="$6"
  
  local AXES_DIR="$OUT_ROOT/$ALIGN/$SID/axes/$TAG"
  
  if [[ -d "$AXES_DIR" ]]; then
    if [[ "$FORCE_RETRAIN" -eq 1 ]]; then
      echo "[overwrite] $LABEL - removing existing axes"
      rm -rf "$AXES_DIR"
    else
      echo "[skip] $LABEL - already exists (use FORCE_RETRAIN=1 to overwrite)"
      return 0
    fi
  fi
  
  local SEARCH_RANGE TIEBREAK
  if [[ "$ALIGN" == "stim" ]]; then
    SEARCH_RANGE="$SEARCH_RANGE_STIM"
    TIEBREAK="$STIM_TIEBREAK"
  else
    SEARCH_RANGE="$SEARCH_RANGE_SACC"
    TIEBREAK="$SACC_TIEBREAK"
  fi
  
  echo ""
  echo "------------------------------------------------------------"
  echo "[train] $LABEL"
  echo "  Align: $ALIGN, Features: $FEATURES, Orientation: $ORIENTATION"
  echo "  Search range: $SEARCH_RANGE (TIGHTENED)"
  echo "  Window lengths: $SEARCH_LEN_MS ms (max 200)"
  echo "  Tag: $TAG"
  echo "------------------------------------------------------------"
  
  local SEARCH_FLAGS=""
  local RANGE_FLAGS=""
  if [[ "$FEATURES" == *"C"* ]]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --searchC"
    RANGE_FLAGS="$RANGE_FLAGS --search_range_C=$SEARCH_RANGE"
  fi
  if [[ "$FEATURES" == *"S"* ]]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --searchS"
    RANGE_FLAGS="$RANGE_FLAGS --search_range_S=$SEARCH_RANGE"
  fi
  if [[ "$FEATURES" == *"R"* ]]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --searchR"
    RANGE_FLAGS="$RANGE_FLAGS --search_range_R=$SEARCH_RANGE"
  fi
  
  python cli/train_axes.py \
    --out_root "$OUT_ROOT" \
    --align "$ALIGN" \
    --sid "$SID" \
    --features $FEATURES \
    --orientation "$ORIENTATION" \
    --tag "$TAG" \
    --norm "$NORM" \
    --clf_binary "$CLF" \
    --C_grid $C_GRID \
    --lda_shrinkage "$LDA_SHRINKAGE" \
    $SEARCH_FLAGS \
    $RANGE_FLAGS \
    --search_step_ms "$SEARCH_STEP_MS" \
    --search_len_ms $SEARCH_LEN_MS \
    --search_score_mode "$SEARCH_SCORE_MODE" \
    --search_tiebreak "$TIEBREAK" \
    --search_tol "$SEARCH_TOL" \
    --sliding_window_ms "$SLIDING_WINDOW_MS" \
    --sliding_step_ms "$SLIDING_STEP_MS" \
    --pt_min_ms_sacc "$PT_MIN" \
    --pt_min_ms_stim "$PT_MIN"
  
  echo "[done] $TAG"
}

# =============================================================================
# CORRECT-ONLY (out/)
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  echo ""
  echo "=============================================================="
  echo "TRAINING TIGHTENED AXES - CORRECT-ONLY (out/)"
  echo "=============================================================="
  
  # --- SACC-ALIGNED C+S (Cases i, ii, iii; S reused for iv, v, vi, vii) ---
  
  # Case i: Sacc C+S, horizontal
  train_axes "$PROJECT/out" "sacc" "C S" "horizontal" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" \
    "Case i: Sacc C+S, horizontal (correct-only)"
  
  # Case ii: Sacc C+S, pooled
  train_axes "$PROJECT/out" "sacc" "C S" "pooled" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2" \
    "Case ii: Sacc C+S, pooled (correct-only)"
  
  # Case iii: Sacc C+S, vertical (C reused for Case vii)
  train_axes "$PROJECT/out" "sacc" "C S" "vertical" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2" \
    "Case iii: Sacc C+S, vertical (correct-only)"
  
  # --- STIM-ALIGNED C only (Cases iv, v, vi) ---
  
  # Case iv: Stim C, horizontal
  train_axes "$PROJECT/out" "stim" "C" "horizontal" \
    "axes_peakbin_stimC-stim-horizontal-20mssw-tight2" \
    "Case iv: Stim C, horizontal (correct-only)"
  
  # Case v: Stim C, pooled
  train_axes "$PROJECT/out" "stim" "C" "pooled" \
    "axes_peakbin_stimC-stim-pooled-20mssw-tight2" \
    "Case v: Stim C, pooled (correct-only)"
  
  # Case vi: Stim C, vertical
  train_axes "$PROJECT/out" "stim" "C" "vertical" \
    "axes_peakbin_stimC-stim-vertical-20mssw-tight2" \
    "Case vi: Stim C, vertical (correct-only)"
fi

# =============================================================================
# ALL-TRIALS (out_nofilter/)
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  echo ""
  echo "=============================================================="
  echo "TRAINING TIGHTENED AXES - ALL-TRIALS (out_nofilter/)"
  echo "=============================================================="
  
  # --- SACC-ALIGNED C+S ---
  train_axes "$PROJECT/out_nofilter" "sacc" "C S" "horizontal" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" \
    "Case i: Sacc C+S, horizontal (all-trials)"
  
  train_axes "$PROJECT/out_nofilter" "sacc" "C S" "pooled" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2_nofilter" \
    "Case ii: Sacc C+S, pooled (all-trials)"
  
  train_axes "$PROJECT/out_nofilter" "sacc" "C S" "vertical" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2_nofilter" \
    "Case iii: Sacc C+S, vertical (all-trials)"
  
  # --- STIM-ALIGNED C only ---
  train_axes "$PROJECT/out_nofilter" "stim" "C" "horizontal" \
    "axes_peakbin_stimC-stim-horizontal-20mssw-tight2_nofilter" \
    "Case iv: Stim C, horizontal (all-trials)"
  
  train_axes "$PROJECT/out_nofilter" "stim" "C" "pooled" \
    "axes_peakbin_stimC-stim-pooled-20mssw-tight2_nofilter" \
    "Case v: Stim C, pooled (all-trials)"
  
  train_axes "$PROJECT/out_nofilter" "stim" "C" "vertical" \
    "axes_peakbin_stimC-stim-vertical-20mssw-tight2_nofilter" \
    "Case vi: Stim C, vertical (all-trials)"
fi

echo ""
echo "=============================================================="
echo "[done] All tightened axes training complete for SID=$SID"
echo "=============================================================="
