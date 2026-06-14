#!/bin/bash
#SBATCH --job-name=train_pt300
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=1-23%23
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/train_pt300_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/train_pt300_%A_%a.err

# =============================================================================
# TRAIN AXES WITH PT>300 — ALL THREE VERSIONS
#
# Purpose: Retrain all axes with PT_MIN=300 ms (stricter RT filter) to ensure
# motor contamination doesn't leak into axis directions, especially for
# stimulus-aligned category axes.
#
# Three versions (all with PT>300 safe zone: stim pre-sacc, sacc post-stim):
#   ORIGINAL: Search stim [0.00,0.30], sacc [-0.30,0.00], len 50-250ms
#   TIGHT:    Search stim [0.00,0.30], sacc [-0.30,0.00], len 50-200ms
#   TIGHT2:   Search stim [0.00,0.20], sacc [-0.30,0.00], len 50-200ms
#
# Axes are saved with "-pt300" suffix (or "-pt300_nofilter" for all-trials)
# so they don't overwrite existing axes.
#
# Usage:
#   sbatch jobs/train_axes_pt300_all_versions.sbatch
#   FILTER_MODE=alltrials sbatch jobs/train_axes_pt300_all_versions.sbatch
# =============================================================================

set -euo pipefail

FILTER_MODE="${FILTER_MODE:-both}"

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
echo "TRAIN AXES (PT>300) - ALL VERSIONS - Session $SID"
echo "Filter mode: $FILTER_MODE"
echo "=============================================================="

# ------------ STRICTER RT FILTER ------------
PT_MIN=300

# Common params
SLIDING_WINDOW_MS=20
SLIDING_STEP_MS=10
SEARCH_STEP_MS=20
SEARCH_SCORE_MODE="peak_bin_auc"
SEARCH_TOL="0.01"
STIM_TIEBREAK="shortest_then_earliest"
SACC_TIEBREAK="shortest_then_closest0"
NORM="global"
CLF="logreg"
C_GRID="0.1 0.3 1 3 10"
LDA_SHRINKAGE="auto"

# =============================================================================
# Generic training helper
# =============================================================================
train_axes() {
  local OUT_ROOT="$1"
  local ALIGN="$2"
  local FEATURES="$3"
  local ORIENTATION="$4"
  local TAG="$5"
  local LABEL="$6"
  local SEARCH_RANGE_STIM_LOCAL="$7"
  local SEARCH_RANGE_SACC_LOCAL="$8"
  local SEARCH_LEN_MS_LOCAL="$9"

  local AXES_DIR="$OUT_ROOT/$ALIGN/$SID/axes/$TAG"

  # Always retrain (these are new tags)
  if [[ -d "$AXES_DIR" ]]; then
    echo "[overwrite] $LABEL - removing existing axes"
    rm -rf "$AXES_DIR"
  fi

  local SEARCH_RANGE TIEBREAK
  if [[ "$ALIGN" == "stim" ]]; then
    SEARCH_RANGE="$SEARCH_RANGE_STIM_LOCAL"
    TIEBREAK="$STIM_TIEBREAK"
  else
    SEARCH_RANGE="$SEARCH_RANGE_SACC_LOCAL"
    TIEBREAK="$SACC_TIEBREAK"
  fi

  echo ""
  echo "------------------------------------------------------------"
  echo "[train] $LABEL"
  echo "  Align: $ALIGN, Features: $FEATURES, Orientation: $ORIENTATION"
  echo "  Search range: $SEARCH_RANGE, PT_MIN: $PT_MIN"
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
    --search_len_ms $SEARCH_LEN_MS_LOCAL \
    --search_score_mode "$SEARCH_SCORE_MODE" \
    --search_tiebreak "$TIEBREAK" \
    --search_tol "$SEARCH_TOL" \
    --sliding_window_ms "$SLIDING_WINDOW_MS" \
    --sliding_step_ms "$SLIDING_STEP_MS" \
    --pt_min_ms_sacc "$PT_MIN" \
    --pt_min_ms_stim "$PT_MIN"

  echo "[done] $TAG"
}


# #############################################################################
#  ORIGINAL VERSION: stim [0.00,0.30], sacc [-0.30,0.00], lens 50-250
#  (PT>300 guarantees stim window is pre-saccade, sacc window is post-stim)
# #############################################################################
run_train_original() {
  local OUT_ROOT="$1"
  local AX_SUFFIX="$2"  # "-pt300" or "-pt300_nofilter"
  local LABEL_SUFFIX="$3"

  local SR_STIM="0.00:0.30"
  local SR_SACC="-0.30:0.00"
  local LENS="50 100 150 200 250"

  echo ""
  echo "  ========== ORIGINAL VERSION ($LABEL_SUFFIX) =========="

  # Sacc C+S, horizontal (Cases i, provides S for iii,v)
  train_axes "$OUT_ROOT" "sacc" "C S" "horizontal" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "ORIG: Sacc C+S, horizontal ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Sacc C+S, pooled (Case ii, provides S for iv)
  train_axes "$OUT_ROOT" "sacc" "C S" "pooled" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "ORIG: Sacc C+S, pooled ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Sacc C+S, vertical (Case vi)
  train_axes "$OUT_ROOT" "sacc" "C S" "vertical" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "ORIG: Sacc C+S, vertical ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Stim C, vertical (Case iii)
  train_axes "$OUT_ROOT" "stim" "C" "vertical" \
    "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" \
    "ORIG: Stim C, vertical ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Stim C, pooled (Case iv)
  train_axes "$OUT_ROOT" "stim" "C" "pooled" \
    "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" \
    "ORIG: Stim C, pooled ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Stim C, horizontal (Case v)
  train_axes "$OUT_ROOT" "stim" "C" "horizontal" \
    "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" \
    "ORIG: Stim C, horizontal ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"
}


# #############################################################################
#  TIGHT VERSION: stim [0.00,0.30], sacc [-0.30,0.00], lens 50-200
#  (Relaxed from [0.05,0.25] — PT>300 ensures stim window is pre-saccade)
# #############################################################################
run_train_tight() {
  local OUT_ROOT="$1"
  local AX_SUFFIX="$2"  # "-tight-pt300" or "-tight-pt300_nofilter"
  local LABEL_SUFFIX="$3"

  local SR_STIM="0.00:0.30"
  local SR_SACC="-0.30:0.00"
  local LENS="50 100 150 200"

  echo ""
  echo "  ========== TIGHT VERSION ($LABEL_SUFFIX) =========="

  # Sacc C+S: horiz, pooled, vertical
  train_axes "$OUT_ROOT" "sacc" "C S" "horizontal" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "TIGHT: Sacc C+S, horizontal ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  train_axes "$OUT_ROOT" "sacc" "C S" "pooled" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "TIGHT: Sacc C+S, pooled ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  train_axes "$OUT_ROOT" "sacc" "C S" "vertical" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "TIGHT: Sacc C+S, vertical ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Stim C: horiz, pooled, vertical
  train_axes "$OUT_ROOT" "stim" "C" "horizontal" \
    "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" \
    "TIGHT: Stim C, horizontal ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  train_axes "$OUT_ROOT" "stim" "C" "pooled" \
    "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" \
    "TIGHT: Stim C, pooled ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  train_axes "$OUT_ROOT" "stim" "C" "vertical" \
    "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" \
    "TIGHT: Stim C, vertical ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"
}


# #############################################################################
#  TIGHT2 VERSION: stim [0.00,0.20], sacc [-0.30,0.00], lens 50-200
#  (stim range unchanged; sacc relaxed to [-0.30,0.00] with PT>300 guarantee)
# #############################################################################
run_train_tight2() {
  local OUT_ROOT="$1"
  local AX_SUFFIX="$2"  # "-tight2-pt300" or "-tight2-pt300_nofilter"
  local LABEL_SUFFIX="$3"

  local SR_STIM="0.00:0.20"
  local SR_SACC="-0.30:0.00"
  local LENS="50 100 150 200"

  echo ""
  echo "  ========== TIGHT2 VERSION ($LABEL_SUFFIX) =========="

  # Sacc C+S: horiz, pooled, vertical
  train_axes "$OUT_ROOT" "sacc" "C S" "horizontal" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "TIGHT2: Sacc C+S, horizontal ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  train_axes "$OUT_ROOT" "sacc" "C S" "pooled" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "TIGHT2: Sacc C+S, pooled ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  train_axes "$OUT_ROOT" "sacc" "C S" "vertical" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "TIGHT2: Sacc C+S, vertical ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Stim C: horiz, pooled, vertical
  train_axes "$OUT_ROOT" "stim" "C" "horizontal" \
    "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" \
    "TIGHT2: Stim C, horizontal ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  train_axes "$OUT_ROOT" "stim" "C" "pooled" \
    "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" \
    "TIGHT2: Stim C, pooled ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  train_axes "$OUT_ROOT" "stim" "C" "vertical" \
    "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" \
    "TIGHT2: Stim C, vertical ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"
}


# =============================================================================
# Run all versions
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  echo ""
  echo "=============================================================="
  echo "CORRECT-ONLY TRIALS (out/) — PT>300"
  echo "=============================================================="

  run_train_original "$PROJECT/out"    "-pt300"    "correct-only"
  run_train_tight    "$PROJECT/out"    "-tight-pt300"    "correct-only"
  run_train_tight2   "$PROJECT/out"    "-tight2-pt300"   "correct-only"
fi

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  echo ""
  echo "=============================================================="
  echo "ALL TRIALS (out_nofilter/) — PT>300"
  echo "=============================================================="

  run_train_original "$PROJECT/out_nofilter"  "-pt300_nofilter"         "all-trials"
  run_train_tight    "$PROJECT/out_nofilter"  "-tight-pt300_nofilter"   "all-trials"
  run_train_tight2   "$PROJECT/out_nofilter"  "-tight2-pt300_nofilter"  "all-trials"
fi

echo ""
echo "=============================================================="
echo "[done] All PT>300 axes training complete for SID=$SID"
echo "=============================================================="
