#!/bin/bash
#SBATCH --job-name=train_ax
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=1-23%23
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/train_ax_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/train_ax_%A_%a.err

# =============================================================================
# PARAMETERIZED AXIS TRAINING — "original" version only
#
# Accepts PT_MIN as env var.  Windows and search ranges scale with PT:
#   stim [0.00, PT/1000],  sacc [-PT/1000, 0.00]
#   search lens capped at PT_MIN
#
# Usage:
#   PT_MIN=300 sbatch jobs/train_axes.sbatch
#   PT_MIN=280 FILTER_MODE=both sbatch jobs/train_axes.sbatch
#   PT_MIN=250 FILTER_MODE=correctonly sbatch jobs/train_axes.sbatch
# =============================================================================

set -euo pipefail

PT_MIN="${PT_MIN:-300}"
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
echo "TRAIN AXES (PT>$PT_MIN) — Session $SID"
echo "Filter mode: $FILTER_MODE"
echo "=============================================================="

# ------------ Dynamic search ranges & lens ------------
PT_S=$(echo "scale=4; $PT_MIN / 1000" | bc)

SR_STIM="0.00:${PT_S}"
SR_SACC="-${PT_S}:0.00"

# Build LENS: 50 100 150 ... up to PT_MIN (in steps of 50)
LENS=""
for l in 50 100 150 200 250 300; do
  if (( l <= PT_MIN )); then
    LENS="$LENS $l"
  fi
done
LENS="${LENS# }"  # trim leading space

# ------------ Common params ------------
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

  local SEARCH_FLAGS=""
  if [[ "$FEATURES" == *"C"* ]]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --searchC --search_range_C=$SEARCH_RANGE_STIM_LOCAL"
  fi
  if [[ "$FEATURES" == *"S"* ]]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --searchS --search_range_S=$SEARCH_RANGE_SACC_LOCAL"
  fi

  echo ""
  echo "  [$LABEL]"
  echo "    Tag: $TAG"
  echo "    Search: $SEARCH_RANGE  len: $SEARCH_LEN_MS_LOCAL"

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


# =============================================================================
# ORIGINAL version — dynamic windows from PT_MIN
# =============================================================================
run_train_original() {
  local OUT_ROOT="$1"
  local AX_SUFFIX="$2"
  local LABEL_SUFFIX="$3"

  echo ""
  echo "  ========== ORIGINAL VERSION ($LABEL_SUFFIX) =========="

  # Sacc C+S, horizontal
  train_axes "$OUT_ROOT" "sacc" "C S" "horizontal" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "ORIG: Sacc C+S, horizontal ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Sacc C+S, pooled
  train_axes "$OUT_ROOT" "sacc" "C S" "pooled" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "ORIG: Sacc C+S, pooled ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Sacc C+S, vertical
  train_axes "$OUT_ROOT" "sacc" "C S" "vertical" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "ORIG: Sacc C+S, vertical ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Stim C, vertical
  train_axes "$OUT_ROOT" "stim" "C" "vertical" \
    "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" \
    "ORIG: Stim C, vertical ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Stim C, pooled
  train_axes "$OUT_ROOT" "stim" "C" "pooled" \
    "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" \
    "ORIG: Stim C, pooled ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"

  # Stim C, horizontal
  train_axes "$OUT_ROOT" "stim" "C" "horizontal" \
    "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" \
    "ORIG: Stim C, horizontal ($LABEL_SUFFIX)" \
    "$SR_STIM" "$SR_SACC" "$LENS"
}


# =============================================================================
# Run
# =============================================================================
PT_TAG="pt${PT_MIN}"

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  echo ""
  echo "=============================================================="
  echo "CORRECT-ONLY TRIALS (out/) — PT>$PT_MIN"
  echo "=============================================================="
  run_train_original "$PROJECT/out" "-${PT_TAG}" "correct-only"
fi

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  echo ""
  echo "=============================================================="
  echo "ALL TRIALS (out_nofilter/) — PT>$PT_MIN"
  echo "=============================================================="
  run_train_original "$PROJECT/out_nofilter" "-${PT_TAG}_nofilter" "all-trials"
fi

echo ""
echo "=============================================================="
echo "[done] All PT>$PT_MIN axes training complete for SID=$SID"
echo "=============================================================="
