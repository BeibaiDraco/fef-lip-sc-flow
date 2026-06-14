#!/bin/bash
#SBATCH --job-name=align_tight2
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=1-23%23
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/align_tight2_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/align_tight2_%A_%a.err

# =============================================================================
# AXIS ALIGNMENT (TIGHTENED) — ALL SEVEN CASES
#
# Tightened parameters:
#   Sacc search: [-150, 0] ms, Stim search: [0, 200] ms, max len: 200 ms
#
# THE SEVEN CASES:
#   Same-alignment (sacc C & S):
#     Case i:   Horizontal
#     Case ii:  Pooled
#     Case iii: Vertical
#   Cross-alignment (stim-C vs sacc-S):
#     Case iv:  Stim-C(horiz) vs Sacc-S(horiz)
#     Case v:   Stim-C(pooled) vs Sacc-S(pooled)
#     Case vi:  Stim-C(vert) vs Sacc-S(horiz)
#   Cross-orientation (sacc C & S, different trial types):
#     Case vii: Sacc-C(vert) vs Sacc-S(horiz), pre-saccade
#
# Prerequisites: run train_axes_tightened.sbatch first
#
# Usage:
#   sbatch jobs/axis_alignment_tightened.sbatch
#   FILTER_MODE=correctonly sbatch jobs/axis_alignment_tightened.sbatch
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
export PYTHONPATH="$PAPER_HOME/cli:$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"
mkdir -p logs

TASK_ID="${SLURM_ARRAY_TASK_ID:-1}"

if [[ ! -f "$SID_LIST" ]]; then
  ls -1 "$PROJECT/out/sacc" | grep -E '^[0-9]{8}$' > "$SID_LIST" 2>/dev/null || \
  ls -1 "$PAPER_DATA" | grep -E '^[0-9]{8}$' > "$SID_LIST"
fi

SID="$(sed -n "${TASK_ID}p" "$SID_LIST" || true)"
if [[ -z "${SID:-}" ]]; then
  echo "[WARN] No SID for task $TASK_ID in $SID_LIST" >&2
  exit 0
fi

echo "=============================================================="
echo "AXIS ALIGNMENT (TIGHT2) - ALL SEVEN CASES"
echo "Session: $SID (task $TASK_ID)"
echo "Filter mode: $FILTER_MODE"
echo "=============================================================="

# ------------ Common Parameters ------------
N_PERMS=1000
SEED=42
QC_THR_C=0.65
QC_THR_S=0.65
PT_MIN=200
SLIDING_WINDOW_MS=20
SLIDING_STEP_MS=10

# Tightened covariance windows (must match search ranges used for training)
WIN_SACC_START=-0.15
WIN_SACC_END=0.00
WIN_STIM_START=0.00
WIN_STIM_END=0.20

NULL_MODE="s_epoch"

# =============================================================================
# Cases i-iii: Same-alignment (both C and S on sacc)
# Uses axis_alignment_analysis.py
# =============================================================================
run_case_same_align() {
  local CASE_NUM="$1"
  local ORIENTATION="$2"
  local OUT_ROOT="$3"
  local AXES_TAG="$4"
  local TAG="$5"
  local LABEL="$6"
  
  if [[ -d "$OUT_ROOT/sacc/$SID/axes/$AXES_TAG" ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "[Case $CASE_NUM] $LABEL"
    echo "  Axes: $AXES_TAG"
    echo "  Orientation: $ORIENTATION"
    echo "  Covariance windows (SACC-aligned): C=[$WIN_SACC_START, $WIN_SACC_END], S=[$WIN_SACC_START, $WIN_SACC_END]"
    echo "------------------------------------------------------------"
    
    python cli/axis_alignment_analysis.py \
      --sid "$SID" \
      --out_root "$OUT_ROOT" \
      --mode axis_cov \
      --win_C "$WIN_SACC_START" "$WIN_SACC_END" \
      --win_S "$WIN_SACC_START" "$WIN_SACC_END" \
      --axes_tag "$AXES_TAG" \
      --orientation "$ORIENTATION" \
      --pt_min_ms "$PT_MIN" \
      --n_perms "$N_PERMS" \
      --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" \
      --qc_threshold_S "$QC_THR_S" \
      --sliding_window_ms "$SLIDING_WINDOW_MS" \
      --sliding_step_ms "$SLIDING_STEP_MS" \
      --no_rich_cond \
      --tag "$TAG"
    
    echo "[done] Case $CASE_NUM → $OUT_ROOT/sacc/alignment/$TAG/"

    # Also run shuffle+retrain null (trained-axis null)
    python cli/axis_alignment_analysis.py \
      --sid "$SID" \
      --out_root "$OUT_ROOT" \
      --mode axis_shuffle \
      --axes_tag "$AXES_TAG" \
      --orientation "$ORIENTATION" \
      --pt_min_ms "$PT_MIN" \
      --n_perms "$N_PERMS" \
      --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" \
      --qc_threshold_S "$QC_THR_S" \
      --sliding_window_ms "$SLIDING_WINDOW_MS" \
      --sliding_step_ms "$SLIDING_STEP_MS" \
      --tag "$TAG"
    
    echo "[done] Case $CASE_NUM (shuffle null) → $OUT_ROOT/sacc/alignment/$TAG/"
  else
    echo "[WARN] Axes not found: $OUT_ROOT/sacc/$SID/axes/$AXES_TAG → skipping Case $CASE_NUM"
  fi
}

# =============================================================================
# Cases iv-vii: Cross-alignment or cross-orientation
# Uses axis_alignment_cross.py
# =============================================================================
run_case_cross() {
  local CASE_NUM="$1"
  local ALIGN_C="$2"
  local ORI_C="$3"
  local AXES_TAG_C="$4"
  local WIN_C_START="$5"
  local WIN_C_END="$6"
  local ALIGN_S="$7"
  local ORI_S="$8"
  local AXES_TAG_S="$9"
  local WIN_S_START="${10}"
  local WIN_S_END="${11}"
  local OUT_ROOT="${12}"
  local TAG="${13}"
  local LABEL="${14}"
  
  if [[ -d "$OUT_ROOT/$ALIGN_C/$SID/axes/$AXES_TAG_C" ]] && [[ -d "$OUT_ROOT/$ALIGN_S/$SID/axes/$AXES_TAG_S" ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "[Case $CASE_NUM] $LABEL"
    echo "  C axes: $ALIGN_C/$AXES_TAG_C ($ORI_C)"
    echo "  S axes: $ALIGN_S/$AXES_TAG_S ($ORI_S)"
    echo "  Covariance: C=[$WIN_C_START, $WIN_C_END], S=[$WIN_S_START, $WIN_S_END]"
    echo "  Null mode: $NULL_MODE"
    echo "------------------------------------------------------------"
    
    python cli/axis_alignment_cross.py \
      --sid "$SID" \
      --out_root "$OUT_ROOT" \
      --align_C "$ALIGN_C" \
      --axes_tag_C "$AXES_TAG_C" \
      --orientation_C "$ORI_C" \
      --win_C "$WIN_C_START" "$WIN_C_END" \
      --align_S "$ALIGN_S" \
      --axes_tag_S "$AXES_TAG_S" \
      --orientation_S "$ORI_S" \
      --win_S "$WIN_S_START" "$WIN_S_END" \
      --pt_min_ms "$PT_MIN" \
      --n_perms "$N_PERMS" \
      --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" \
      --qc_threshold_S "$QC_THR_S" \
      --no_rich_cond \
      --null_mode "$NULL_MODE" \
      --null_method "both" \
      --tag "$TAG"
    
    echo "[done] Case $CASE_NUM → $OUT_ROOT/cross_alignment/$TAG/"
  else
    echo "[WARN] Axes not found for Case $CASE_NUM → skipping"
    [[ ! -d "$OUT_ROOT/$ALIGN_C/$SID/axes/$AXES_TAG_C" ]] && echo "       Missing: $ALIGN_C/$SID/axes/$AXES_TAG_C"
    [[ ! -d "$OUT_ROOT/$ALIGN_S/$SID/axes/$AXES_TAG_S" ]] && echo "       Missing: $ALIGN_S/$SID/axes/$AXES_TAG_S"
  fi
}

# =============================================================================
# CORRECT-ONLY (out/)
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  echo ""
  echo "=============================================================="
  echo "CORRECT-ONLY TRIALS (out/)"
  echo "=============================================================="
  
  # --- Same-alignment cases (i-iii) ---
  run_case_same_align "i" "horizontal" "$PROJECT/out" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" \
    "tight2_case_i_correctonly" \
    "Sacc C&S, horizontal (correct-only)"
  
  run_case_same_align "ii" "pooled" "$PROJECT/out" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2" \
    "tight2_case_ii_correctonly" \
    "Sacc C&S, pooled (correct-only)"
  
  run_case_same_align "iii" "vertical" "$PROJECT/out" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2" \
    "tight2_case_iii_correctonly" \
    "Sacc C&S, vertical (correct-only)"
  
  # --- Cross-alignment cases (iv-vi) ---
  run_case_cross "iv" \
    "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw-tight2" "$WIN_STIM_START" "$WIN_STIM_END" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" "$WIN_SACC_START" "$WIN_SACC_END" \
    "$PROJECT/out" "tight2_case_iv_correctonly" \
    "Stim-C(horiz) vs Sacc-S(horiz) (correct-only)"
  
  run_case_cross "v" \
    "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw-tight2" "$WIN_STIM_START" "$WIN_STIM_END" \
    "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2" "$WIN_SACC_START" "$WIN_SACC_END" \
    "$PROJECT/out" "tight2_case_v_correctonly" \
    "Stim-C(pooled) vs Sacc-S(pooled) (correct-only)"
  
  run_case_cross "vi" \
    "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw-tight2" "$WIN_STIM_START" "$WIN_STIM_END" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" "$WIN_SACC_START" "$WIN_SACC_END" \
    "$PROJECT/out" "tight2_case_vi_correctonly" \
    "Stim-C(vert) vs Sacc-S(horiz) (correct-only)"
  
  # --- Cross-orientation same-alignment (vii) ---
  run_case_cross "vii" \
    "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2" "$WIN_SACC_START" "$WIN_SACC_END" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" "$WIN_SACC_START" "$WIN_SACC_END" \
    "$PROJECT/out" "tight2_case_vii_correctonly" \
    "Sacc-C(vert) vs Sacc-S(horiz), pre-saccade (correct-only)"
fi

# =============================================================================
# ALL TRIALS (out_nofilter/)
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  echo ""
  echo "=============================================================="
  echo "ALL TRIALS (out_nofilter/)"
  echo "=============================================================="
  
  # --- Same-alignment cases (i-iii) ---
  run_case_same_align "i" "horizontal" "$PROJECT/out_nofilter" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" \
    "tight2_case_i_alltrials" \
    "Sacc C&S, horizontal (all-trials)"
  
  run_case_same_align "ii" "pooled" "$PROJECT/out_nofilter" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2_nofilter" \
    "tight2_case_ii_alltrials" \
    "Sacc C&S, pooled (all-trials)"
  
  run_case_same_align "iii" "vertical" "$PROJECT/out_nofilter" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2_nofilter" \
    "tight2_case_iii_alltrials" \
    "Sacc C&S, vertical (all-trials)"
  
  # --- Cross-alignment cases (iv-vi) ---
  run_case_cross "iv" \
    "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw-tight2_nofilter" "$WIN_STIM_START" "$WIN_STIM_END" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" "$WIN_SACC_START" "$WIN_SACC_END" \
    "$PROJECT/out_nofilter" "tight2_case_iv_alltrials" \
    "Stim-C(horiz) vs Sacc-S(horiz) (all-trials)"
  
  run_case_cross "v" \
    "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw-tight2_nofilter" "$WIN_STIM_START" "$WIN_STIM_END" \
    "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2_nofilter" "$WIN_SACC_START" "$WIN_SACC_END" \
    "$PROJECT/out_nofilter" "tight2_case_v_alltrials" \
    "Stim-C(pooled) vs Sacc-S(pooled) (all-trials)"
  
  run_case_cross "vi" \
    "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw-tight2_nofilter" "$WIN_STIM_START" "$WIN_STIM_END" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" "$WIN_SACC_START" "$WIN_SACC_END" \
    "$PROJECT/out_nofilter" "tight2_case_vi_alltrials" \
    "Stim-C(vert) vs Sacc-S(horiz) (all-trials)"
  
  # --- Cross-orientation same-alignment (vii) ---
  run_case_cross "vii" \
    "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2_nofilter" "$WIN_SACC_START" "$WIN_SACC_END" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" "$WIN_SACC_START" "$WIN_SACC_END" \
    "$PROJECT/out_nofilter" "tight2_case_vii_alltrials" \
    "Sacc-C(vert) vs Sacc-S(horiz), pre-saccade (all-trials)"
fi

echo ""
echo "=============================================================="
echo "[done] All seven cases complete for SID=$SID"
echo "=============================================================="
