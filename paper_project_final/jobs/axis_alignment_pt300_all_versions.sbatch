#!/bin/bash
#SBATCH --job-name=align_pt300
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=1-23%23
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/align_pt300_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/align_pt300_%A_%a.err

# =============================================================================
# AXIS ALIGNMENT — ALL THREE VERSIONS × ALL CASES × PT>300
#
# Uses axes RETRAINED with PT>300 (from train_axes_pt300_all_versions.sbatch)
# and also applies PT>300 trial filter during alignment analysis.
#
# Includes covariance-null coordinate bug fix (Z→raw→std on null vectors).
#
# Run AFTER: train_axes_pt300_all_versions.sbatch
#
# Usage:
#   sbatch jobs/axis_alignment_pt300_all_versions.sbatch
#   FILTER_MODE=alltrials sbatch jobs/axis_alignment_pt300_all_versions.sbatch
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
echo "AXIS ALIGNMENT (PT>300, retrained axes, cov-null fix)"
echo "Session: $SID (task $TASK_ID)"
echo "Filter mode: $FILTER_MODE"
echo "=============================================================="

# ------------ Common Parameters ------------
N_PERMS=1000
SEED=42
QC_THR_C=0.65
QC_THR_S=0.65
PT_MIN=300
SLIDING_WINDOW_MS=20
SLIDING_STEP_MS=10
NULL_MODE="s_epoch"

# =============================================================================
# Helper: Same-alignment (axis_alignment_analysis.py)
# =============================================================================
run_case_same_align() {
  local CASE_NUM="$1"
  local ORIENTATION="$2"
  local OUT_ROOT="$3"
  local AXES_TAG="$4"
  local TAG="$5"
  local LABEL="$6"
  local WIN_START="$7"
  local WIN_END="$8"

  if [[ -d "$OUT_ROOT/sacc/$SID/axes/$AXES_TAG" ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "[Case $CASE_NUM] $LABEL"
    echo "  Axes: $AXES_TAG  |  PT_MIN: $PT_MIN"
    echo "------------------------------------------------------------"

    # --- Covariance null with simple conditions ---
    python cli/axis_alignment_analysis.py \
      --sid "$SID" \
      --out_root "$OUT_ROOT" \
      --mode axis_cov \
      --win_C "$WIN_START" "$WIN_END" \
      --win_S "$WIN_START" "$WIN_END" \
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

    # --- Covariance null with rich conditions ---
    python cli/axis_alignment_analysis.py \
      --sid "$SID" \
      --out_root "$OUT_ROOT" \
      --mode axis_cov \
      --win_C "$WIN_START" "$WIN_END" \
      --win_S "$WIN_START" "$WIN_END" \
      --axes_tag "$AXES_TAG" \
      --orientation "$ORIENTATION" \
      --pt_min_ms "$PT_MIN" \
      --n_perms "$N_PERMS" \
      --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" \
      --qc_threshold_S "$QC_THR_S" \
      --sliding_window_ms "$SLIDING_WINDOW_MS" \
      --sliding_step_ms "$SLIDING_STEP_MS" \
      --use_rich_cond \
      --tag "${TAG}_rich"

    # --- Shuffle null (label-shuffle, no rich_cond needed) ---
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

    echo "[done] Case $CASE_NUM (simple + rich cov, shuffle)"
  else
    echo "[WARN] Axes not found: $OUT_ROOT/sacc/$SID/axes/$AXES_TAG → skipping"
  fi
}

# =============================================================================
# Helper: Cross-alignment (axis_alignment_cross.py — BUG-FIXED)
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
    echo "  C: $ALIGN_C/$AXES_TAG_C ($ORI_C)  |  S: $ALIGN_S/$AXES_TAG_S ($ORI_S)"
    echo "  PT_MIN: $PT_MIN"
    echo "------------------------------------------------------------"

    # --- Simple condition null (default) ---
    echo "  [simple cond] Running with simple condition IDs..."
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

    # --- Rich condition null (covariance only) ---
    echo "  [rich cond] Running with rich condition IDs (cov null only)..."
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
      --use_rich_cond \
      --null_mode "$NULL_MODE" \
      --null_method "cov" \
      --tag "${TAG}_rich"

    echo "[done] Case $CASE_NUM (simple + rich)"
  else
    echo "[WARN] Axes not found for Case $CASE_NUM → skipping"
  fi
}


# #############################################################################
#  ORIGINAL (Cases i-vii, same numbering as TIGHT/TIGHT2)
#
#  Same-align:  i=sacc-h, ii=sacc-p, iii=sacc-v
#  Cross-align: iv=stim-h, v=stim-p, vi=stim-v(→sacc-h), vii=sacc-v(→sacc-h)
# #############################################################################
run_align_original() {
  local OUT_ROOT="$1"
  local SUFFIX="$2"       # "correctonly" or "alltrials"
  local AX_SUFFIX="$3"    # "-pt300" or "-pt300_nofilter"

  local WIN_SACC_S=-0.30  WIN_SACC_E=0.00
  local WIN_STIM_S=0.00   WIN_STIM_E=0.30

  echo ""
  echo "  ========== ORIGINAL VERSION ($SUFFIX) =========="

  # Same-alignment cases
  run_case_same_align "i" "horizontal" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "pt300_case_i_${SUFFIX}" "ORIG: Sacc C&S horiz" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_same_align "ii" "pooled" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "pt300_case_ii_${SUFFIX}" "ORIG: Sacc C&S pooled" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_same_align "iii" "vertical" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "pt300_case_iii_${SUFFIX}" "ORIG: Sacc C&S vert" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  # Cross-alignment cases
  run_case_cross "iv" \
    "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_case_iv_${SUFFIX}" "ORIG: Stim-C(horiz) vs Sacc-S(horiz)"

  run_case_cross "v" \
    "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_case_v_${SUFFIX}" "ORIG: Stim-C(pool) vs Sacc-S(pool)"

  run_case_cross "vi" \
    "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_case_vi_${SUFFIX}" "ORIG: Stim-C(vert) vs Sacc-S(horiz)"

  run_case_cross "vii" \
    "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_case_vii_${SUFFIX}" "ORIG: Sacc-C(vert) vs Sacc-S(horiz)"
}


# #############################################################################
#  TIGHT (Cases i-vii)
# #############################################################################
run_align_tight() {
  local OUT_ROOT="$1"
  local SUFFIX="$2"
  local AX_SUFFIX="$3"    # "-tight-pt300" or "-tight-pt300_nofilter"

  local WIN_SACC_S=-0.30  WIN_SACC_E=0.00
  local WIN_STIM_S=0.00   WIN_STIM_E=0.30

  echo ""
  echo "  ========== TIGHT VERSION ($SUFFIX) =========="

  run_case_same_align "i" "horizontal" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "pt300_tight_case_i_${SUFFIX}" "TIGHT: Sacc C&S horiz" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_same_align "ii" "pooled" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "pt300_tight_case_ii_${SUFFIX}" "TIGHT: Sacc C&S pooled" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_same_align "iii" "vertical" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "pt300_tight_case_iii_${SUFFIX}" "TIGHT: Sacc C&S vert" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_cross "iv" \
    "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_tight_case_iv_${SUFFIX}" "TIGHT: Stim-C(horiz) vs Sacc-S(horiz)"

  run_case_cross "v" \
    "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_tight_case_v_${SUFFIX}" "TIGHT: Stim-C(pool) vs Sacc-S(pool)"

  run_case_cross "vi" \
    "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_tight_case_vi_${SUFFIX}" "TIGHT: Stim-C(vert) vs Sacc-S(horiz)"

  run_case_cross "vii" \
    "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_tight_case_vii_${SUFFIX}" "TIGHT: Sacc-C(vert) vs Sacc-S(horiz)"
}


# #############################################################################
#  TIGHT2 (Cases i-vii)
# #############################################################################
run_align_tight2() {
  local OUT_ROOT="$1"
  local SUFFIX="$2"
  local AX_SUFFIX="$3"    # "-tight2-pt300" or "-tight2-pt300_nofilter"

  local WIN_SACC_S=-0.30  WIN_SACC_E=0.00
  local WIN_STIM_S=0.00   WIN_STIM_E=0.20

  echo ""
  echo "  ========== TIGHT2 VERSION ($SUFFIX) =========="

  run_case_same_align "i" "horizontal" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "pt300_tight2_case_i_${SUFFIX}" "TIGHT2: Sacc C&S horiz" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_same_align "ii" "pooled" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "pt300_tight2_case_ii_${SUFFIX}" "TIGHT2: Sacc C&S pooled" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_same_align "iii" "vertical" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "pt300_tight2_case_iii_${SUFFIX}" "TIGHT2: Sacc C&S vert" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_cross "iv" \
    "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_tight2_case_iv_${SUFFIX}" "TIGHT2: Stim-C(horiz) vs Sacc-S(horiz)"

  run_case_cross "v" \
    "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_tight2_case_v_${SUFFIX}" "TIGHT2: Stim-C(pool) vs Sacc-S(pool)"

  run_case_cross "vi" \
    "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_tight2_case_vi_${SUFFIX}" "TIGHT2: Stim-C(vert) vs Sacc-S(horiz)"

  run_case_cross "vii" \
    "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "pt300_tight2_case_vii_${SUFFIX}" "TIGHT2: Sacc-C(vert) vs Sacc-S(horiz)"
}


# =============================================================================
# Run all
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  echo ""
  echo "=============================================================="
  echo "CORRECT-ONLY (out/) — PT>300, retrained axes"
  echo "=============================================================="
  run_align_original "$PROJECT/out" "correctonly" "-pt300"
  run_align_tight    "$PROJECT/out" "correctonly" "-tight-pt300"
  run_align_tight2   "$PROJECT/out" "correctonly" "-tight2-pt300"
fi

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  echo ""
  echo "=============================================================="
  echo "ALL TRIALS (out_nofilter/) — PT>300, retrained axes"
  echo "=============================================================="
  run_align_original "$PROJECT/out_nofilter" "alltrials" "-pt300_nofilter"
  run_align_tight    "$PROJECT/out_nofilter" "alltrials" "-tight-pt300_nofilter"
  run_align_tight2   "$PROJECT/out_nofilter" "alltrials" "-tight2-pt300_nofilter"
fi

echo ""
echo "=============================================================="
echo "[done] All alignment (PT>300) complete for SID=$SID"
echo "=============================================================="
