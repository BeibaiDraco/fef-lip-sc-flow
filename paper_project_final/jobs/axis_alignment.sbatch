#!/bin/bash
#SBATCH --job-name=ax_align
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=1-23%23
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/ax_align_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/ax_align_%A_%a.err

# =============================================================================
# PARAMETERIZED PER-SESSION AXIS ALIGNMENT — "original" version
#
# Runs cosine alignment analysis for all 7 cases at the given PT threshold.
# Windows scale with PT_MIN:  sacc [-PT/1000, 0], stim [0, PT/1000]
#
# Usage:
#   PT_MIN=300 sbatch jobs/axis_alignment.sbatch
#   PT_MIN=280 FILTER_MODE=both sbatch jobs/axis_alignment.sbatch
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
echo "AXIS ALIGNMENT (PT>$PT_MIN, original version)"
echo "Session: $SID (task $TASK_ID)"
echo "Filter mode: $FILTER_MODE"
echo "=============================================================="

# ------------ Dynamic windows from PT_MIN ------------
PT_S=$(echo "scale=4; $PT_MIN / 1000" | bc)
WIN_SACC_S="-${PT_S}"
WIN_SACC_E="0.00"
WIN_STIM_S="0.00"
WIN_STIM_E="${PT_S}"

PT_TAG="pt${PT_MIN}"

# ------------ Common params ------------
N_PERMS=1000
SEED=42
QC_THR_C=0.65
QC_THR_S=0.65
SLIDING_WINDOW_MS=20
SLIDING_STEP_MS=10
NULL_MODE="s_epoch"

# =============================================================================
# Helpers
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

    # Covariance null with simple conditions
    python cli/axis_alignment_analysis.py \
      --sid "$SID" --out_root "$OUT_ROOT" --mode axis_cov \
      --win_C "$WIN_START" "$WIN_END" --win_S "$WIN_START" "$WIN_END" \
      --axes_tag "$AXES_TAG" --orientation "$ORIENTATION" \
      --pt_min_ms "$PT_MIN" --n_perms "$N_PERMS" --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" --qc_threshold_S "$QC_THR_S" \
      --sliding_window_ms "$SLIDING_WINDOW_MS" \
      --sliding_step_ms "$SLIDING_STEP_MS" \
      --no_rich_cond --tag "$TAG"

    # Covariance null with rich conditions
    python cli/axis_alignment_analysis.py \
      --sid "$SID" --out_root "$OUT_ROOT" --mode axis_cov \
      --win_C "$WIN_START" "$WIN_END" --win_S "$WIN_START" "$WIN_END" \
      --axes_tag "$AXES_TAG" --orientation "$ORIENTATION" \
      --pt_min_ms "$PT_MIN" --n_perms "$N_PERMS" --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" --qc_threshold_S "$QC_THR_S" \
      --sliding_window_ms "$SLIDING_WINDOW_MS" \
      --sliding_step_ms "$SLIDING_STEP_MS" \
      --use_rich_cond --tag "${TAG}_rich"

    # Shuffle null
    python cli/axis_alignment_analysis.py \
      --sid "$SID" --out_root "$OUT_ROOT" --mode axis_shuffle \
      --axes_tag "$AXES_TAG" --orientation "$ORIENTATION" \
      --pt_min_ms "$PT_MIN" --n_perms "$N_PERMS" --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" --qc_threshold_S "$QC_THR_S" \
      --sliding_window_ms "$SLIDING_WINDOW_MS" \
      --sliding_step_ms "$SLIDING_STEP_MS" \
      --tag "$TAG"

    echo "[done] Case $CASE_NUM (simple + rich cov, shuffle)"
  else
    echo "[WARN] Axes not found: $OUT_ROOT/sacc/$SID/axes/$AXES_TAG → skipping"
  fi
}

run_case_cross() {
  local CASE_NUM="$1"
  local ALIGN_C="$2"   ORI_C="$3"   AXES_TAG_C="$4"
  local WIN_C_S="$5"   WIN_C_E="$6"
  local ALIGN_S="$7"   ORI_S="$8"   AXES_TAG_S="$9"
  local WIN_S_S="${10}"  WIN_S_E="${11}"
  local OUT_ROOT="${12}" TAG="${13}"  LABEL="${14}"

  if [[ -d "$OUT_ROOT/$ALIGN_C/$SID/axes/$AXES_TAG_C" ]] && \
     [[ -d "$OUT_ROOT/$ALIGN_S/$SID/axes/$AXES_TAG_S" ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "[Case $CASE_NUM] $LABEL"
    echo "  PT_MIN: $PT_MIN"
    echo "------------------------------------------------------------"

    # Simple condition null
    python cli/axis_alignment_cross.py \
      --sid "$SID" --out_root "$OUT_ROOT" \
      --align_C "$ALIGN_C" --axes_tag_C "$AXES_TAG_C" \
      --orientation_C "$ORI_C" --win_C "$WIN_C_S" "$WIN_C_E" \
      --align_S "$ALIGN_S" --axes_tag_S "$AXES_TAG_S" \
      --orientation_S "$ORI_S" --win_S "$WIN_S_S" "$WIN_S_E" \
      --pt_min_ms "$PT_MIN" --n_perms "$N_PERMS" --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" --qc_threshold_S "$QC_THR_S" \
      --no_rich_cond --null_mode "$NULL_MODE" --null_method "both" \
      --tag "$TAG"

    # Rich condition null (cov only)
    python cli/axis_alignment_cross.py \
      --sid "$SID" --out_root "$OUT_ROOT" \
      --align_C "$ALIGN_C" --axes_tag_C "$AXES_TAG_C" \
      --orientation_C "$ORI_C" --win_C "$WIN_C_S" "$WIN_C_E" \
      --align_S "$ALIGN_S" --axes_tag_S "$AXES_TAG_S" \
      --orientation_S "$ORI_S" --win_S "$WIN_S_S" "$WIN_S_E" \
      --pt_min_ms "$PT_MIN" --n_perms "$N_PERMS" --seed "$SEED" \
      --qc_threshold_C "$QC_THR_C" --qc_threshold_S "$QC_THR_S" \
      --use_rich_cond --null_mode "$NULL_MODE" --null_method "cov" \
      --tag "${TAG}_rich"

    echo "[done] Case $CASE_NUM (simple + rich)"
  else
    echo "[WARN] Axes not found for Case $CASE_NUM → skipping"
  fi
}

# =============================================================================
# ORIGINAL version cases
# =============================================================================
run_align_original() {
  local OUT_ROOT="$1"
  local SUFFIX="$2"       # "correctonly" or "alltrials"
  local AX_SUFFIX="$3"    # "-pt280" or "-pt280_nofilter"

  echo ""
  echo "  ========== ORIGINAL VERSION ($SUFFIX) =========="

  # Same-alignment cases
  run_case_same_align "i" "horizontal" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "${PT_TAG}_case_i_${SUFFIX}" "Sacc C&S horiz" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_same_align "ii" "pooled" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "${PT_TAG}_case_ii_${SUFFIX}" "Sacc C&S pooled" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  run_case_same_align "iii" "vertical" "$OUT_ROOT" \
    "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "${PT_TAG}_case_iii_${SUFFIX}" "Sacc C&S vert" \
    "$WIN_SACC_S" "$WIN_SACC_E"

  # Cross-alignment cases
  run_case_cross "iv" \
    "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" \
    "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "${PT_TAG}_case_iv_${SUFFIX}" "Stim-C(horiz) vs Sacc-S(horiz)"

  run_case_cross "v" \
    "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" \
    "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
    "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "${PT_TAG}_case_v_${SUFFIX}" "Stim-C(pool) vs Sacc-S(pool)"

  run_case_cross "vi" \
    "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" \
    "$WIN_STIM_S" "$WIN_STIM_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "${PT_TAG}_case_vi_${SUFFIX}" "Stim-C(vert) vs Sacc-S(horiz)"

  run_case_cross "vii" \
    "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
    "$WIN_SACC_S" "$WIN_SACC_E" \
    "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
    "$WIN_SACC_S" "$WIN_SACC_E" \
    "$OUT_ROOT" "${PT_TAG}_case_vii_${SUFFIX}" "Sacc-C(vert) vs Sacc-S(horiz)"
}


# =============================================================================
# Run
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  echo ""
  echo "=============================================================="
  echo "CORRECT-ONLY TRIALS — PT>$PT_MIN"
  echo "=============================================================="
  run_align_original "$PROJECT/out" "correctonly" "-${PT_TAG}"
fi

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  echo ""
  echo "=============================================================="
  echo "ALL TRIALS — PT>$PT_MIN"
  echo "=============================================================="
  run_align_original "$PROJECT/out_nofilter" "alltrials" "-${PT_TAG}_nofilter"
fi

echo ""
echo "[done] Axis alignment PT>$PT_MIN complete for SID=$SID"
