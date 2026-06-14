#!/bin/bash
#SBATCH --job-name=tdr_agg
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/tdr_agg_%j.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/tdr_agg_%j.err

# =============================================================================
# AGGREGATED TDR CROSS-PROJECTION FIGURES
#
# Non-array job: produces one aggregated figure per monkey × case.
# Loops over all 7 cases × 2 monkeys × filter modes.
#
# Usage:
#   PT_MIN=200 sbatch jobs/cross_projection.sbatch
#   PT_MIN=300 FILTER_MODE=correctonly sbatch jobs/cross_projection.sbatch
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

if [[ ! -f "$SID_LIST" ]]; then
  ls -1 "$PROJECT/out/sacc" | grep -E '^[0-9]{8}$' > "$SID_LIST" 2>/dev/null || \
  ls -1 "$PAPER_DATA" | grep -E '^[0-9]{8}$' > "$SID_LIST"
fi

echo "=============================================================="
echo "AGGREGATED TDR CROSS-PROJECTION (PT>$PT_MIN)"
echo "Filter mode: $FILTER_MODE"
echo "=============================================================="

# ------------ Dynamic windows from PT_MIN ------------
PT_S=$(echo "scale=4; $PT_MIN / 1000" | bc)
WIN_SACC_S="-${PT_S}"
WIN_SACC_E="0.00"
WIN_STIM_S="0.00"
WIN_STIM_E="${PT_S}"

PT_TAG="pt${PT_MIN}"
QC_THR_C=0.65
QC_THR_S=0.65

# =============================================================================
# Helpers
# =============================================================================
run_tdr_same() {
  local CASE_LABEL="$1"
  local ORIENTATION="$2"
  local OUT_ROOT="$3"
  local AXES_TAG="$4"
  local TAG="$5"
  local WIN_START="$6"
  local WIN_END="$7"
  local MONKEY="$8"

  echo ""
  echo "--- [TDR $CASE_LABEL] Monkey $MONKEY, same-align ---"
  python cli/cross_projection_plot.py \
    --sid_list "$SID_LIST" --monkey "$MONKEY" --out_root "$OUT_ROOT" --mode same \
    --axes_tag "$AXES_TAG" --orientation "$ORIENTATION" \
    --win_C "$WIN_START" "$WIN_END" --win_S "$WIN_START" "$WIN_END" \
    --pt_min_ms "$PT_MIN" \
    --qc_threshold_C "$QC_THR_C" --qc_threshold_S "$QC_THR_S" \
    --tag "$TAG" || echo "[WARN] TDR failed for $CASE_LABEL monkey=$MONKEY"
}

run_tdr_cross() {
  local CASE_LABEL="$1"
  local ALIGN_C="$2"   ORI_C="$3"   AXES_TAG_C="$4"
  local WIN_C_S="$5"   WIN_C_E="$6"
  local ALIGN_S="$7"   ORI_S="$8"   AXES_TAG_S="$9"
  local WIN_S_S="${10}"  WIN_S_E="${11}"
  local OUT_ROOT="${12}" TAG="${13}"  MONKEY="${14}"

  echo ""
  echo "--- [TDR $CASE_LABEL] Monkey $MONKEY, cross-align (S-data) ---"
  python cli/cross_projection_plot.py \
    --sid_list "$SID_LIST" --monkey "$MONKEY" --out_root "$OUT_ROOT" --mode cross \
    --align_C "$ALIGN_C" --axes_tag_C "$AXES_TAG_C" \
    --orientation_C "$ORI_C" --win_C "$WIN_C_S" "$WIN_C_E" \
    --align_S "$ALIGN_S" --axes_tag_S "$AXES_TAG_S" \
    --orientation_S "$ORI_S" --win_S "$WIN_S_S" "$WIN_S_E" \
    --pt_min_ms "$PT_MIN" --data_cache S \
    --qc_threshold_C "$QC_THR_C" --qc_threshold_S "$QC_THR_S" \
    --tag "$TAG" || echo "[WARN] TDR failed for $CASE_LABEL monkey=$MONKEY (S-data)"

  echo "--- [TDR $CASE_LABEL] Monkey $MONKEY, cross-align (C-data) ---"
  python cli/cross_projection_plot.py \
    --sid_list "$SID_LIST" --monkey "$MONKEY" --out_root "$OUT_ROOT" --mode cross \
    --align_C "$ALIGN_C" --axes_tag_C "$AXES_TAG_C" \
    --orientation_C "$ORI_C" --win_C "$WIN_C_S" "$WIN_C_E" \
    --align_S "$ALIGN_S" --axes_tag_S "$AXES_TAG_S" \
    --orientation_S "$ORI_S" --win_S "$WIN_S_S" "$WIN_S_E" \
    --pt_min_ms "$PT_MIN" --data_cache C \
    --qc_threshold_C "$QC_THR_C" --qc_threshold_S "$QC_THR_S" \
    --tag "${TAG}_Cdata" || echo "[WARN] TDR failed for $CASE_LABEL monkey=$MONKEY (C-data)"
}

# =============================================================================
# Run all 7 cases × 2 monkeys
# =============================================================================
run_tdr_all() {
  local OUT_ROOT="$1"
  local SUFFIX="$2"       # "correctonly" or "alltrials"
  local AX_SUFFIX="$3"    # "-pt280" or "-pt280_nofilter"

  echo ""
  echo "  ========== TDR AGGREGATED ($SUFFIX) =========="

  for MONKEY in M S; do
    # Same-alignment cases
    run_tdr_same "case_i" "horizontal" "$OUT_ROOT" \
      "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
      "${PT_TAG}_case_i_${SUFFIX}" \
      "$WIN_SACC_S" "$WIN_SACC_E" "$MONKEY"

    run_tdr_same "case_ii" "pooled" "$OUT_ROOT" \
      "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
      "${PT_TAG}_case_ii_${SUFFIX}" \
      "$WIN_SACC_S" "$WIN_SACC_E" "$MONKEY"

    run_tdr_same "case_iii" "vertical" "$OUT_ROOT" \
      "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
      "${PT_TAG}_case_iii_${SUFFIX}" \
      "$WIN_SACC_S" "$WIN_SACC_E" "$MONKEY"

    # Cross-alignment cases
    run_tdr_cross "case_iv" \
      "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw${AX_SUFFIX}" \
      "$WIN_STIM_S" "$WIN_STIM_E" \
      "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
      "$WIN_SACC_S" "$WIN_SACC_E" \
      "$OUT_ROOT" "${PT_TAG}_case_iv_${SUFFIX}" "$MONKEY"

    run_tdr_cross "case_v" \
      "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw${AX_SUFFIX}" \
      "$WIN_STIM_S" "$WIN_STIM_E" \
      "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw${AX_SUFFIX}" \
      "$WIN_SACC_S" "$WIN_SACC_E" \
      "$OUT_ROOT" "${PT_TAG}_case_v_${SUFFIX}" "$MONKEY"

    run_tdr_cross "case_vi" \
      "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw${AX_SUFFIX}" \
      "$WIN_STIM_S" "$WIN_STIM_E" \
      "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
      "$WIN_SACC_S" "$WIN_SACC_E" \
      "$OUT_ROOT" "${PT_TAG}_case_vi_${SUFFIX}" "$MONKEY"

    run_tdr_cross "case_vii" \
      "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw${AX_SUFFIX}" \
      "$WIN_SACC_S" "$WIN_SACC_E" \
      "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw${AX_SUFFIX}" \
      "$WIN_SACC_S" "$WIN_SACC_E" \
      "$OUT_ROOT" "${PT_TAG}_case_vii_${SUFFIX}" "$MONKEY"
  done
}

# =============================================================================
# Run
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  echo ""
  echo "=============================================================="
  echo "CORRECT-ONLY TRIALS — PT>$PT_MIN"
  echo "=============================================================="
  run_tdr_all "$PROJECT/out" "correctonly" "-${PT_TAG}"
fi

if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  echo ""
  echo "=============================================================="
  echo "ALL TRIALS — PT>$PT_MIN"
  echo "=============================================================="
  run_tdr_all "$PROJECT/out_nofilter" "alltrials" "-${PT_TAG}_nofilter"
fi

echo ""
echo "[done] Aggregated TDR cross-projection PT>$PT_MIN complete"
