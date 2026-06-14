#!/bin/bash
#SBATCH --job-name=axis_stab_tight2
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=1-23%23
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/axis_stab_tight2_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/axis_stab_tight2_%A_%a.err

# =============================================================================
# AXIS STABILITY (TIGHTENED) — split-half refit stability
#
# Produces per-session stability_{sid}.json files in the SAME directories
# as the alignment results, so tightened_summary.py can pick them up.
#
# Run AFTER train_axes_tightened.sbatch.
# =============================================================================

set -euo pipefail

FILTER_MODE="${FILTER_MODE:-both}"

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
  echo "[WARN] No SID for task $TASK_ID" >&2
  exit 0
fi

echo "=============================================================="
echo "AXIS STABILITY (TIGHTENED) — Session: $SID (task $TASK_ID)"
echo "Filter mode: $FILTER_MODE"
echo "=============================================================="

PT_MIN=200
SW_MS=20
SW_STEP=10
N_REPS="${N_REPS:-50}"
SEED="${SEED:-0}"

run_same() {
  local OUT_ROOT="$1"
  local ORIENT="$2"
  local AXES_TAG="$3"
  local TAG="$4"

  python cli/axis_stability_analysis.py \
    --mode same \
    --sid "$SID" \
    --out_root "$OUT_ROOT" \
    --align "sacc" \
    --axes_tag "$AXES_TAG" \
    --orientation "$ORIENT" \
    --pt_min_ms "$PT_MIN" \
    --sliding_window_ms "$SW_MS" \
    --sliding_step_ms "$SW_STEP" \
    --n_reps "$N_REPS" \
    --seed "$SEED" \
    --results_dir "$OUT_ROOT/sacc/alignment/$TAG"
}

run_cross() {
  local OUT_ROOT="$1"
  local ALIGN_C="$2"
  local ORI_C="$3"
  local AXES_TAG_C="$4"
  local ALIGN_S="$5"
  local ORI_S="$6"
  local AXES_TAG_S="$7"
  local TAG="$8"

  python cli/axis_stability_analysis.py \
    --mode cross \
    --sid "$SID" \
    --out_root "$OUT_ROOT" \
    --align_C "$ALIGN_C" \
    --axes_tag_C "$AXES_TAG_C" \
    --orientation_C "$ORI_C" \
    --align_S "$ALIGN_S" \
    --axes_tag_S "$AXES_TAG_S" \
    --orientation_S "$ORI_S" \
    --pt_min_ms "$PT_MIN" \
    --sliding_window_ms "$SW_MS" \
    --sliding_step_ms "$SW_STEP" \
    --n_reps "$N_REPS" \
    --seed "$SEED" \
    --results_dir "$OUT_ROOT/cross_alignment/$TAG"
}

# =============================================================================
# CORRECT-ONLY (out/)
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "correctonly" ]]; then
  echo ""
  echo "---- CORRECT-ONLY (out/) ----"

  run_same "$PROJECT/out" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" "tight2_case_i_correctonly"
  run_same "$PROJECT/out" "pooled"     "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2"     "tight2_case_ii_correctonly"
  run_same "$PROJECT/out" "vertical"   "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2"   "tight2_case_iii_correctonly"

  run_cross "$PROJECT/out" "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw-tight2" \
                     "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" \
                     "tight2_case_iv_correctonly"

  run_cross "$PROJECT/out" "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw-tight2" \
                     "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2" \
                     "tight2_case_v_correctonly"

  run_cross "$PROJECT/out" "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw-tight2" \
                     "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" \
                     "tight2_case_vi_correctonly"

  run_cross "$PROJECT/out" "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2" \
                     "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2" \
                     "tight2_case_vii_correctonly"
fi

# =============================================================================
# ALL TRIALS (out_nofilter/)
# =============================================================================
if [[ "$FILTER_MODE" == "both" || "$FILTER_MODE" == "alltrials" ]]; then
  echo ""
  echo "---- ALL TRIALS (out_nofilter/) ----"

  run_same "$PROJECT/out_nofilter" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" "tight2_case_i_alltrials"
  run_same "$PROJECT/out_nofilter" "pooled"     "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2_nofilter"     "tight2_case_ii_alltrials"
  run_same "$PROJECT/out_nofilter" "vertical"   "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2_nofilter"   "tight2_case_iii_alltrials"

  run_cross "$PROJECT/out_nofilter" "stim" "horizontal" "axes_peakbin_stimC-stim-horizontal-20mssw-tight2_nofilter" \
                             "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" \
                             "tight2_case_iv_alltrials"

  run_cross "$PROJECT/out_nofilter" "stim" "pooled" "axes_peakbin_stimC-stim-pooled-20mssw-tight2_nofilter" \
                             "sacc" "pooled" "axes_peakbin_saccCS-sacc-pooled-20mssw-tight2_nofilter" \
                             "tight2_case_v_alltrials"

  run_cross "$PROJECT/out_nofilter" "stim" "vertical" "axes_peakbin_stimC-stim-vertical-20mssw-tight2_nofilter" \
                             "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" \
                             "tight2_case_vi_alltrials"

  run_cross "$PROJECT/out_nofilter" "sacc" "vertical" "axes_peakbin_saccCS-sacc-vertical-20mssw-tight2_nofilter" \
                             "sacc" "horizontal" "axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2_nofilter" \
                             "tight2_case_vii_alltrials"
fi

echo ""
echo "=============================================================="
echo "[done] Axis stability complete for SID=$SID"
echo "=============================================================="

