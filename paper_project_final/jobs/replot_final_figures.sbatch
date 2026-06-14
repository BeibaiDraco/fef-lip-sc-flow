#!/bin/bash
#SBATCH --job-name=replot_final
#SBATCH --partition=voltron
#SBATCH --qos=voltron
#SBATCH --account=pi-bdoiron
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=1-24
#SBATCH -o /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/replot_final_%A_%a.out
#SBATCH -e /project/bdoiron/dracoxu/rct-fsflow/paper_project_final/logs/replot_final_%A_%a.err

# =============================================================================
# Regenerate ALL paper figures with TeX Gyre Heros (Helvetica) font.
#
# Two versions: correctonly (out/) and all trials (out_nofilter/)
#
# 24 array tasks (12 per version):
#   Tasks  1-6:  [all]         Flow stim (lags 30/40/50/60/80/100ms)
#   Tasks  7-10: [all]         Flow sacc (lags 30/50/60/80ms)
#   Task   11:   [all]         QC figures
#   Task   12:   [all]         Scatter plots (stim + sacc)
#   Tasks 13-18: [correctonly] Flow stim (lags 30/40/50/60/80/100ms)
#   Tasks 19-22: [correctonly] Flow sacc (lags 30/50/60/80ms)
#   Task   23:   [correctonly] QC figures
#   Task   24:   [correctonly] Scatter plots (stim + sacc)
#
# Output:
#   final_figures/all/{flow,qc,scatter}/
#   final_figures/correctonly/{flow,qc,scatter}/
#
# Usage:
#   sbatch jobs/replot_final_figures.sbatch
# =============================================================================

set -euo pipefail

# ------------ Paths & env ------------
BASE="/project/bdoiron/dracoxu/rct-fsflow"
PROJECT="$BASE/paper_project_final"

module purge
module load python/3.11.9
source "$BASE/runtime/venv/bin/activate"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PAPER_HOME="$PROJECT"
export PAPER_DATA="/project/bdoiron/dracoxu/rct-fsflow/saccade/RCT_02"
export PYTHONPATH="$PAPER_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT"
mkdir -p logs

# ------------ Lag arrays ------------
STIM_LAGS=(30 40 50 60 80 100)
SACC_LAGS=(30 50 60 80)

TASK_ID=$SLURM_ARRAY_TASK_ID

# ------------ Determine version (all vs correctonly) ------------
if [ $TASK_ID -le 12 ]; then
  VERSION="all"
  LOCAL_ID=$TASK_ID
  OUT_ROOT="out_nofilter"
  NF="_nofilter"    # suffix for tags
  SMOOTH_MS=20      # match original nofilter params
else
  VERSION="correctonly"
  LOCAL_ID=$((TASK_ID - 12))
  OUT_ROOT="out"
  NF=""             # no suffix for tags
  SMOOTH_MS=30      # match original correctonly params
fi
SMOOTH_MS_QC=30     # QC is always 30 (purely cosmetic, smoother visual)

# ------------ Output directories ------------
FIGS_BASE="$PROJECT/final_figures/$VERSION"
FLOW_DIR="$FIGS_BASE/flow"
QC_DIR="$FIGS_BASE/qc"
SCATTER_DIR="$FIGS_BASE/scatter"
mkdir -p "$FLOW_DIR" "$QC_DIR" "$SCATTER_DIR"

echo "============================================================"
echo "Task $TASK_ID ($VERSION, local=$LOCAL_ID) starting at $(date)"
echo "============================================================"

case $LOCAL_ID in
  # --- Tasks 1-6: Flow stim (one lag each) ---
  1|2|3|4|5|6)
    LAG=${STIM_LAGS[$((LOCAL_ID - 1))]}
    TAG="evoked_peakbin_stimC_vertical_lag${LAG}ms_20mssw${NF}-none-trial"
    SUBDIR="$FLOW_DIR/stim_lag${LAG}ms"
    mkdir -p "$SUBDIR"
    echo "[FLOW-STIM-${VERSION}] lag=${LAG}ms, tag=$TAG → $SUBDIR"
    python cli/summarize_flow_across_sessions.py \
      --out_root "$OUT_ROOT" \
      --align stim \
      --tags "$TAG" \
      --qc_tag "axes_peakbin_stimCR-stim-vertical-20mssw${NF}" \
      --qc_threshold 0.65 \
      --smooth_ms $SMOOTH_MS \
      --alpha 0.05 \
      --group_diff_p \
      --fig_output_dir "$SUBDIR"
    ;;

  # --- Tasks 7-10: Flow sacc (one lag each) ---
  7|8|9|10)
    LAG=${SACC_LAGS[$((LOCAL_ID - 7))]}
    TAG="evoked_peakbin_saccS_horizontal_lag${LAG}ms_20mssw${NF}-none-trial"
    SUBDIR="$FLOW_DIR/sacc_lag${LAG}ms"
    mkdir -p "$SUBDIR"
    echo "[FLOW-SACC-${VERSION}] lag=${LAG}ms, tag=$TAG → $SUBDIR"
    python cli/summarize_flow_across_sessions.py \
      --out_root "$OUT_ROOT" \
      --align sacc \
      --tags "$TAG" \
      --qc_tag "axes_peakbin_saccS-sacc-horizontal-20mssw${NF}" \
      --qc_threshold 0.65 \
      --smooth_ms $SMOOTH_MS \
      --alpha 0.05 \
      --group_diff_p \
      --fig_output_dir "$SUBDIR"
    ;;

  # --- Task 11: QC figures ---
  11)
    echo "[QC-${VERSION}] Plotting QC paper figures (smooth_ms=$SMOOTH_MS_QC)"
    python cli/plot_qc_paper.py \
      --out_root "$OUT_ROOT" \
      --stim_qc_subdir "axes_peakbin_stimCR-stim-vertical-20mssw${NF}" \
      --sacc_qc_subdir "axes_peakbin_saccS-sacc-horizontal-20mssw${NF}" \
      --suffix "_20mssw${NF}" \
      --smooth_ms $SMOOTH_MS_QC \
      --qc_threshold 0.65 \
      --fig_output_dir "$QC_DIR"
    ;;

  # --- Task 12: Scatter plots (stim + sacc) ---
  12)
    echo "[SCATTER-STIM-${VERSION}] Trial onset scatter (stim, smooth_ms=$SMOOTH_MS)"
    python cli/trial_onset_comprehensive.py \
      --out_root "$OUT_ROOT" \
      --align stim \
      --axes_tag_stim "axes_peakbin_stimCR-stim-vertical-20mssw${NF}" \
      --orientation_stim vertical \
      --pt_min_ms_stim 200 \
      --sliding_window_ms_stim 20 \
      --sliding_step_ms_stim 10 \
      --qc_threshold 0.65 \
      --smooth_ms $SMOOTH_MS \
      --tag "trialonset_comprehensive_20mssw${NF}" \
      --fig_output_dir "$SCATTER_DIR"

    echo "[SCATTER-SACC-${VERSION}] Trial onset scatter (sacc, smooth_ms=$SMOOTH_MS)"
    python cli/trial_onset_comprehensive.py \
      --out_root "$OUT_ROOT" \
      --align sacc \
      --axes_tag_sacc "axes_peakbin_saccS-sacc-horizontal-20mssw${NF}" \
      --orientation_sacc horizontal \
      --pt_min_ms_sacc 200 \
      --sliding_window_ms_sacc 20 \
      --sliding_step_ms_sacc 10 \
      --qc_threshold 0.65 \
      --smooth_ms $SMOOTH_MS \
      --tag "trialonset_comprehensive_20mssw${NF}" \
      --fig_output_dir "$SCATTER_DIR"
    ;;

  *)
    echo "[ERROR] Unknown local task ID: $LOCAL_ID"
    exit 1
    ;;
esac

echo ""
echo "============================================================"
echo "Task $TASK_ID ($VERSION) completed at $(date)"
echo "============================================================"
