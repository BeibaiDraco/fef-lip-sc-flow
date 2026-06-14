#!/bin/bash
# =============================================================================
# Regenerate ALL paper figures with TeX Gyre Heros (Helvetica) font.
# Two versions: correctonly (out/) and all trials (out_nofilter/).
# Local sequential version (use jobs/replot_final_figures.sbatch for cluster).
# =============================================================================

set -euo pipefail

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

# =============================================================================
# Loop over both versions
# =============================================================================
for VERSION in all correctonly; do

if [ "$VERSION" = "all" ]; then
  OUT_ROOT="out_nofilter"
  NF="_nofilter"
  SMOOTH_MS=20      # match original nofilter params
else
  OUT_ROOT="out"
  NF=""
  SMOOTH_MS=30      # match original correctonly params
fi
SMOOTH_MS_QC=30     # QC always 30 (purely cosmetic, smoother visual)

FIGS_BASE="$PROJECT/final_figures/$VERSION"
FLOW_DIR="$FIGS_BASE/flow"
QC_DIR="$FIGS_BASE/qc"
SCATTER_DIR="$FIGS_BASE/scatter"
mkdir -p "$FLOW_DIR" "$QC_DIR" "$SCATTER_DIR"

echo ""
echo "############################################################"
echo "  VERSION: $VERSION  (out_root=$OUT_ROOT)"
echo "############################################################"

echo ""
echo "============================================================"
echo "[$VERSION] Step 1: Flow summaries — STIM (all lags)"
echo "============================================================"
for LAG in 30 40 50 60 80 100; do
  TAG="evoked_peakbin_stimC_vertical_lag${LAG}ms_20mssw${NF}-none-trial"
  SUBDIR="$FLOW_DIR/stim_lag${LAG}ms"
  mkdir -p "$SUBDIR"
  echo "[STIM] lag=${LAG}ms → $SUBDIR"
  python cli/summarize_flow_across_sessions.py \
    --out_root "$OUT_ROOT" --align stim --tags "$TAG" \
    --qc_tag "axes_peakbin_stimCR-stim-vertical-20mssw${NF}" \
    --qc_threshold 0.65 --smooth_ms $SMOOTH_MS --alpha 0.05 --group_diff_p \
    --fig_output_dir "$SUBDIR"
done

echo ""
echo "============================================================"
echo "[$VERSION] Step 2: Flow summaries — SACC (all lags)"
echo "============================================================"
for LAG in 30 50 60 80; do
  TAG="evoked_peakbin_saccS_horizontal_lag${LAG}ms_20mssw${NF}-none-trial"
  SUBDIR="$FLOW_DIR/sacc_lag${LAG}ms"
  mkdir -p "$SUBDIR"
  echo "[SACC] lag=${LAG}ms → $SUBDIR"
  python cli/summarize_flow_across_sessions.py \
    --out_root "$OUT_ROOT" --align sacc --tags "$TAG" \
    --qc_tag "axes_peakbin_saccS-sacc-horizontal-20mssw${NF}" \
    --qc_threshold 0.65 --smooth_ms $SMOOTH_MS --alpha 0.05 --group_diff_p \
    --fig_output_dir "$SUBDIR"
done

echo ""
echo "============================================================"
echo "[$VERSION] Step 3: QC paper figures"
echo "============================================================"
python cli/plot_qc_paper.py \
  --out_root "$OUT_ROOT" \
  --stim_qc_subdir "axes_peakbin_stimCR-stim-vertical-20mssw${NF}" \
  --sacc_qc_subdir "axes_peakbin_saccS-sacc-horizontal-20mssw${NF}" \
  --suffix "_20mssw${NF}" --smooth_ms $SMOOTH_MS_QC --qc_threshold 0.65 \
  --fig_output_dir "$QC_DIR"

echo ""
echo "============================================================"
echo "[$VERSION] Step 4: Scatter plots — STIM"
echo "============================================================"
python cli/trial_onset_comprehensive.py \
  --out_root "$OUT_ROOT" --align stim \
  --axes_tag_stim "axes_peakbin_stimCR-stim-vertical-20mssw${NF}" \
  --orientation_stim vertical --pt_min_ms_stim 200 \
  --sliding_window_ms_stim 20 --sliding_step_ms_stim 10 \
  --qc_threshold 0.65 --smooth_ms $SMOOTH_MS \
  --tag "trialonset_comprehensive_20mssw${NF}" \
  --fig_output_dir "$SCATTER_DIR"

echo ""
echo "============================================================"
echo "[$VERSION] Step 5: Scatter plots — SACC"
echo "============================================================"
python cli/trial_onset_comprehensive.py \
  --out_root "$OUT_ROOT" --align sacc \
  --axes_tag_sacc "axes_peakbin_saccS-sacc-horizontal-20mssw${NF}" \
  --orientation_sacc horizontal --pt_min_ms_sacc 200 \
  --sliding_window_ms_sacc 20 --sliding_step_ms_sacc 10 \
  --qc_threshold 0.65 --smooth_ms $SMOOTH_MS \
  --tag "trialonset_comprehensive_20mssw${NF}" \
  --fig_output_dir "$SCATTER_DIR"

done  # end VERSION loop

echo ""
echo "============================================================"
echo "[DONE] All figures generated."
echo "============================================================"
echo ""
echo "Output structure:"
echo "  final_figures/all/{flow,qc,scatter}/        ← all trials (out_nofilter)"
echo "  final_figures/correctonly/{flow,qc,scatter}/ ← correct only (out)"
