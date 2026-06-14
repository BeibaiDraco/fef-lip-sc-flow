#!/bin/bash
# =============================================================================
# Organize final_figures into figures_for_pub with descriptive names.
# Copies both PNG and SVG for each figure.
# Creates source.md in each Panel folder for traceability.
# =============================================================================

set -euo pipefail

BASE="/project/bdoiron/dracoxu/rct-fsflow"
SRC="$BASE/paper_project_final/final_figures/all"
DST="$BASE/figures_for_pub"

# Verify source exists
if [ ! -d "$SRC" ]; then
  echo "[ERROR] Source directory not found: $SRC"
  echo "Run sbatch jobs/replot_final_figures.sbatch first."
  exit 1
fi

# Create directory structure
for fig in Main Supp; do
  for panel in Panel_A Panel_B Panel_C Panel_D Panel_E Panel_F; do
    mkdir -p "$DST/$fig/$panel"
  done
done

ERRORS=0

# Copy function: copies both .png and .svg
copy_both() {
  local src_base="$SRC/$1"   # e.g. qc/qc_stim_category_M_...
  local dst_base="$DST/$2"   # e.g. Main/Panel_A/top_M_stim_...
  for ext in png svg; do
    if [ -f "${src_base}.${ext}" ]; then
      cp "${src_base}.${ext}" "${dst_base}.${ext}"
    else
      echo "[WARN] Missing: ${src_base}.${ext}"
      ERRORS=$((ERRORS + 1))
    fi
  done
}

echo "============================================================"
echo "Main Figure"
echo "============================================================"

# --- Panel A: QC Monkey M ---
copy_both "qc/qc_stim_category_M_20mssw_nofilter_FEF_LIP_SC_summary" \
          "Main/Panel_A/top_M_stim_category_qc_FEF_LIP_SC"
copy_both "qc/qc_sacc_M_20mssw_nofilter_FEF_LIP_SC_summary" \
          "Main/Panel_A/bottom_M_sacc_qc_FEF_LIP_SC"

cat > "$DST/Main/Panel_A/source.md" << 'SRCEOF'
# Panel A — QC AUC (Monkey M)
- top: final_figures/all/qc/qc_stim_category_M_20mssw_nofilter_FEF_LIP_SC_summary.{png,svg}
- bottom: final_figures/all/qc/qc_sacc_M_20mssw_nofilter_FEF_LIP_SC_summary.{png,svg}
SRCEOF
echo "[ok] Panel A"

# --- Panel B: QC Monkey S ---
copy_both "qc/qc_stim_category_S_20mssw_nofilter_FEF_LIP_SC_summary" \
          "Main/Panel_B/top_S_stim_category_qc_FEF_LIP_SC"
copy_both "qc/qc_sacc_S_20mssw_nofilter_FEF_LIP_SC_summary" \
          "Main/Panel_B/bottom_S_sacc_qc_FEF_LIP_SC"

cat > "$DST/Main/Panel_B/source.md" << 'SRCEOF'
# Panel B — QC AUC (Monkey S)
- top: final_figures/all/qc/qc_stim_category_S_20mssw_nofilter_FEF_LIP_SC_summary.{png,svg}
- bottom: final_figures/all/qc/qc_sacc_S_20mssw_nofilter_FEF_LIP_SC_summary.{png,svg}
SRCEOF
echo "[ok] Panel B"

# --- Panel C: Scatter Monkey M ---
copy_both "scatter/monkey_M_FEF_vs_LIP_SC_combined_category_summary" \
          "Main/Panel_C/left_M_category_FEF_vs_LIP_SC_scatter"
copy_both "scatter/monkey_M_FEF_vs_LIP_SC_combined_saccade_summary" \
          "Main/Panel_C/right_M_saccade_FEF_vs_LIP_SC_scatter"

cat > "$DST/Main/Panel_C/source.md" << 'SRCEOF'
# Panel C — Scatter (Monkey M, FEF vs LIP+SC)
- left: final_figures/all/scatter/monkey_M_FEF_vs_LIP_SC_combined_category_summary.{png,svg}
- right: final_figures/all/scatter/monkey_M_FEF_vs_LIP_SC_combined_saccade_summary.{png,svg}
SRCEOF
echo "[ok] Panel C"

# --- Panel D: Scatter Monkey S ---
copy_both "scatter/monkey_S_FEF_vs_LIP_SC_combined_category_summary" \
          "Main/Panel_D/left_S_category_FEF_vs_LIP_SC_scatter"
copy_both "scatter/monkey_S_FEF_vs_LIP_SC_combined_saccade_summary" \
          "Main/Panel_D/right_S_saccade_FEF_vs_LIP_SC_scatter"

cat > "$DST/Main/Panel_D/source.md" << 'SRCEOF'
# Panel D — Scatter (Monkey S, FEF vs LIP+SC)
- left: final_figures/all/scatter/monkey_S_FEF_vs_LIP_SC_combined_category_summary.{png,svg}
- right: final_figures/all/scatter/monkey_S_FEF_vs_LIP_SC_combined_saccade_summary.{png,svg}
SRCEOF
echo "[ok] Panel D"

# --- Panel E: Flow Monkey M ---
copy_both "flow/stim_lag80ms/MFEF_vs_MLIP_panel_d_iv" \
          "Main/Panel_E/top_M_stim_lag80ms_FEF_vs_LIP_flow"
copy_both "flow/sacc_lag50ms/MFEF_vs_MLIP_panel_d_iv" \
          "Main/Panel_E/middle_M_sacc_lag50ms_FEF_vs_LIP_flow"
copy_both "flow/stim_lag30ms/MFEF_vs_MSC_panel_d_iv" \
          "Main/Panel_E/bottom_M_stim_lag30ms_FEF_vs_SC_flow"

cat > "$DST/Main/Panel_E/source.md" << 'SRCEOF'
# Panel E — Flow (Monkey M)
- top: final_figures/all/flow/stim_lag80ms/MFEF_vs_MLIP_panel_d_iv.{png,svg}
- middle: final_figures/all/flow/sacc_lag50ms/MFEF_vs_MLIP_panel_d_iv.{png,svg}
- bottom: final_figures/all/flow/stim_lag30ms/MFEF_vs_MSC_panel_d_iv.{png,svg}
SRCEOF
echo "[ok] Panel E"

# --- Panel F: Flow Monkey S ---
copy_both "flow/stim_lag80ms/SFEF_vs_SLIP_panel_d_iv" \
          "Main/Panel_F/top_S_stim_lag80ms_FEF_vs_LIP_flow"
copy_both "flow/sacc_lag50ms/SFEF_vs_SLIP_panel_d_iv" \
          "Main/Panel_F/middle_S_sacc_lag50ms_FEF_vs_LIP_flow"
copy_both "flow/stim_lag30ms/SFEF_vs_SSC_panel_d_iv" \
          "Main/Panel_F/bottom_S_stim_lag30ms_FEF_vs_SC_flow"

cat > "$DST/Main/Panel_F/source.md" << 'SRCEOF'
# Panel F — Flow (Monkey S)
- top: final_figures/all/flow/stim_lag80ms/SFEF_vs_SLIP_panel_d_iv.{png,svg}
- middle: final_figures/all/flow/sacc_lag50ms/SFEF_vs_SLIP_panel_d_iv.{png,svg}
- bottom: final_figures/all/flow/stim_lag30ms/SFEF_vs_SSC_panel_d_iv.{png,svg}
SRCEOF
echo "[ok] Panel F"

echo ""
echo "============================================================"
echo "Supplementary Figure"
echo "============================================================"

# --- Supp Panel A: Scatter SC vs LIP Monkey M ---
copy_both "scatter/monkey_M_SC_vs_LIP_category_summary" \
          "Supp/Panel_A/left_M_category_SC_vs_LIP_scatter"
copy_both "scatter/monkey_M_SC_vs_LIP_saccade_summary" \
          "Supp/Panel_A/right_M_saccade_SC_vs_LIP_scatter"

cat > "$DST/Supp/Panel_A/source.md" << 'SRCEOF'
# Supp Panel A — Scatter (Monkey M, SC vs LIP)
- left: final_figures/all/scatter/monkey_M_SC_vs_LIP_category_summary.{png,svg}
- right: final_figures/all/scatter/monkey_M_SC_vs_LIP_saccade_summary.{png,svg}
SRCEOF
echo "[ok] Supp Panel A"

# --- Supp Panel B: Flow LIP vs SC Monkey M ---
copy_both "flow/stim_lag80ms/MLIP_vs_MSC_panel_d_iv" \
          "Supp/Panel_B/top_M_stim_lag80ms_LIP_vs_SC_flow"
copy_both "flow/sacc_lag30ms/MLIP_vs_MSC_panel_d_iv" \
          "Supp/Panel_B/bottom_M_sacc_lag30ms_LIP_vs_SC_flow"

cat > "$DST/Supp/Panel_B/source.md" << 'SRCEOF'
# Supp Panel B — Flow (Monkey M, LIP vs SC)
- top: final_figures/all/flow/stim_lag80ms/MLIP_vs_MSC_panel_d_iv.{png,svg}
- bottom: final_figures/all/flow/sacc_lag30ms/MLIP_vs_MSC_panel_d_iv.{png,svg}
SRCEOF
echo "[ok] Supp Panel B"

# --- Supp Panel C: Flow FEF vs SC sacc Monkey M ---
copy_both "flow/sacc_lag30ms/MFEF_vs_MSC_panel_d_iv" \
          "Supp/Panel_C/M_sacc_lag30ms_FEF_vs_SC_flow"

cat > "$DST/Supp/Panel_C/source.md" << 'SRCEOF'
# Supp Panel C — Flow (Monkey M, FEF vs SC, sacc lag30ms)
- final_figures/all/flow/sacc_lag30ms/MFEF_vs_MSC_panel_d_iv.{png,svg}
SRCEOF
echo "[ok] Supp Panel C"

# --- Supp Panel D: Scatter SC vs LIP Monkey S ---
copy_both "scatter/monkey_S_SC_vs_LIP_category_summary" \
          "Supp/Panel_D/left_S_category_SC_vs_LIP_scatter"
copy_both "scatter/monkey_S_SC_vs_LIP_saccade_summary" \
          "Supp/Panel_D/right_S_saccade_SC_vs_LIP_scatter"

cat > "$DST/Supp/Panel_D/source.md" << 'SRCEOF'
# Supp Panel D — Scatter (Monkey S, SC vs LIP)
- left: final_figures/all/scatter/monkey_S_SC_vs_LIP_category_summary.{png,svg}
- right: final_figures/all/scatter/monkey_S_SC_vs_LIP_saccade_summary.{png,svg}
SRCEOF
echo "[ok] Supp Panel D"

# --- Supp Panel E: Flow FEF vs SC sacc Monkey S ---
copy_both "flow/sacc_lag30ms/SFEF_vs_SSC_panel_d_iv" \
          "Supp/Panel_E/S_sacc_lag30ms_FEF_vs_SC_flow"

cat > "$DST/Supp/Panel_E/source.md" << 'SRCEOF'
# Supp Panel E — Flow (Monkey S, FEF vs SC, sacc lag30ms)
- final_figures/all/flow/sacc_lag30ms/SFEF_vs_SSC_panel_d_iv.{png,svg}
SRCEOF
echo "[ok] Supp Panel E"

# --- Supp Panel F: Flow LIP vs SC Monkey S ---
copy_both "flow/stim_lag80ms/SLIP_vs_SSC_panel_d_iv" \
          "Supp/Panel_F/top_S_stim_lag80ms_LIP_vs_SC_flow"
copy_both "flow/sacc_lag30ms/SLIP_vs_SSC_panel_d_iv" \
          "Supp/Panel_F/bottom_S_sacc_lag30ms_LIP_vs_SC_flow"

cat > "$DST/Supp/Panel_F/source.md" << 'SRCEOF'
# Supp Panel F — Flow (Monkey S, LIP vs SC)
- top: final_figures/all/flow/stim_lag80ms/SLIP_vs_SSC_panel_d_iv.{png,svg}
- bottom: final_figures/all/flow/sacc_lag30ms/SLIP_vs_SSC_panel_d_iv.{png,svg}
SRCEOF
echo "[ok] Supp Panel F"

echo ""
echo "============================================================"
echo "[DONE] Figures organized in $DST"
echo "============================================================"
echo ""

# Count files
NPNG=$(find "$DST/Main" "$DST/Supp" -name "*.png" | wc -l)
NSVG=$(find "$DST/Main" "$DST/Supp" -name "*.svg" | wc -l)
NMD=$(find "$DST/Main" "$DST/Supp" -name "source.md" | wc -l)
echo "  PNG files: $NPNG"
echo "  SVG files: $NSVG"
echo "  source.md files: $NMD"

if [ $ERRORS -gt 0 ]; then
  echo ""
  echo "[WARNING] $ERRORS files were missing!"
fi
