# Paper Project: Directed Information Flow Between FEF, LIP, and SC

This directory contains the analysis pipeline and output for the paper figure on directed information flow between brain areas (FEF, LIP, SC) during a categorization-saccade task in macaque monkeys.

---

## Final Published Figures

The two final figures used in the paper are located in `../figures_for_pub/`:

| File | Description |
|------|-------------|
| `Figure_FEF_LIP_SC_Helvetica.pdf` | **Main Figure** — 6-panel figure (A–F) |
| `supp_FEF-LIP-SC-Helvetica.pdf` | **Supplementary Figure** — 6-panel figure (A–F) |

### Main Figure Layout

| Panel | Content | Source Files (`final_figures/all/`) |
|-------|---------|-------------------------------------|
| **A** | QC AUC time courses — Monkey M (top: category/stim-aligned, bottom: saccade/sacc-aligned) | `qc/qc_stim_category_M_20mssw_nofilter_FEF_LIP_SC_summary.png`, `qc/qc_sacc_M_20mssw_nofilter_FEF_LIP_SC_summary.png` |
| **B** | QC AUC time courses — Monkey S (top: category, bottom: saccade) | `qc/qc_stim_category_S_20mssw_nofilter_FEF_LIP_SC_summary.png`, `qc/qc_sacc_S_20mssw_nofilter_FEF_LIP_SC_summary.png` |
| **C** | Single-trial onset latency scatter — Monkey M, FEF vs LIP+SC (left: category, right: saccade) | `scatter/monkey_M_FEF_vs_LIP_SC_combined_category_summary.png`, `scatter/monkey_M_FEF_vs_LIP_SC_combined_saccade_summary.png` |
| **D** | Single-trial onset latency scatter — Monkey S, FEF vs LIP+SC (left: category, right: saccade) | `scatter/monkey_S_FEF_vs_LIP_SC_combined_category_summary.png`, `scatter/monkey_S_FEF_vs_LIP_SC_combined_saccade_summary.png` |
| **E** | Directed flow — Monkey M (top: FEF↔LIP stim/lag80ms, middle: FEF↔LIP sacc/lag50ms, bottom: FEF↔SC stim/lag30ms) | `flow/stim_lag80ms/MFEF_vs_MLIP_panel_d_iv.svg`, `flow/sacc_lag50ms/MFEF_vs_MLIP_panel_d_iv.png`, `flow/stim_lag30ms/MFEF_vs_MSC_panel_d_iv.svg` |
| **F** | Directed flow — Monkey S (top: FEF↔LIP stim/lag80ms, middle: FEF↔LIP sacc/lag50ms, bottom: FEF↔SC stim/lag30ms) | `flow/stim_lag80ms/SFEF_vs_SLIP_panel_d_iv.png`, `flow/sacc_lag50ms/SFEF_vs_SLIP_panel_d_iv.svg`, `flow/stim_lag30ms/SFEF_vs_SSC_panel_d_iv.png` |

### Supplementary Figure Layout

| Panel | Content | Source Files (`final_figures/all/`) |
|-------|---------|-------------------------------------|
| **A** | SC vs LIP onset latency scatter — Monkey M (left: category, right: saccade) | `scatter/monkey_M_SC_vs_LIP_category_summary.png`, `scatter/monkey_M_SC_vs_LIP_saccade_summary.png` |
| **B** | Directed flow LIP↔SC — Monkey M (top: stim/lag80ms, bottom: sacc/lag30ms) | `flow/stim_lag80ms/MLIP_vs_MSC_panel_d_iv.svg`, `flow/sacc_lag30ms/MLIP_vs_MSC_panel_d_iv.png` |
| **C** | Directed flow FEF↔SC — Monkey M, sacc/lag30ms | `flow/sacc_lag30ms/MFEF_vs_MSC_panel_d_iv.png` |
| **D** | SC vs LIP onset latency scatter — Monkey S (left: category, right: saccade) | `scatter/monkey_S_SC_vs_LIP_category_summary.png`, `scatter/monkey_S_SC_vs_LIP_saccade_summary.png` |
| **E** | Directed flow FEF↔SC — Monkey S, sacc/lag30ms | `flow/sacc_lag30ms/SFEF_vs_SSC_panel_d_iv.png` |
| **F** | Directed flow LIP↔SC — Monkey S (top: stim/lag80ms, bottom: sacc/lag30ms) | `flow/stim_lag80ms/SLIP_vs_SSC_panel_d_iv.png`, `flow/sacc_lag30ms/SLIP_vs_SSC_panel_d_iv.svg` |

---

## Analysis Pipeline

### 20ms Sliding Window Workflow (Current)

All figures use a **20ms sliding window** (20ms integration, 10ms step), maintaining 10ms temporal resolution while smoothing over 20ms.

#### Key Parameters

| Parameter | Stim (Category) | Sacc (Saccade) |
|-----------|-----------------|----------------|
| Alignment | stim | sacc |
| Orientation | vertical | horizontal |
| Window / Step | 20ms / 10ms | 20ms / 10ms |
| **FEF↔LIP lag** | **80ms** | **50ms** |
| **FEF↔SC / LIP↔SC lag** | **30ms** | **30ms** |
| Evoked sigma | 10ms | 10ms |
| QC threshold | 0.65 | 0.65 |
| Smooth (summary) | 20ms | 20ms |

#### Tag Naming Convention

- Axes: `axes_peakbin_stimCR-stim-vertical-20mssw`, `axes_peakbin_saccS-sacc-horizontal-20mssw`
- Flow (FEF↔LIP): `evoked_peakbin_stimC_vertical_lag80ms_20mssw-none-trial`, `evoked_peakbin_saccS_horizontal_lag50ms_20mssw-none-trial`
- Flow (SC pairs): `evoked_peakbin_stimC_vertical_lag30ms_20mssw-none-trial`, `evoked_peakbin_saccS_horizontal_lag30ms_20mssw-none-trial`

### Session List

23 sessions total (in `sid_list.txt`):

- **Monkey M (2020)**: 20200327, 20200328, 20200401, 20200402, 20200926, 20200929, 20201001, 20201004, 20201204, 20201211, 20201216
- **Monkey S (2023)**: 20230622, 20230627, 20230705, 20230707, 20230710, 20231025, 20231103, 20231109, 20231121, 20231123, 20231130, 20231205

### Reproduction Commands

```bash
# From paper_project_final/ directory

# 1. Build caches
python cli/build_caches_all.py --align stim --sid_list sid_list.txt
python cli/build_caches_all.py --align sacc --sid_list sid_list.txt

# 2. Run per-session axes + QC + flow (SLURM)
sbatch jobs/peakbin_axes_qc_flow_array_20ms_sliding.sbatch

# 3. Summarize flows across sessions
# Stim category (FEF↔LIP, lag 80ms)
python cli/summarize_flow_across_sessions.py \
    --out_root out --align stim \
    --tags evoked_peakbin_stimC_vertical_lag80ms_20mssw-none-trial \
    --qc_threshold 0.65 \
    --qc_tag axes_peakbin_stimCR-stim-vertical-20mssw \
    --smooth_ms 20 --group_diff_p

# Sacc saccade (FEF↔LIP, lag 50ms)
python cli/summarize_flow_across_sessions.py \
    --out_root out --align sacc \
    --tags evoked_peakbin_saccS_horizontal_lag50ms_20mssw-none-trial \
    --qc_threshold 0.65 \
    --qc_tag axes_peakbin_saccS-sacc-horizontal-20mssw \
    --smooth_ms 20 --group_diff_p

# 4. Trial onset latency figures
python cli/trial_onset_comprehensive.py \
    --out_root out --sid_list sid_list.txt \
    --align stim sacc \
    --axes_tag_stim axes_peakbin_stimCR-stim-vertical-20mssw \
    --axes_tag_sacc axes_peakbin_saccS-sacc-horizontal-20mssw \
    --sliding_window_ms_stim 20 --sliding_step_ms_stim 10 \
    --sliding_window_ms_sacc 20 --sliding_step_ms_sacc 10 \
    --qc_threshold 0.65 \
    --tag trialonset_comprehensive_20mssw

# 5. QC paper figures
python cli/plot_qc_paper.py \
    --stim_qc_subdir axes_peakbin_stimCR-stim-vertical-20mssw \
    --sacc_qc_subdir axes_peakbin_saccS-sacc-horizontal-20mssw \
    --suffix _20mssw --smooth_ms 20 --qc_threshold 0.65
```

---

## Directory Structure

```
paper_project_final/
├── cli/                   # CLI scripts for each analysis step
├── paperflow/             # Core analysis modules (axes, flow, qc, norm)
├── jobs/                  # SLURM batch scripts
├── out/                   # Per-session output (caches, axes, qc, flow, summaries)
├── final_figures/         # Figures used for publication
│   ├── all/               # All trials (used in paper)
│   │   ├── qc/            # AUC time course panels
│   │   ├── scatter/       # Onset latency scatter panels
│   │   └── flow/          # Directed flow panels (by lag)
│   └── correctonly/       # Correct trials only (reference)
├── sid_list.txt           # Session IDs
├── for_writing.md         # Context document for writing the Results section
└── README.md              # This file
```

---

## Area Color Scheme

| Area / Direction | Color | Hex |
|------------------|-------|-----|
| FEF | Blue | `#0e87cc` |
| LIP | Red | `#c00a37` |
| SC | Purple | `#7b4fa3` |

Flow direction colors follow the **source area** (e.g., FEF→LIP uses FEF blue).

---

## Notes

- Monkey M sessions: prefix `2020`, areas prefixed `M` (MFEF, MLIP, MSC)
- Monkey S sessions: prefix `2023`, areas prefixed `S` (SFEF, SLIP, SSC)
- "vertical" orientation = category/stim-aligned; "horizontal" = saccade/sacc-aligned
- QC filtering is symmetric: both areas in a pair must pass AUC ≥ 0.65
- `_panel_d_iv` flow figures show both directions with significance dots (the "iv" variant)
