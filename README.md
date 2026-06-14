# Directed Information Flow Between FEF, LIP, and SC

Analysis code and publication figures for the study of **directed information flow between
the Frontal Eye Field (FEF), Lateral Intraparietal area (LIP), and Superior Colliculus (SC)**
during a categorization–saccade task in macaque monkeys.

This repository is a **clean, reviewer-facing snapshot** of the project: it contains the core
analysis library, the command-line pipeline, the cluster job templates, the methods
documentation, and the final figures used in the paper. Large regenerable outputs and raw
neural data are not bundled here (see [Data availability](#data-availability) below).

---

## What's in this repository

```
.
├── paper_project_final/        # Analysis code, pipeline, and methods docs
│   ├── README.md               # ► Full pipeline & reproduction guide (start here)
│   ├── PROJECT_SUMMARY.md       # High-level technical overview
│   ├── DATASET_STRUCTURE.md     # Raw-data layout, session IDs, trial schema
│   ├── QC_SUMMARY.md            # Quality-control thresholds & per-pair session counts
│   ├── for_writing.md           # Context notes for the Results section
│   ├── paperflow/               # Core library (axes, binning, flow, qc, norm, io, …)
│   ├── cli/                     # CLI scripts for each analysis stage
│   ├── jobs/                    # SLURM batch templates (cluster reproduction)
│   ├── fonts/                   # Helvetica-equivalent fonts for figure rendering
│   ├── sid_list.txt             # 23 session IDs used in the paper
│   └── run_*.sh                 # Convenience runners for cross-session summaries
├── figures_for_pub/             # ► Final figures used in the paper
│   ├── Figure_FEF_LIP_SC_Helvetica.pdf   # Main figure (6 panels, A–F)
│   ├── supp_FEF-LIP-SC-Helvetica.pdf     # Supplementary figure (6 panels, A–F)
│   ├── Main/Panel_A … Panel_F/  # Individual main-figure panels (PNG + SVG + source.md)
│   ├── Supp/Panel_A … Panel_F/  # Individual supplementary panels
│   └── readme_of_figures.md     # Maps each panel to its source analysis output
└── requirements.txt             # Pinned Python environment (Python 3.11)
```

The two final figures are in [`figures_for_pub/`](figures_for_pub/). Each panel is also
provided as an editable SVG plus a `source.md` recording the analysis output it came from.
See [`figures_for_pub/readme_of_figures.md`](figures_for_pub/readme_of_figures.md) for the
full panel-to-source mapping.

## Method in brief

- Two monkeys (M, recorded 2020; S, recorded 2023), **23 sessions** with simultaneous
  recordings from ≥2 of FEF/LIP/SC.
- Per area and time bin, an encoding **axis** (category or saccade direction) is trained;
  time-resolved decoding (AUC) provides **quality control**.
- **Directed flow** between area pairs is estimated with lagged ridge regression of one
  area's projected activity onto another's, using a 20 ms sliding window (10 ms step).
- Cross-session summaries with QC filtering (AUC ≥ 0.65, symmetric) and group statistics.

The full step-by-step pipeline, parameters, tag conventions, and reproduction commands are in
[`paper_project_final/README.md`](paper_project_final/README.md).

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core stack: NumPy, SciPy, pandas, h5py, scikit-learn, matplotlib (Python 3.11; see
[`requirements.txt`](requirements.txt) for exact pins).

## Data availability

The raw neural data (pre-sorted spike times and trial metadata, ~0.9 GB across the 23
sessions) is **not included** in this repository to keep it lightweight. It is available
from the authors on reasonable request. With the data placed under
`paper_project_final/RCT_02/` (layout documented in
[`DATASET_STRUCTURE.md`](paper_project_final/DATASET_STRUCTURE.md)), the pipeline regenerates
all intermediate outputs and figures.

The following are intentionally omitted because they are large and fully regenerable from the
code plus the raw data: per-session caches/axes/QC/flow outputs (`out/`), intermediate figure
panels (`final_figures/`), cluster logs (`logs/`), and rerun directories.

## Citation

> Citation / preprint link to be added upon publication.

## Contact

Draco (Yunlong) Xu — xuyunlongbeibai@gmail.com
