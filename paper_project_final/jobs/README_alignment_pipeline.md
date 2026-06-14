# Alignment Analysis Pipeline — Multi-PT, Per-Monkey, Balanced

## Overview

This pipeline runs two complementary analyses across multiple PT thresholds,
separated by monkey, with trial-balancing variants:

1. **Alignment Index (AI)** — pooled K-dimensional subspace analysis
2. **Cosine Alignment** — per-session 1D axis alignment

## Directory Structure

```
out/axis_alignment_pt{X}_summary/
  monkey_M/
    alignment_index/
      AI_case_i_correctonly_simple_nobal.json      # no balancing
      AI_case_i_correctonly_simple_sbal.json       # saccade-balanced
      AI_case_i_correctonly_simple_cbal.json       # stimulus-balanced
      AI_case_i_correctonly_simple_jbal.json       # joint-balanced
      ai_barplot_correctonly_simple_nobal_manifold.png
      ai_barplot_correctonly_simple_nobal_shuffle.png
      ai_variance_curves_correctonly_simple_nobal.png
      ...  (same for alltrials, rich)
    cosine/
      boxplot_original_correctonly_cov.png
      boxplot_original_correctonly_shuffle.png
      cos_comparison_original_correctonly.png
      cos_comparison_original_correctonly_rich.png
      cos_comparison_original_correctonly_shufnull.png
      ...  (same for alltrials)
    tdr/
      tdr_case_i_correctonly_montage.png           # per-monkey session grid
      tdr_case_iv_correctonly_montage.png
      ...
  monkey_S/
    alignment_index/  (same structure)
    cosine/           (same structure)
    tdr/              (same structure)

out/tdr/                                           # aggregated TDR figures
  pt300/
    pt300_case_i_correctonly/
      tdr_monkey_M.png                             # 4-panel aggregated figure
      tdr_monkey_S.png
    pt300_case_iv_correctonly/
      tdr_monkey_M.png
      ...
  pt200/
    pt200_case_i_correctonly/
      ...
```

## sbatch Files

| File | Purpose | Array? | Key Env Vars |
|------|---------|--------|--------------|
| `jobs/train_axes.sbatch` | Train discriminative axes per session | Yes (1-23) | `PT_MIN` |
| `jobs/axis_alignment.sbatch` | Per-session cosine alignment (7 cases) | Yes (1-23) | `PT_MIN` |
| `jobs/alignment_index.sbatch` | Pooled AI analysis (7 cases) | Yes (0-6) | `PT_MIN`, `MONKEY`, `BALANCE` |
| `jobs/alignment_summary.sbatch` | Generate figures from saved results | No | `PT_MIN`, `MONKEY`, `BALANCE` |
| `jobs/cross_projection.sbatch` | Re-generate TDR figures only (standalone) | Yes (1-23) | `PT_MIN` |
| `jobs/cross_auc.sbatch` | Cross-projection AUC over time (7 cases) | No | `PT_MIN`, `FILTER_MODE` |

### Environment Variables

- `PT_MIN` — Processing time threshold in ms (default: 300). Windows scale:
  stim=[0, PT/1000], sacc=[-PT/1000, 0]
- `MONKEY` — `M`, `S`, or `both` (default: `both`)
- `BALANCE` — Trial balancing mode (default: `none`):
  - `none` — raw condition averaging (no balancing)
  - `saccade` — D_S balanced over category (removes category confound from saccade matrix)
  - `stimulus` — D_C balanced over saccade (removes saccade confound from category matrix)
  - `joint` — both D_C and D_S balanced (gold standard)
- `FILTER_MODE` — `correctonly`, `alltrials`, or `both` (default: `both`)

## Submission Commands

### PT=300 (axes and per-session cosine results already exist)

```bash
# Step 1: AI analysis — 2 monkeys × 4 balance modes = 8 array jobs
for M in M S; do
  for B in none saccade stimulus joint; do
    PT_MIN=300 MONKEY=$M BALANCE=$B sbatch jobs/alignment_index.sbatch
  done
done

# Step 2: Cosine summary (re-groups existing per-session results by monkey)
PT_MIN=300 MONKEY=M BALANCE=none sbatch jobs/alignment_summary.sbatch
PT_MIN=300 MONKEY=S BALANCE=none sbatch jobs/alignment_summary.sbatch

# Step 3: AI figure generation (after Step 1 finishes)
for M in M S; do
  for B in none saccade stimulus joint; do
    PT_MIN=300 MONKEY=$M BALANCE=$B sbatch jobs/alignment_summary.sbatch
  done
done
```

### New PT thresholds (280, 250, 220) — full pipeline

```bash
for PT in 280 250 220; do
  # Phase 1: Train axes (SLURM array, ~23 sessions)
  JID=$(PT_MIN=$PT sbatch --parsable jobs/train_axes.sbatch)

  # Phase 2: Per-session cosine alignment (depends on Phase 1)
  COS_JID=$(PT_MIN=$PT sbatch --parsable --dependency=afterok:$JID jobs/axis_alignment.sbatch)

  # Phase 3: AI analysis (independent of Phases 1-2)
  AI_JIDS=""
  for M in M S; do
    for B in none saccade stimulus joint; do
      AJ=$(PT_MIN=$PT MONKEY=$M BALANCE=$B sbatch --parsable jobs/alignment_index.sbatch)
      AI_JIDS="${AI_JIDS}:${AJ}"
    done
  done

  # Phase 4: Summary/figures (after Phases 2+3 finish)
  DEP="afterany${AI_JIDS}:${COS_JID}"
  for M in M S; do
    # Cosine summary (only needs cosine results, balance doesn't matter)
    PT_MIN=$PT MONKEY=$M BALANCE=none sbatch --dependency=afterok:$COS_JID jobs/alignment_summary.sbatch

    # AI figures (needs AI results for each balance mode)
    for B in none saccade stimulus joint; do
      PT_MIN=$PT MONKEY=$M BALANCE=$B sbatch --dependency=$DEP jobs/alignment_summary.sbatch
    done
  done

  # Phase 5: Cross-projection AUC (after axes exist from Phase 1)
  PT_MIN=$PT sbatch --dependency=afterok:$JID jobs/cross_auc.sbatch
done
```

### Submit everything at once (convenience script)

```bash
# All 4 PTs in one go:
for PT in 300 280 250 220; do
  if [[ "$PT" != "300" ]]; then
    # New PTs need axis training first
    JID=$(PT_MIN=$PT sbatch --parsable jobs/train_axes.sbatch)
    PT_MIN=$PT sbatch --dependency=afterok:$JID jobs/axis_alignment.sbatch
  fi

  for M in M S; do
    for B in none saccade stimulus joint; do
      PT_MIN=$PT MONKEY=$M BALANCE=$B sbatch jobs/alignment_index.sbatch
    done
  done
done
```

## Monitoring

```bash
# Check all your jobs
squeue -u $USER

# Check specific array job
squeue -j <JOBID>

# Check logs for a specific array task
cat logs/ai_pool_<JOBID>_<TASK>.out

# Count completed results for a PT/monkey
ls out/axis_alignment_pt300_summary/monkey_M/alignment_index/AI_*.json | wc -l
```

## TDR Cross-Projection Figures

TDR (Targeted Dimensionality Reduction) trajectory figures are generated
**automatically** as part of `axis_alignment.sbatch` — no extra commands needed.
They can also be re-generated independently using `cross_projection.sbatch`.

### What the 4 panels show

Each per-session figure has 4 panels:

1. **Direction-level trajectories** (6 dirs × 2 saccade sides = up to 12 curves):
   Projects condition-averaged neural activity onto sS (x) vs sC (y) over time.
   Red-family colors = red-category directions (75°, 135°, 195°); blue-family =
   green-category (15°, 255°, 315°). Solid = saccade left, dashed = saccade right.
   *Key test*: directions within the same category should cluster on sC, proving
   abstract category encoding rather than direction tuning.

2. **Two-epoch snapshots**: Open markers = early (category epoch), filled = late
   (saccade epoch). Arrows connect the same condition across time. Shows category
   separation emerging first (vertical), then saccade (horizontal).

3. **Collapsed 4-trajectory** (2C × 2S): Clean version with 4 conditions.
   If orthogonal, trajectories trace an expanding rectangle over time.

4. **Time-course selectivity**: Per-condition sC projections as lines; red shading =
   ΔC selectivity on sC; green shading = ΔS selectivity on sS. Shows *when* each
   axis activates.

### Standalone re-generation

```bash
# Re-generate TDR figures only (without re-running alignment statistics)
PT_MIN=300 sbatch jobs/cross_projection.sbatch

# With montage summary
PT_MIN=300 MONKEY=both BALANCE=none sbatch jobs/alignment_summary.sbatch
```

### Output

- Per-session: `out/tdr/{tag}/tdr_{sid}.png`
- Montage: `out/axis_alignment_pt{X}_summary/monkey_{M}/tdr/tdr_{case}_montage.png`

## Cross-Projection AUC (Orthogonality Test)

Tests whether information "leaks" between axes by decoding the wrong
variable from each axis projection at every time bin. Uses **sS_raw** (not
sS_inv) to test the natural geometry of the trained axes.

### What the 4 curves show

- **C from sC** (solid blue): Category decoding from category axis — should be high
- **S from sS** (solid red): Saccade decoding from saccade axis — should be high
- **S from sC** (dashed red): Saccade decoding from category axis — should be ~0.5 if orthogonal
- **C from sS** (dashed blue): Category decoding from saccade axis — should be ~0.5 if orthogonal

### Standalone generation

```bash
# All 7 cases × 2 monkeys × filter modes
PT_MIN=300 sbatch jobs/cross_auc.sbatch

# Specific filter mode
PT_MIN=200 FILTER_MODE=correctonly sbatch jobs/cross_auc.sbatch
```

### Output

- Figures: `out/tdr/{tag}/cross_auc_monkey_{M,S}.{png,pdf}`
- Data: `out/tdr/{tag}/cross_auc_monkey_{M,S}.npz`
- Summary: `out/axis_alignment_pt{X}_summary/monkey_{M}/cross_auc/`

## Balance Mode Explanation

The AI = var(D_C onto PCs_S) / var(D_C onto PCs_C) can be biased if saccade
direction is correlated with stimulus category due to behavioral preference.

- **No balance**: Raw condition averages. Fastest, uses all data, but potentially
  confounded if monkey has directional bias.
- **Saccade balance**: For each saccade condition, averages equally across
  category sub-conditions. Removes category confound from PCs_S.
- **Stimulus balance**: For each category condition, averages equally across
  saccade sub-conditions. Removes saccade confound from PCs_C.
- **Joint balance**: Both. Gold standard — matches decoding axis approach.
