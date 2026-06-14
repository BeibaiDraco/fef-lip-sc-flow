# Information for Writing: Results & Figure Legends

This document provides all context needed to write the Results section and figure legends for the directed information flow figure (FEF, LIP, SC).

---

## 1. Scientific Context

### Question
Which brain areas encode task-relevant information first during a categorization-saccade task, and how does information flow between FEF (Frontal Eye Field), LIP (Lateral Intraparietal area), and SC (Superior Colliculus)?

### Key Findings
- FEF consistently leads LIP (and SC) in both **category** and **saccade direction** encoding at the single-trial level, in both monkeys
- **Directed information flow** (FEF→LIP, FEF→SC) dominates over the reverse directions during task-relevant epochs
- Results are consistent across Monkey M and Monkey S

### Analysis Pipeline (3 stages)
1. **Session-wise feature axes** — For each session and area, train a linear decoder to find an "encoding axis" for category or saccade direction; project each trial's population activity onto this axis to get a time-varying scalar "feature evidence" trace
2. **Single-trial onset latency** — Define when feature evidence first exceeds a baseline threshold for 5 consecutive bins; compare FEF vs LIP (and SC) onset times trial-by-trial
3. **Directed flow (lagged ridge regression)** — Test whether past activity in area A improves prediction of current activity in area B, beyond B's own self-history; summarize as "directed predictability gain" in bits

---

## 2. Final Figure Structure

### Main Figure (Figure_FEF_LIP_SC_Helvetica.pdf)

**Panel A** — QC AUC time courses, Monkey M
- Top: Category (stimulus-aligned), Bottom: Saccade direction (saccade-aligned)
- Each trace = one session; shows time-resolved decoding performance (AUC) for FEF (blue), LIP (red), SC (purple)
- Inset: mean ± SEM across sessions
- Demonstrates quality of encoding axes; AUC = 0.5 is chance, higher = better discrimination

**Panel B** — QC AUC time courses, Monkey S
- Same layout as Panel A

**Panel C** — Single-trial onset latency scatter, Monkey M
- Left: Category (stim-aligned), Right: Saccade (sacc-aligned)
- Combined scatter: FEF (x-axis) vs LIP (red dots) and SC (purple dots)
- Points above diagonal → FEF encodes earlier
- Reports: N trials, mean/median latency difference, p-value (sign-flip permutation test)

**Panel D** — Single-trial onset latency scatter, Monkey S
- Same layout as Panel C

**Panel E** — Directed predictability gain, Monkey M
- Top: FEF↔LIP, category (stim-aligned, lag 80ms)
- Middle: FEF↔LIP, saccade (sacc-aligned, lag 50ms)
- Bottom: FEF↔SC, category (stim-aligned, lag 30ms)
- Each subplot shows both directions (source→target colored by source area)
- Black dots = time bins with significant net flow (p < 0.05, group permutation test)
- Shaded regions = SEM across sessions

**Panel F** — Directed predictability gain, Monkey S
- Same layout as Panel E

### Supplementary Figure (supp_FEF-LIP-SC-Helvetica.pdf)

| Panel | Content |
|-------|---------|
| **A** | SC vs LIP onset latency scatter — Monkey M (left: category, right: saccade) |
| **B** | Directed flow LIP↔SC — Monkey M (top: stim/lag80ms, bottom: sacc/lag30ms) |
| **C** | Directed flow FEF↔SC — Monkey M, sacc/lag30ms |
| **D** | SC vs LIP onset latency scatter — Monkey S (left: category, right: saccade) |
| **E** | Directed flow FEF↔SC — Monkey S, sacc/lag30ms |
| **F** | Directed flow LIP↔SC — Monkey S (top: stim/lag80ms, bottom: sacc/lag30ms) |

---

## 3. Key Methodological Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Binning | 20ms window, 10ms step | Sliding window; maintains 10ms resolution |
| FEF↔LIP category lag | 80ms | Stimulus-aligned |
| FEF↔LIP saccade lag | 50ms | Saccade-aligned |
| SC lag (all pairs) | 30ms | Shorter lag for subcortical area |
| QC threshold | AUC ≥ 0.65 | For session inclusion (symmetric) |
| Significance | p < 0.05 | Group permutation test (4096 replicates) |
| Onset threshold | μ_baseline + 4σ | Sustained for 5 consecutive bins |
| Onset smoothing | 20ms Gaussian | Applied before threshold crossing |
| Trial inclusion | All trials | PT ≥ 200ms |
| Ridge penalty | λ = 10⁻² | For lagged regression |

### Lag Selection Rationale
- Guided by population latency results and single-trial latency estimates
- FEF→LIP: longer lags (50–80ms) reflect cortical-cortical communication delay
- SC pairs: shorter lag (30ms) reflects faster subcortical pathways
- Robustness verified across multiple lags (30, 50, 80, 100ms)

---

## 4. Key Terminology to Explain in Text

### "Directed Predictability Gain" (Panels E, F)
1. **Intuition**: How much does knowing area A's recent activity improve prediction of area B's current activity, beyond what B's own history can predict?
2. **Technical**: Compare a reduced model (predict B from B's own lagged history) to a full model (add A's lagged history); improvement measured in bits as (L/2) × log₂(SSE_reduced / SSE_full)
3. **Interpretation**: Zero = no predictive benefit from source area; Positive = source area history helps predict target; Net flow = (A→B) − (B→A), positive when A→B dominates

### "AUC" (Panels A, B)
- Area Under the ROC Curve for classifying trials by feature (category or saccade direction) based on projection onto the encoding axis
- 0.5 = chance; 1.0 = perfect; each trace = one recording session

### "Feature axis" / "Encoding axis"
- A direction in neural population space (found by L2-regularized logistic regression) that best separates trials by category or saccade direction
- Projection onto this axis yields a scalar "feature evidence" value per trial per time bin

---

## 5. Writing Guidelines (from Dave's Feedback)

The Results section should:

1. **Explain Panels A/B first** — What AUC measures, that each trace is one session, what the time courses show about encoding emergence in each area
2. **Explain Panels C/D** — How single-trial onset latency is defined (threshold crossing), what the scatter plots show (FEF vs LIP/SC), the statistical test
3. **Explain Panels E/F clearly** — Define "directed predictability gain" in accessible terms; explain that both directions are plotted; explain what asymmetry means biologically; explain the significance markers
4. **Cover all three area pairs** — FEF↔LIP (main), FEF↔SC, and LIP↔SC (supplementary)
5. **Report per-monkey results** — Monkeys M and S separately; include N trials/sessions, mean latency differences, p-values

### Style
- Active voice where possible
- Define technical terms on first use
- Reference figure panels explicitly (e.g., "Fig. X**A**")
- Be precise about trial/session inclusion criteria
- Clarify monkey-specific vs pooled results

---

## 6. Methods Section Reference

### Spike-count binning
- Stimulus-aligned: Δt = 10ms, window [−250, 800]ms from stimulus onset
- Saccade-aligned: Δt = 5ms, window [−400, 300]ms from saccade onset
- Within-session z-scoring across all trials and time bins

### Feature axis training
- L2-regularized logistic regression; C selected by 5-fold stratified CV over {0.1, 0.3, 1, 3, 10}
- Category axis: trained on 0.10–0.30s post-stimulus
- Saccade axis: trained on −0.10 to −0.03s pre-saccade; orthogonalized to category axis (invariant axis)
- Saccade decoding uses per-trial weights balancing joint (C, S) strata

### Onset detection
- Signed evidence: multiply projection by trial label
- Smooth with Gaussian kernel (σ = 20ms)
- Threshold: μ_baseline + 4σ_baseline per trial
- Onset = first time exceeding threshold for 5 consecutive bins
- Category baseline: [−0.20, 0.00]s, search: [0.00, 0.50]s
- Saccade baseline: [−0.35, −0.20]s, search: [−0.20, 0.20]s
- Statistical test: sign-flip permutation on paired differences (20,000 permutations)

### Directed flow (lagged ridge regression)
- Evoked subtraction: subtract smoothed (σ=10ms) across-trial mean
- Lag window: 80ms (FEF↔LIP stim), 50ms (FEF↔LIP sacc), 30ms (SC pairs)
- Ridge penalty λ = 10⁻²
- Flow metric: (L/2) × log₂(SSE_reduced / SSE_full) in bits
- Within-session null: 500 CR-stratified trial shuffles
- Group significance: 4096 replicates sampling one permutation per session; 50ms moving-average smoothing; one-sided p < 0.05

---

## 7. Sessions and Data

- 23 sessions total across 2 monkeys
- Monkey M: 11 sessions (2020), areas MFEF / MLIP / MSC
- Monkey S: 12 sessions (2023), areas SFEF / SLIP / SSC
- QC filtering is symmetric: both areas in a pair must reach AUC ≥ 0.65

---

*Document prepared for manuscript writing. See README.md for reproduction commands and directory structure.*
