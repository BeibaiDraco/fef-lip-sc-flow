#!/usr/bin/env python3
"""
Pooled Alignment Index (AI) Analysis — Elsayed et al. (2016) / Peysakhovich et al. (2024)

Computes the Alignment Index between category and saccade PCA subspaces,
pooling neurons across all sessions. This measures whether category and
saccade signals occupy orthogonal population subspaces.

Method (per case):
  1. For each session, compute condition-averaged firing rates
  2. Pool neurons across all sessions
  3. Normalize per-neuron (range + 5, Elsayed style)
  4. PCA on category (D_C) and saccade (D_S) matrices separately
  5. AI = Σ VarExpl(D_C onto D_S PCs) / Σ VarExpl(D_C onto D_C PCs)
  6. Covariance-matched null distribution (Elsayed method, 5000 iterations)

Cases:
  Same-align (i-iii): Both D_C and D_S from sacc cache [-0.30, 0.00]s
  Cross-align (iv-vi): D_C from stim cache [0.00, 0.30]s, D_S from sacc cache [-0.30, 0.00]s
  Case vii: sacc-vertical vs sacc-horizontal (saccade subspace alignment control)

Windows (scaled to PT threshold, PT>X guarantee):
  Stim [0.00, X/1000]s — guaranteed pre-saccade
  Sacc [-X/1000, 0.00]s — guaranteed post-stimulus

Usage:
  python cli/alignment_index_pooled.py --filter correctonly --cond_mode simple
  python cli/alignment_index_pooled.py --filter alltrials --cond_mode rich
  python cli/alignment_index_pooled.py --filter correctonly --cond_mode both
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import orth

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paperflow.norm import sliding_window_cache_data


# =============================================================================
# Constants
# =============================================================================

PROJECT = Path(os.environ.get(
    "PAPER_HOME",
    "/project/bdoiron/dracoxu/rct-fsflow/paper_project_final",
))

# Default windows for PT>300  (overridden dynamically by make_windows())
_DEFAULT_WIN_STIM = (0.00, 0.30)   # stim-aligned category epoch
_DEFAULT_WIN_SACC = (-0.30, 0.00)  # sacc-aligned saccade epoch


def make_windows(pt_min_ms: float):
    """Return (WIN_STIM, WIN_SACC) scaled to the given PT threshold."""
    pt_s = pt_min_ms / 1000.0
    return (0.0, pt_s), (-pt_s, 0.0)


# Sliding window parameters
SW_WINDOW_MS = 20.0
SW_STEP_MS = 10.0
NATIVE_BIN_MS_SACC = 5.0
NATIVE_BIN_MS_STIM = 10.0

# Elsayed normalization constant (spikes/s, added to range denominator)
NORM_CONSTANT = 5.0

# Minimum trials per condition per session to include that session
MIN_TRIALS_PER_COND = 3

# Default PCA and null parameters
DEFAULT_K = 12
DEFAULT_N_NULL = 5000
DEFAULT_SEED = 42


# =============================================================================
# Case definitions
# =============================================================================

CASE_ORDER = ["case_i", "case_ii", "case_iii",
              "case_iv", "case_v", "case_vi", "case_vii"]

# Case definitions (window-independent parts).  C_win / S_win are filled in
# by build_cases() based on the actual PT threshold.
_CASE_TEMPLATES = {
    "case_i": {
        "label": "i (sacc-h)", "type": "same",
        "C_align": "sacc", "C_ori": "horizontal",
        "S_align": "sacc", "S_ori": "horizontal",
        "C_label": "category", "S_label": "saccade",
    },
    "case_ii": {
        "label": "ii (sacc-p)", "type": "same",
        "C_align": "sacc", "C_ori": "pooled",
        "S_align": "sacc", "S_ori": "pooled",
        "C_label": "category", "S_label": "saccade",
    },
    "case_iii": {
        "label": "iii (sacc-v)", "type": "same",
        "C_align": "sacc", "C_ori": "vertical",
        "S_align": "sacc", "S_ori": "vertical",
        "C_label": "category", "S_label": "saccade",
    },
    "case_iv": {
        "label": "iv (stim-h)", "type": "cross",
        "C_align": "stim", "C_ori": "horizontal",
        "S_align": "sacc", "S_ori": "horizontal",
        "C_label": "category", "S_label": "saccade",
    },
    "case_v": {
        "label": "v (stim-p)", "type": "cross",
        "C_align": "stim", "C_ori": "pooled",
        "S_align": "sacc", "S_ori": "pooled",
        "C_label": "category", "S_label": "saccade",
    },
    "case_vi": {
        "label": "vi (stim-v→sacc-h)", "type": "cross",
        "C_align": "stim", "C_ori": "vertical",
        "S_align": "sacc", "S_ori": "horizontal",
        "C_label": "category", "S_label": "saccade",
    },
    "case_vii": {
        "label": "vii (sacc-v→sacc-h)", "type": "same",
        "C_align": "sacc", "C_ori": "vertical",
        "S_align": "sacc", "S_ori": "horizontal",
        "C_label": "saccade", "S_label": "saccade",
    },
}


def build_cases(pt_min_ms: float = 300.0) -> Dict:
    """Build CASES dict with windows scaled to the PT threshold."""
    win_stim, win_sacc = make_windows(pt_min_ms)
    cases = {}
    for k, tmpl in _CASE_TEMPLATES.items():
        c = dict(tmpl)
        c["C_win"] = win_stim if c["C_align"] == "stim" else win_sacc
        c["S_win"] = win_sacc  # S side is always sacc-aligned
        cases[k] = c
    return cases


# Backward-compatible default (used if someone imports CASES directly)
CASES = build_cases(300.0)

CASE_COLORS = {
    "case_i":   "#3498db",
    "case_ii":  "#2ecc71",
    "case_iii": "#1abc9c",
    "case_iv":  "#e74c3c",
    "case_v":   "#9b59b6",
    "case_vi":  "#f39c12",
    "case_vii": "#e67e22",
}


# =============================================================================
# Utility functions
# =============================================================================

def load_npz(p: Path) -> Dict:
    """Load NPZ file and parse meta if present."""
    d = np.load(p, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    if "meta" in out and not isinstance(out["meta"], dict):
        try:
            out["meta"] = json.loads(out["meta"].item())
        except Exception:
            pass
    return out


def get_fef_area(sid: str) -> str:
    """Return FEF area name based on monkey."""
    return "MFEF" if sid.startswith("2020") else "SFEF"


def get_monkey(sid: str) -> str:
    return "M" if sid.startswith("2020") else "S"


def trial_mask(cache: Dict, orientation: str,
               pt_min_ms: float) -> np.ndarray:
    """Build trial mask: correct trials, orientation filter, PT filter."""
    N = cache["Z"].shape[0]
    keep = np.ones(N, dtype=bool)

    # Correct trials
    if "lab_is_correct" in cache:
        keep &= cache["lab_is_correct"].astype(bool)

    # Orientation filter
    if orientation != "pooled" and "lab_orientation" in cache:
        keep &= (cache["lab_orientation"].astype(str) == orientation)

    # PT filter
    if "lab_PT_ms" in cache:
        PT = cache["lab_PT_ms"].astype(float)
        keep &= np.isfinite(PT) & (PT >= pt_min_ms)

    return keep


def get_condition_labels(cache: Dict, label_type: str, cond_mode: str,
                         mask: np.ndarray) -> np.ndarray:
    """
    Get condition labels for condition averaging.

    label_type: "category" or "saccade"
    cond_mode: "simple" or "rich"

    Simple:
      category → lab_C (±1, 2 conditions)
      saccade  → lab_S (±1, 2 conditions)

    Rich:
      category → lab_R (6 directions, 6 conditions)
      saccade  → lab_S (±1, 2 conditions)
    """
    if label_type == "category":
        if cond_mode == "rich":
            return cache["lab_R"][mask].astype(float)
        else:
            return cache["lab_C"][mask].astype(float)
    elif label_type == "saccade":
        return cache["lab_S"][mask].astype(float)
    else:
        raise ValueError(f"Unknown label_type: {label_type}")


def condition_average_firing_rate(
    X_rate: np.ndarray,       # (N_trials, B, U) firing rates
    labels: np.ndarray,       # (N_trials,) condition labels
    time_s: np.ndarray,       # (B,) time axis
    window: Tuple[float, float],
    min_trials: int = MIN_TRIALS_PER_COND,
) -> Optional[np.ndarray]:
    """
    Compute condition-averaged firing rate matrix for a time window.

    Returns:
        D: (U, n_conditions * n_time) or None if insufficient data.
           Conditions are sorted by label value, concatenated over time.
    """
    # Time mask
    mask_t = (time_s >= window[0]) & (time_s <= window[1])
    if not np.any(mask_t):
        return None

    # Valid trials (finite labels)
    valid = np.isfinite(labels)
    unique_conds = np.sort(np.unique(labels[valid]))

    if len(unique_conds) < 2:
        return None

    # Check minimum trials per condition
    for cond in unique_conds:
        if np.sum(labels == cond) < min_trials:
            return None

    n_time = int(mask_t.sum())
    n_units = X_rate.shape[2]
    D_list = []

    for cond in unique_conds:
        trial_idx = (labels == cond)
        # Mean across trials: (n_time, n_units)
        mean_act = np.nanmean(X_rate[trial_idx][:, mask_t, :], axis=0)
        D_list.append(mean_act)

    # Stack: (n_conditions * n_time, U) then transpose to (U, n_conditions * n_time)
    D = np.vstack(D_list).T  # (U, n_cond * n_time)
    return D


def condition_average_balanced(
    X_rate: np.ndarray,            # (N_trials, B, U) firing rates
    primary_labels: np.ndarray,    # (N_trials,) labels to condition-average on
    secondary_labels: np.ndarray,  # (N_trials,) labels to balance over
    time_s: np.ndarray,            # (B,) time axis
    window: Tuple[float, float],
    min_trials: int = MIN_TRIALS_PER_COND,
) -> Optional[np.ndarray]:
    """
    Balanced condition-averaged firing rate matrix for a time window.

    For each primary condition p, this computes a *stratified marginal mean*:
        D[n, p, t] = (1/|S|) * sum_s  mean(X[n, t, k] for k where P=p AND S=s)
    where S is the secondary variable.

    This removes the confound: within each primary condition, the secondary
    variable contributes equally regardless of trial-count imbalance.

    Falls back to standard averaging if any (primary, secondary) cell has
    fewer than `min_trials` trials.

    Returns:
        D: (U, n_primary * n_time) or None if insufficient data.
    """
    mask_t = (time_s >= window[0]) & (time_s <= window[1])
    if not np.any(mask_t):
        return None

    valid = np.isfinite(primary_labels) & np.isfinite(secondary_labels)
    prim_vals = np.sort(np.unique(primary_labels[valid]))
    sec_vals = np.sort(np.unique(secondary_labels[valid]))

    if len(prim_vals) < 2:
        return None

    n_time = int(mask_t.sum())
    n_units = X_rate.shape[2]
    D_list = []

    for p in prim_vals:
        # Accumulate stratified average across secondary levels
        strata_means = []
        for s in sec_vals:
            cell_mask = (primary_labels == p) & (secondary_labels == s)
            n_cell = cell_mask.sum()
            if n_cell < min_trials:
                # Insufficient trials in this cell — fall back to unbalanced
                return condition_average_firing_rate(
                    X_rate, primary_labels, time_s, window, min_trials)
            cell_mean = np.nanmean(
                X_rate[cell_mask][:, mask_t, :], axis=0)  # (n_time, U)
            strata_means.append(cell_mean)

        # Marginal mean across secondary levels (equal weight)
        marginal = np.mean(strata_means, axis=0)  # (n_time, U)
        D_list.append(marginal)

    D = np.vstack(D_list).T  # (U, n_prim * n_time)
    return D


# =============================================================================
# Core AI computation (Elsayed et al. 2016)
# =============================================================================

def normalize_elsayed(
    D_C: np.ndarray,
    D_S: np.ndarray,
    constant: float = NORM_CONSTANT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize each neuron's firing rates by its range across both matrices + constant.

    Elsayed et al. (2016) / Peysakhovich et al. (2024):
      normalized(i, j) = raw(i, j) / (range_i + constant)
    where range_i = max(all values for neuron i) - min(all values for neuron i)
    across both D_C and D_S.

    Returns:
        D_C_norm, D_S_norm, norm_factors (per-neuron denominators)
    """
    N = D_C.shape[0]
    D_C_norm = np.copy(D_C)
    D_S_norm = np.copy(D_S)
    norm_factors = np.empty(N, dtype=np.float64)

    for i in range(N):
        all_vals = np.concatenate([D_C[i, :], D_S[i, :]])
        range_i = np.nanmax(all_vals) - np.nanmin(all_vals)
        denom = range_i + constant
        norm_factors[i] = denom
        D_C_norm[i, :] = D_C[i, :] / denom
        D_S_norm[i, :] = D_S[i, :] / denom

    return D_C_norm, D_S_norm, norm_factors


def compute_pca_subspace(
    D: np.ndarray,
    K: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute top-K PCA subspace of data matrix.

    Args:
        D: (N, d) data matrix (neurons x condition-time samples)
        K: number of PCs to keep

    Returns:
        U_K: (N, K) orthonormal basis
        s_K: (K,) singular values
        var_explained: fraction of total variance explained by top K
    """
    D_centered = D - D.mean(axis=1, keepdims=True)
    U, s, Vh = np.linalg.svd(D_centered, full_matrices=False)
    K = min(K, len(s))
    U_K = U[:, :K]
    s_K = s[:K]
    total_var = np.sum(s ** 2)
    var_explained = float(np.sum(s_K ** 2) / total_var) if total_var > 0 else 0.0
    return U_K, s_K, var_explained


def compute_variance_explained_per_pc(
    D_centered: np.ndarray,
    PCs: np.ndarray,
) -> np.ndarray:
    """
    Compute variance of D captured by each PC.

    Args:
        D_centered: (N, d) mean-centered data
        PCs: (N, K) orthonormal basis vectors

    Returns:
        var_per_pc: (K,) variance captured by each PC as % of total D variance
    """
    total_var = np.sum(D_centered ** 2)
    if total_var <= 0:
        return np.zeros(PCs.shape[1])

    K = PCs.shape[1]
    var_per_pc = np.empty(K)
    for k in range(K):
        proj = PCs[:, k].T @ D_centered  # (d,)
        var_per_pc[k] = np.sum(proj ** 2) / total_var * 100.0
    return var_per_pc


def compute_alignment_index(
    D_C_norm: np.ndarray,
    D_S_norm: np.ndarray,
    K: int = DEFAULT_K,
) -> Dict:
    """
    Compute the Elsayed/Peysakhovich Alignment Index.

    AI = Σ_k VarExpl(D_C onto D_S PC_k) / Σ_k VarExpl(D_C onto D_C PC_k)

    Returns dict with AI, variance curves, PCA info.
    """
    # Mean-center
    D_C_centered = D_C_norm - D_C_norm.mean(axis=1, keepdims=True)
    D_S_centered = D_S_norm - D_S_norm.mean(axis=1, keepdims=True)

    # Limit K
    K = min(K, D_C_norm.shape[0], D_C_norm.shape[1],
            D_S_norm.shape[0], D_S_norm.shape[1])

    # PCA on D_C and D_S
    PCs_C, s_C, varexp_C = compute_pca_subspace(D_C_norm, K)
    PCs_S, s_S, varexp_S = compute_pca_subspace(D_S_norm, K)

    # Variance of D_C captured by its own PCs (Cat→Cat)
    var_DD = compute_variance_explained_per_pc(D_C_centered, PCs_C)

    # Variance of D_C captured by D_S's PCs (Cat→Sacc)
    var_DM = compute_variance_explained_per_pc(D_C_centered, PCs_S)

    # Alignment Index
    sum_DD = np.sum(var_DD)
    sum_DM = np.sum(var_DM)
    AI = float(sum_DM / sum_DD) if sum_DD > 0 else np.nan

    # Cumulative variance curves
    cum_DD = np.cumsum(var_DD)
    cum_DM = np.cumsum(var_DM)

    return {
        "AI": AI,
        "K": K,
        "var_DD": var_DD.tolist(),    # per-PC variance (Cat→Cat)
        "var_DM": var_DM.tolist(),    # per-PC variance (Cat→Sacc)
        "cum_DD": cum_DD.tolist(),    # cumulative (Cat→Cat)
        "cum_DM": cum_DM.tolist(),    # cumulative (Cat→Sacc)
        "sum_DD": float(sum_DD),
        "sum_DM": float(sum_DM),
        "pca_var_C": float(varexp_C),  # top-K fraction for C
        "pca_var_S": float(varexp_S),  # top-K fraction for S
    }


def generate_null_elsayed(
    D_C_norm: np.ndarray,
    D_S_norm: np.ndarray,
    K: int = DEFAULT_K,
    n_null: int = DEFAULT_N_NULL,
    seed: int = DEFAULT_SEED,
    var_threshold: float = 0.99,
) -> Dict:
    """
    ORIGINAL Elsayed et al. (2016) null — both subspaces random.

    WARNING: This null draws TWO random K-dim subspaces and computes their
    variance ratio. Since neither is the real category subspace, the null
    centres at ~1.0 regardless of geometry. Any pair of well-estimated
    subspaces will produce AI << 1 (because the denominator = optimal PCA
    capture >> random), making this test almost always significant.

    Kept for reference / backward compatibility. Use generate_null_fixed_denom
    or generate_null_shuffle for proper hypothesis testing.

    Returns dict with null_AIs, p_value, null statistics.
    """
    N = D_C_norm.shape[0]
    K = min(K, N)

    # Mean-center
    D_C_centered = D_C_norm - D_C_norm.mean(axis=1, keepdims=True)
    D_S_centered = D_S_norm - D_S_norm.mean(axis=1, keepdims=True)

    # Concatenate
    combined = np.hstack([D_C_centered, D_S_centered])  # (N, d_C + d_S)

    # SVD of combined data for covariance structure
    U_cov, s_cov, _ = np.linalg.svd(combined, full_matrices=False)

    # Keep components explaining var_threshold of variance
    cumvar = np.cumsum(s_cov ** 2) / np.sum(s_cov ** 2)
    n_keep = min(int(np.searchsorted(cumvar, var_threshold)) + 1, len(s_cov))
    n_keep = max(n_keep, K + 1)

    # Covariance factor: L = U @ diag(s)
    # LL.T = U diag(s^2) U.T ∝ covariance
    # Random subspace: orth(L @ z) where z ~ N(0, I)
    cov_sqrt = U_cov[:, :n_keep] * s_cov[:n_keep]

    # Generate null
    rng = np.random.default_rng(seed)
    null_AIs = np.empty(n_null)

    total_var_C = np.sum(D_C_centered ** 2)

    for it in range(n_null):
        # Draw two random K-dim subspaces
        z1 = rng.standard_normal((n_keep, K))
        z2 = rng.standard_normal((n_keep, K))

        proj1 = cov_sqrt @ z1  # (N, K)
        proj2 = cov_sqrt @ z2

        sub1 = orth(proj1)
        sub2 = orth(proj2)

        # Ensure we got K columns (orth can reduce rank)
        k1 = sub1.shape[1] if sub1.ndim == 2 else 0
        k2 = sub2.shape[1] if sub2.ndim == 2 else 0
        if k1 < 1 or k2 < 1:
            null_AIs[it] = np.nan
            continue

        # Variance of D_C captured by each subspace
        var_self = 0.0
        for k in range(k1):
            proj = sub1[:, k].T @ D_C_centered
            var_self += np.sum(proj ** 2)

        var_cross = 0.0
        for k in range(k2):
            proj = sub2[:, k].T @ D_C_centered
            var_cross += np.sum(proj ** 2)

        null_AIs[it] = var_cross / var_self if var_self > 0 else np.nan

        if (it + 1) % 1000 == 0:
            print(f"      [{it+1}/{n_null}] null AI mean so far: "
                  f"{np.nanmean(null_AIs[:it+1]):.4f}")

    # Statistics
    valid_null = null_AIs[np.isfinite(null_AIs)]
    null_mean = float(np.nanmean(valid_null))
    null_std = float(np.nanstd(valid_null))
    null_ci_lo = float(np.nanpercentile(valid_null, 2.5))
    null_ci_hi = float(np.nanpercentile(valid_null, 97.5))

    return {
        "null_AIs": null_AIs.tolist(),
        "null_mean": null_mean,
        "null_std": null_std,
        "null_ci_lo": null_ci_lo,
        "null_ci_hi": null_ci_hi,
        "n_valid_null": int(len(valid_null)),
        "manifold_dim": n_keep,
    }


def generate_null_fixed_denom(
    D_C_norm: np.ndarray,
    D_S_norm: np.ndarray,
    K: int = DEFAULT_K,
    n_null: int = DEFAULT_N_NULL,
    seed: int = DEFAULT_SEED,
    var_threshold: float = 0.99,
) -> Dict:
    """
    Fixed-denominator null — geometry-constrained, proper test.

    Keeps real PCs_C in the denominator (same as observed AI) and replaces
    only the saccade PCs with random K-dim subspaces from the covariance-
    matched manifold.

        Observed:  AI = var(D_C → PCs_S)     / var(D_C → PCs_C)
        Null:      AI = var(D_C → random_sub) / var(D_C → PCs_C)

    This is the K-dimensional analog of the cosine covariance null. It asks:
    "Does the saccade subspace capture more or less D_C variance than a
    random manifold subspace, relative to the optimal (category) capture?"

    Interpretation:
      AI_obs < null  →  saccade subspace captures LESS D_C variance than
                        random  →  more orthogonal than geometry predicts
      AI_obs > null  →  saccade subspace captures MORE D_C variance than
                        random  →  more aligned than geometry predicts
      AI_obs ≈ null  →  no special relationship beyond geometry
    """
    N = D_C_norm.shape[0]
    K = min(K, N)

    # Mean-center
    D_C_centered = D_C_norm - D_C_norm.mean(axis=1, keepdims=True)
    D_S_centered = D_S_norm - D_S_norm.mean(axis=1, keepdims=True)

    # Compute REAL PCs_C — denominator is FIXED
    PCs_C, _, _ = compute_pca_subspace(D_C_norm, K)
    var_DD = compute_variance_explained_per_pc(D_C_centered, PCs_C)
    sum_DD = float(np.sum(var_DD))  # Fixed denominator (% units)
    total_var_C = np.sum(D_C_centered ** 2)

    # Build manifold from combined data (same as Elsayed)
    combined = np.hstack([D_C_centered, D_S_centered])
    U_cov, s_cov, _ = np.linalg.svd(combined, full_matrices=False)
    cumvar = np.cumsum(s_cov ** 2) / np.sum(s_cov ** 2)
    n_keep = min(int(np.searchsorted(cumvar, var_threshold)) + 1, len(s_cov))
    n_keep = max(n_keep, K + 1)
    cov_sqrt = U_cov[:, :n_keep] * s_cov[:n_keep]

    # Generate null
    rng = np.random.default_rng(seed)
    null_AIs = np.empty(n_null)

    for it in range(n_null):
        # Random K-dim subspace from manifold
        z = rng.standard_normal((n_keep, K))
        proj = cov_sqrt @ z  # (N, K)
        sub_rand = orth(proj)
        k_rand = sub_rand.shape[1] if sub_rand.ndim == 2 else 0
        if k_rand < 1:
            null_AIs[it] = np.nan
            continue

        # Variance of D_C captured by random subspace (% units)
        var_cross = 0.0
        for k in range(k_rand):
            p = sub_rand[:, k].T @ D_C_centered
            var_cross += np.sum(p ** 2) / total_var_C * 100.0

        # AI with fixed denominator
        null_AIs[it] = var_cross / sum_DD if sum_DD > 0 else np.nan

        if (it + 1) % 1000 == 0:
            print(f"      [{it+1}/{n_null}] null AI mean so far: "
                  f"{np.nanmean(null_AIs[:it+1]):.4f}")

    valid_null = null_AIs[np.isfinite(null_AIs)]
    null_mean = float(np.nanmean(valid_null))
    null_std = float(np.nanstd(valid_null))
    null_ci_lo = float(np.nanpercentile(valid_null, 2.5))
    null_ci_hi = float(np.nanpercentile(valid_null, 97.5))

    return {
        "null_AIs": null_AIs.tolist(),
        "null_mean": null_mean,
        "null_std": null_std,
        "null_ci_lo": null_ci_lo,
        "null_ci_hi": null_ci_hi,
        "n_valid_null": int(len(valid_null)),
        "manifold_dim": n_keep,
    }


def permute_S_within_strata(
    C_labels: np.ndarray,
    R_labels: np.ndarray,
    S_labels: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Shuffle S labels within each (sign(C), R) stratum.

    Preserves the category-direction structure while breaking
    the true neural→saccade mapping.
    """
    S_shuf = S_labels.copy()
    C_sign = np.sign(C_labels)
    C_vals = np.unique(C_sign[np.isfinite(C_sign)])
    R_vals = np.unique(R_labels[np.isfinite(R_labels)])

    for c_val in C_vals:
        for r_val in R_vals:
            mask = (C_sign == c_val) & (R_labels == r_val) & np.isfinite(S_labels)
            n_in = mask.sum()
            if n_in > 1:
                S_shuf[mask] = rng.permutation(S_labels[mask])

    return S_shuf


def generate_null_shuffle(
    session_data_list: List[Dict],
    case_def: Dict,
    cond_mode: str,
    D_C_norm: np.ndarray,
    PCs_C: np.ndarray,
    sum_DD: float,
    norm_factors: np.ndarray,
    K: int = DEFAULT_K,
    n_null: int = DEFAULT_N_NULL,
    seed: int = DEFAULT_SEED,
) -> Dict:
    """
    Shuffle null — label-specific test for AI.

    For each permutation:
      1. For each session: shuffle S labels within (C, R) strata
      2. Re-compute condition-averaged D_S with shuffled labels
      3. Pool across sessions
      4. Normalize with SAME per-neuron factors as original
      5. PCA on shuffled D_S → PCs_S_shuf
      6. AI_null = var(D_C → PCs_S_shuf) / var(D_C → PCs_C)  [fixed denom]

    This is the K-dimensional analog of the cosine shuffle+retrain null. It
    asks: "Is the AI due to the specific saccade label mapping, or would any
    labelling give similar results?"

    Interpretation:
      AI_obs > null  →  true S labels produce MORE alignment than shuffled
                        →  saccade coding is specifically aligned with category
      AI_obs < null  →  true S labels produce LESS alignment than shuffled
                        →  saccade coding is specifically orthogonal to category
      AI_obs ≈ null  →  alignment is not label-specific
    """
    D_C_centered = D_C_norm - D_C_norm.mean(axis=1, keepdims=True)
    total_var_C = np.sum(D_C_centered ** 2)
    N_total = D_C_norm.shape[0]

    S_win = case_def["S_win"]
    S_label_type = case_def["S_label"]

    # Figure out the expected column count for D_S from the first session
    expected_S_cols = None
    for sd in session_data_list:
        d_test = condition_average_firing_rate(
            sd["X_S"], sd["S_labels"], sd["time_S"], S_win)
        if d_test is not None:
            expected_S_cols = d_test.shape[1]
            break
    if expected_S_cols is None:
        return {"null_AIs": [], "null_mean": np.nan, "null_std": np.nan,
                "null_ci_lo": np.nan, "null_ci_hi": np.nan,
                "n_valid_null": 0, "manifold_dim": 0}

    rng = np.random.default_rng(seed)
    null_AIs = np.empty(n_null)

    for it in range(n_null):
        D_S_parts = []
        for sd in session_data_list:
            # Shuffle S labels within (C, R) strata
            S_shuf = permute_S_within_strata(
                sd["C_labels_S"], sd["R_labels_S"], sd["S_labels"], rng)

            # Re-compute condition average with shuffled labels
            d_S_shuf = condition_average_firing_rate(
                sd["X_S"], S_shuf, sd["time_S"], S_win)

            if d_S_shuf is None or d_S_shuf.shape[1] != expected_S_cols:
                # Session fails with this shuffle — skip (rare)
                D_S_parts.append(np.zeros((sd["n_units"], expected_S_cols)))
                continue
            D_S_parts.append(d_S_shuf)

        if not D_S_parts:
            null_AIs[it] = np.nan
            continue

        D_S_shuf = np.vstack(D_S_parts)  # (N_total, d_S)

        # Apply SAME normalization factors
        D_S_shuf_norm = D_S_shuf / norm_factors[:, None]

        # PCA on shuffled D_S
        K_use = min(K, D_S_shuf_norm.shape[0], D_S_shuf_norm.shape[1])
        PCs_S_shuf, _, _ = compute_pca_subspace(D_S_shuf_norm, K_use)

        # Project D_C onto shuffled PCs_S
        var_cross = 0.0
        for k in range(PCs_S_shuf.shape[1]):
            p = PCs_S_shuf[:, k].T @ D_C_centered
            var_cross += np.sum(p ** 2) / total_var_C * 100.0

        null_AIs[it] = var_cross / sum_DD if sum_DD > 0 else np.nan

        if (it + 1) % 200 == 0:
            print(f"      [{it+1}/{n_null}] null AI mean so far: "
                  f"{np.nanmean(null_AIs[:it+1]):.4f}")

    valid_null = null_AIs[np.isfinite(null_AIs)]
    null_mean = float(np.nanmean(valid_null)) if len(valid_null) > 0 else np.nan
    null_std = float(np.nanstd(valid_null)) if len(valid_null) > 0 else np.nan
    null_ci_lo = float(np.nanpercentile(valid_null, 2.5)) if len(valid_null) > 0 else np.nan
    null_ci_hi = float(np.nanpercentile(valid_null, 97.5)) if len(valid_null) > 0 else np.nan

    return {
        "null_AIs": null_AIs.tolist(),
        "null_mean": null_mean,
        "null_std": null_std,
        "null_ci_lo": null_ci_lo,
        "null_ci_hi": null_ci_hi,
        "n_valid_null": int(len(valid_null)),
        "manifold_dim": 0,  # not applicable for shuffle
    }


# =============================================================================
# Pooling across sessions
# =============================================================================

def load_and_preprocess_cache(
    out_root: Path,
    align: str,
    sid: str,
    area: str,
) -> Optional[Dict]:
    """Load cache and apply sliding window."""
    cache_path = out_root / align / sid / "caches" / f"area_{area}.npz"
    if not cache_path.exists():
        return None

    cache = load_npz(cache_path)

    # Determine native bin size and sliding window params
    if align == "sacc":
        sw_bins = int(SW_WINDOW_MS / NATIVE_BIN_MS_SACC)
        sw_step = int(SW_STEP_MS / NATIVE_BIN_MS_SACC)
        native_bin_s = NATIVE_BIN_MS_SACC / 1000.0
    else:  # stim
        sw_bins = int(SW_WINDOW_MS / NATIVE_BIN_MS_STIM)
        sw_step = int(SW_STEP_MS / NATIVE_BIN_MS_STIM)
        native_bin_s = NATIVE_BIN_MS_STIM / 1000.0

    # Apply sliding window (modifies cache in place)
    cache, _ = sliding_window_cache_data(cache, sw_bins, sw_step)

    # Convert raw X to firing rate (spikes/s)
    if "X" in cache:
        cache["X_rate"] = cache["X"].astype(np.float64) / native_bin_s
    else:
        # Fallback: use Z-scored data (less ideal but workable)
        warnings.warn(f"No raw X in cache for {sid}/{align}/{area}, using Z")
        cache["X_rate"] = cache["Z"].astype(np.float64)

    return cache


def build_pooled_matrices(
    case_def: Dict,
    filter_mode: str,
    cond_mode: str,
    pt_min_ms: float = 300.0,
    collect_session_data: bool = False,
    monkey_filter: Optional[str] = None,
    balance: str = "none",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict, List[Dict]]:
    """
    Build pooled condition-averaged matrices D_C and D_S for one case.

    Iterates over all sessions, extracts condition-averaged activity,
    and stacks neurons vertically.

    Args:
        collect_session_data: if True, also return per-session raw data
            needed for the shuffle null (X_S, labels, time).
        monkey_filter: if "M" or "S", include only that monkey's sessions.
        balance: trial-balancing mode for condition averaging:
            "none"     – raw np.nanmean per condition (default)
            "saccade"  – D_S balanced over C; D_C unbalanced
            "stimulus" – D_C balanced over S; D_S unbalanced
            "joint"    – both D_C and D_S balanced

    Returns:
        D_C: (N_total, n_cond_C * n_time) or None
        D_S: (N_total, n_cond_S * n_time) or None
        info: dict with session counts, neuron counts, etc.
        session_data: list of per-session dicts (empty if collect_session_data=False)
    """
    out_root = PROJECT / ("out" if filter_mode == "correctonly" else "out_nofilter")

    # Discover sessions
    sacc_dir = out_root / "sacc"
    if not sacc_dir.exists():
        return None, None, {}

    sids = sorted([d.name for d in sacc_dir.iterdir()
                   if d.is_dir() and d.name.isdigit()])

    C_align = case_def["C_align"]
    S_align = case_def["S_align"]
    C_win = case_def["C_win"]
    S_win = case_def["S_win"]
    C_ori = case_def["C_ori"]
    S_ori = case_def["S_ori"]
    C_label_type = case_def["C_label"]
    S_label_type = case_def["S_label"]

    D_C_parts = []
    D_S_parts = []
    session_info = []
    session_data = []  # per-session data for shuffle null
    total_neurons = 0

    # Determine which sides need balanced averaging
    balance_C = balance in ("stimulus", "joint")
    balance_S = balance in ("saccade", "joint")

    for sid in sids:
        # Monkey filter
        if monkey_filter and get_monkey(sid) != monkey_filter:
            continue

        area = get_fef_area(sid)

        # Load C-side cache
        cache_C = load_and_preprocess_cache(out_root, C_align, sid, area)
        if cache_C is None:
            continue

        # Load S-side cache (may be same as C for same-alignment)
        if S_align == C_align and S_ori == C_ori:
            cache_S = cache_C
        else:
            cache_S = load_and_preprocess_cache(out_root, S_align, sid, area)
            if cache_S is None:
                continue

        # Check unit count match for cross-alignment
        n_units_C = cache_C["X_rate"].shape[2]
        n_units_S = cache_S["X_rate"].shape[2]
        if n_units_C != n_units_S:
            print(f"    [skip] {sid}: unit count mismatch "
                  f"C={n_units_C} S={n_units_S}")
            continue

        # Trial masks
        mask_C = trial_mask(cache_C, C_ori, pt_min_ms)
        mask_S = trial_mask(cache_S, S_ori, pt_min_ms)

        if mask_C.sum() < 20 or mask_S.sum() < 20:
            continue

        # Get condition labels
        labels_C = get_condition_labels(
            cache_C, C_label_type, cond_mode, mask_C)
        labels_S = get_condition_labels(
            cache_S, S_label_type, cond_mode, mask_S)

        # Condition-averaged firing rates  (with optional balancing)
        X_C = cache_C["X_rate"][mask_C]
        time_C = cache_C["time"].astype(float)

        X_S = cache_S["X_rate"][mask_S]
        time_S = cache_S["time"].astype(float)

        # For balancing D_C we need the saccade labels from C-side cache
        # For balancing D_S we need the category labels from S-side cache
        if balance_C:
            sec_C = cache_C["lab_S"][mask_C].astype(float)
            d_C = condition_average_balanced(
                X_C, labels_C, sec_C, time_C, C_win)
        else:
            d_C = condition_average_firing_rate(
                X_C, labels_C, time_C, C_win)

        if balance_S:
            sec_S = cache_S["lab_C"][mask_S].astype(float)
            d_S = condition_average_balanced(
                X_S, labels_S, sec_S, time_S, S_win)
        else:
            d_S = condition_average_firing_rate(
                X_S, labels_S, time_S, S_win)

        if d_C is None or d_S is None:
            continue

        # Verify column count consistency (all sessions must match)
        if D_C_parts and d_C.shape[1] != D_C_parts[0].shape[1]:
            print(f"    [skip] {sid}: D_C column mismatch "
                  f"{d_C.shape[1]} vs {D_C_parts[0].shape[1]}")
            continue
        if D_S_parts and d_S.shape[1] != D_S_parts[0].shape[1]:
            print(f"    [skip] {sid}: D_S column mismatch "
                  f"{d_S.shape[1]} vs {D_S_parts[0].shape[1]}")
            continue

        D_C_parts.append(d_C)
        D_S_parts.append(d_S)

        n_u = d_C.shape[0]
        total_neurons += n_u
        session_info.append({
            "sid": sid, "monkey": get_monkey(sid), "area": area,
            "n_units": n_u,
            "n_trials_C": int(mask_C.sum()),
            "n_trials_S": int(mask_S.sum()),
        })

        # Collect per-session data for shuffle null
        if collect_session_data:
            # Get C and R labels from the S-side cache for stratified shuffling
            C_lab_S = cache_S.get("lab_C", np.full(cache_S["Z"].shape[0], np.nan))[mask_S].astype(float)
            R_lab_S = cache_S.get("lab_R", np.full(cache_S["Z"].shape[0], np.nan))[mask_S].astype(float)
            session_data.append({
                "sid": sid,
                "n_units": n_u,
                "X_S": X_S,          # (N_trials_S, B, U) raw firing rates
                "S_labels": labels_S, # (N_trials_S,) saccade labels
                "C_labels_S": C_lab_S, # (N_trials_S,) category labels from S cache
                "R_labels_S": R_lab_S, # (N_trials_S,) direction labels from S cache
                "time_S": time_S,      # (B,) time axis
            })

    if not D_C_parts:
        return None, None, {"n_sessions": 0, "n_neurons": 0}, []

    # Stack across sessions
    D_C = np.vstack(D_C_parts)  # (N_total, n_cond_C * n_time)
    D_S = np.vstack(D_S_parts)  # (N_total, n_cond_S * n_time)

    info = {
        "n_sessions": len(session_info),
        "n_neurons": int(D_C.shape[0]),
        "D_C_shape": list(D_C.shape),
        "D_S_shape": list(D_S.shape),
        "sessions": session_info,
        "n_monkey_M": sum(1 for s in session_info if s["monkey"] == "M"),
        "n_monkey_S": sum(1 for s in session_info if s["monkey"] == "S"),
        "n_neurons_M": sum(s["n_units"] for s in session_info if s["monkey"] == "M"),
        "n_neurons_S": sum(s["n_units"] for s in session_info if s["monkey"] == "S"),
    }

    print(f"    Pooled: {info['n_neurons']} neurons from {info['n_sessions']} sessions")
    print(f"            Monkey M: {info['n_neurons_M']} neurons, "
          f"Monkey S: {info['n_neurons_S']} neurons")
    print(f"            D_C: {D_C.shape}, D_S: {D_S.shape}")

    return D_C, D_S, info, session_data


# =============================================================================
# Figure generation
# =============================================================================

def plot_variance_curves(results: Dict, out_dir: Path, filter_tag: str,
                         cond_mode: str, bal_suffix: str = "nobal"):
    """
    Plot variance explained curves (Peysakhovich Fig 3d analog).

    One subplot per case showing Cat→Cat (dashed) vs Cat→Sacc (solid).
    """
    cases_dict = build_cases(
        results[next(iter(results))].get("pt_min_ms", 300.0))
    n_cases = len([k for k in CASE_ORDER if k in results])
    if n_cases == 0:
        return

    fig, axes = plt.subplots(1, n_cases, figsize=(4 * n_cases, 4),
                             squeeze=False)
    axes = axes[0]

    idx = 0
    for case_key in CASE_ORDER:
        if case_key not in results:
            continue
        r = results[case_key]
        ax = axes[idx]

        cum_DD = np.array(r["cum_DD"])
        cum_DM = np.array(r["cum_DM"])
        K = len(cum_DD)
        x = np.arange(1, K + 1)

        color = CASE_COLORS.get(case_key, "gray")

        ax.plot(x, cum_DD, "--", color="darkgreen", linewidth=2,
                label="Cat→Cat (own PCs)")
        ax.plot(x, cum_DM, "-", color=color, linewidth=2,
                label="Cat→Sacc (cross PCs)")

        ax.set_xlabel("# PCs")
        if idx == 0:
            ax.set_ylabel("Cumulative % var of D_C")
        ax.set_title(cases_dict.get(case_key, {}).get("label", case_key),
                     fontsize=11)
        ax.set_xlim(0.5, K + 0.5)
        ax.set_ylim(0, max(cum_DD[-1], cum_DM[-1]) * 1.15)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(True, alpha=0.3)

        # Annotate AI
        AI = r["AI"]
        ax.text(0.95, 0.05, f"AI={AI:.3f}", transform=ax.transAxes,
                fontsize=9, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat",
                          alpha=0.8))

        idx += 1

    pt_ms = results[next(iter(results))].get("pt_min_ms", 300)
    monkey_tag = results[next(iter(results))].get("monkey", "")
    cond_label = "Rich (R dirs)" if cond_mode == "rich" else "Simple (C±1)"
    filter_label = ("Correct Only" if filter_tag == "correctonly"
                    else "All Trials")
    bal_label = {"nobal": "No Bal", "sbal": "Sacc Bal",
                 "cbal": "Stim Bal", "jbal": "Joint Bal"}.get(
                     bal_suffix, bal_suffix)
    fig.suptitle(
        f"Variance Explained — PT>{int(pt_ms)} Monkey {monkey_tag} "
        f"({filter_label}, {cond_label}, {bal_label})",
        fontsize=13, fontweight="bold")
    plt.tight_layout()

    fname = f"ai_variance_curves_{filter_tag}_{cond_mode}_{bal_suffix}"
    fig.savefig(out_dir / f"{fname}.pdf", dpi=150, bbox_inches="tight")
    fig.savefig(out_dir / f"{fname}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {fname}.pdf + .png")


def _plot_single_ai_barplot(ax, cases_with_data: list, results: Dict,
                            null_prefix: str, title_suffix: str):
    """
    Plot one AI barplot panel.

    Parameters
    ----------
    null_prefix : str
        "" for geometry/manifold null (keys: null_mean, null_ci_lo, …),
        "shuffle_" for label-shuffle null (keys: shuffle_null_mean, …).
    title_suffix : str
        Extra text appended to the title line (e.g. "Manifold Null" or
        "Label-Shuffle Null").
    """
    x_pos = np.arange(len(cases_with_data))

    for i, case_key in enumerate(cases_with_data):
        r = results[case_key]
        AI = r["AI"]
        ci_lo = r.get(f"{null_prefix}null_ci_lo")
        ci_hi = r.get(f"{null_prefix}null_ci_hi")
        n_mean = r.get(f"{null_prefix}null_mean")
        color = CASE_COLORS.get(case_key, "gray")

        if ci_lo is None or ci_hi is None or n_mean is None:
            # No data for this null type — skip marker-only
            ax.plot(i, AI, "o", color=color, markersize=10, zorder=5,
                    markeredgecolor="black", markeredgewidth=0.8)
            ax.text(i, AI + 0.02, "n/a", ha="center", fontsize=8,
                    color="gray")
            continue

        # Decide which p-value to show.
        # For shuffle null: use two-tailed — show the smaller of p_orth
        # and p_align, and annotate direction with arrows.
        if null_prefix == "shuffle_":
            p_orth = r.get("shuffle_p_orth", 1.0)
            p_align = r.get("shuffle_p_align", 1.0)
            p_val = min(p_orth, p_align)
            direction = "orth" if p_orth <= p_align else "align"
        else:
            p_val = r.get("p_value", r.get("p_orth", 1.0))
            direction = "orth"

        # Null CI (gray bar)
        ax.bar(i, ci_hi - ci_lo, bottom=ci_lo,
               color="lightgray", edgecolor="gray", width=0.6, alpha=0.7)
        # Null mean (thin line)
        ax.hlines(n_mean, i - 0.3, i + 0.3, colors="gray",
                  linewidth=1.5, zorder=3)
        # Observed AI (colored marker)
        ax.plot(i, AI, "o", color=color, markersize=10, zorder=5,
                markeredgecolor="black", markeredgewidth=0.8)

        # Significance stars + direction arrow for shuffle null
        stars = ""
        if p_val < 0.001:
            stars = "***"
        elif p_val < 0.01:
            stars = "**"
        elif p_val < 0.05:
            stars = "*"

        if stars:
            if null_prefix == "shuffle_":
                arrow = "\u2193" if direction == "orth" else "\u2191"
                label = f"{stars}{arrow}"
            else:
                label = stars
            ax.text(i, AI + 0.02, label, ha="center", fontsize=10,
                    fontweight="bold")

    # Separator between same and cross cases
    cross_start = sum(1 for k in cases_with_data[:3]
                      if k in cases_with_data)
    if 0 < cross_start < len(cases_with_data):
        ax.axvline(cross_start - 0.5, color="black", linestyle=":",
                   alpha=0.3)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([CASES[k]["label"] for k in cases_with_data],
                       fontsize=10)
    ax.set_ylabel("Alignment Index", fontsize=12)
    ax.set_xlabel("Case", fontsize=12)
    ax.grid(True, axis="y", alpha=0.3)

    return ax


def plot_ai_barplot(results: Dict, out_dir: Path, filter_tag: str,
                    cond_mode: str, bal_suffix: str = "nobal"):
    """
    Plot AI bar charts — one figure for manifold null, one for shuffle null.

    For each case: observed AI (colored marker) + null 95% CI (gray bar).
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    cases_with_data = [k for k in CASE_ORDER if k in results]
    if not cases_with_data:
        return

    pt_ms = results[next(iter(results))].get("pt_min_ms", 300)
    monkey_tag = results[next(iter(results))].get("monkey", "")
    cond_label = "Rich (R dirs)" if cond_mode == "rich" else "Simple (C±1)"
    filter_label = ("Correct Only" if filter_tag == "correctonly"
                    else "All Trials")
    bal_label = {"nobal": "No Bal", "sbal": "Sacc Bal",
                 "cbal": "Stim Bal", "jbal": "Joint Bal"}.get(
                     bal_suffix, bal_suffix)

    # Check whether shuffle null data exists for at least one case
    has_shuffle = any(
        results[k].get("shuffle_null_mean") is not None
        for k in cases_with_data
    )

    # ------------------------------------------------------------------
    # Figure 1: Manifold (geometry / covariance) null
    # ------------------------------------------------------------------
    fig1, ax1 = plt.subplots(
        figsize=(max(8, len(cases_with_data) * 1.5), 5))
    _plot_single_ai_barplot(ax1, cases_with_data, results,
                            null_prefix="", title_suffix="Manifold Null")
    ax1.set_ylim(0, 1.0)
    ax1.set_title(
        f"AI — PT>{int(pt_ms)} Monkey {monkey_tag} "
        f"({filter_label}, {cond_label}, {bal_label})\n"
        f"Manifold Null  |  Colored = observed, Gray = null 95% CI",
        fontsize=12, fontweight="bold")
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=8, markeredgecolor="k", label="Observed AI"),
        Patch(facecolor="lightgray", edgecolor="gray",
              label="Manifold null 95% CI"),
    ], loc="upper right", fontsize=9)
    plt.tight_layout()
    fname1 = f"ai_barplot_{filter_tag}_{cond_mode}_{bal_suffix}_manifold"
    fig1.savefig(out_dir / f"{fname1}.pdf", dpi=150, bbox_inches="tight")
    fig1.savefig(out_dir / f"{fname1}.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)
    print(f"  [saved] {fname1}.pdf + .png")

    # ------------------------------------------------------------------
    # Figure 2: Label-shuffle null  (only if data exists)
    # ------------------------------------------------------------------
    if has_shuffle:
        fig2, ax2 = plt.subplots(
            figsize=(max(8, len(cases_with_data) * 1.5), 5))
        _plot_single_ai_barplot(ax2, cases_with_data, results,
                                null_prefix="shuffle_",
                                title_suffix="Label-Shuffle Null")
        # Use a tighter y-range so we can see the shuffle CI detail
        all_ai = [results[k]["AI"] for k in cases_with_data]
        all_shi = [results[k].get("shuffle_null_ci_hi", 0)
                   for k in cases_with_data]
        y_max = max(max(all_ai), max(all_shi)) * 1.25
        ax2.set_ylim(0, max(y_max, 0.3))
        ax2.set_title(
            f"AI — PT>{int(pt_ms)} Monkey {monkey_tag} "
            f"({filter_label}, {cond_label}, {bal_label})\n"
            f"Label-Shuffle Null  |  "
            f"\u2191=sig aligned, \u2193=sig orthogonal vs shuffled",
            fontsize=12, fontweight="bold")
        ax2.legend(handles=[
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="gray", markersize=8,
                   markeredgecolor="k", label="Observed AI"),
            Patch(facecolor="lightgray", edgecolor="gray",
                  label="Shuffle null 95% CI"),
        ], loc="upper right", fontsize=9)
        plt.tight_layout()
        fname2 = f"ai_barplot_{filter_tag}_{cond_mode}_{bal_suffix}_shuffle"
        fig2.savefig(out_dir / f"{fname2}.pdf", dpi=150,
                     bbox_inches="tight")
        fig2.savefig(out_dir / f"{fname2}.png", dpi=150,
                     bbox_inches="tight")
        plt.close(fig2)
        print(f"  [saved] {fname2}.pdf + .png")
    else:
        print(f"  [skip] No shuffle null data — skipping shuffle barplot")


# =============================================================================
# Save results
# =============================================================================

def save_result(result: Dict, out_dir: Path, case_key: str,
                filter_tag: str, cond_mode: str,
                bal_suffix: str = "nobal"):
    """Save per-case result as JSON and NPZ."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"AI_{case_key}_{filter_tag}_{cond_mode}_{bal_suffix}"

    # JSON (without large arrays)
    json_result = {k: v for k, v in result.items() if k != "null_AIs"}
    with open(out_dir / f"{prefix}.json", "w") as f:
        json.dump(json_result, f, indent=2, default=str)

    # NPZ (with null distribution)
    npz_data = {}
    for k, v in result.items():
        if isinstance(v, (list, np.ndarray)):
            npz_data[k] = np.asarray(v)
    np.savez_compressed(out_dir / f"{prefix}.npz", **npz_data)

    print(f"  [saved] {prefix}.json + .npz")


# =============================================================================
# Main
# =============================================================================

def _run_null_and_pvalue(null_method_name, null_func, ai_result, label):
    """Helper: run a null, compute p-values, print summary."""
    null_result = null_func()
    null_AIs = np.array(null_result.get("null_AIs", []))
    valid_null = null_AIs[np.isfinite(null_AIs)]

    if len(valid_null) == 0:
        p_orth = np.nan
        p_align = np.nan
    else:
        # Two-tailed: both directions are meaningful
        p_orth = float((1 + np.sum(valid_null <= ai_result["AI"])) /
                       (1 + len(valid_null)))
        p_align = float((1 + np.sum(valid_null >= ai_result["AI"])) /
                        (1 + len(valid_null)))

    delta = ai_result["AI"] - null_result.get("null_mean", np.nan)

    print(f"    [{label}] Null mean: {null_result.get('null_mean', float('nan')):.4f} "
          f"± {null_result.get('null_std', float('nan')):.4f}")
    print(f"    [{label}] Null 95% CI: [{null_result.get('null_ci_lo', float('nan')):.4f}, "
          f"{null_result.get('null_ci_hi', float('nan')):.4f}]")
    print(f"    [{label}] Δ(AI - null_mean) = {delta:.4f}")
    print(f"    [{label}] p(more orthogonal) = {p_orth:.4f}, "
          f"p(more aligned) = {p_align:.4f}")

    if p_orth < 0.05:
        print(f"    [{label}] ** More orthogonal than {label} null")
    elif p_align < 0.05:
        print(f"    [{label}] ** More aligned than {label} null")
    else:
        print(f"    [{label}]    Not significant against {label} null")

    null_result["p_orth"] = p_orth
    null_result["p_align"] = p_align
    null_result["delta"] = delta
    null_result["null_method"] = null_method_name
    return null_result


def main():
    parser = argparse.ArgumentParser(
        description="Pooled Alignment Index (AI) — revised nulls",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Null methods:
  fixed_denom  - Geometry-constrained: keep real PCs_C, randomize PCs_S
                 (K-dim analog of cosine covariance null)
  shuffle      - Label-specific: shuffle S labels, rebuild D_S, re-PCA
                 (K-dim analog of cosine shuffle+retrain null)
  both         - Run fixed_denom AND shuffle (recommended, default)
  elsayed      - Original Elsayed et al. (2016) null (both subspaces random;
                 kept for reference, NOT recommended for hypothesis testing)
""",
    )
    parser.add_argument("--filter", choices=["correctonly", "alltrials"],
                        default="correctonly",
                        help="Trial filter mode")
    parser.add_argument("--cond_mode", choices=["simple", "rich", "both"],
                        default="both",
                        help="Condition mode: simple (C±1/S±1), "
                             "rich (R dirs/S±1), or both")
    parser.add_argument("--null_method",
                        choices=["fixed_denom", "shuffle", "both", "elsayed"],
                        default="both",
                        help="Null distribution method (default: both)")
    parser.add_argument("--K", type=int, default=DEFAULT_K,
                        help=f"Number of PCs (default {DEFAULT_K})")
    parser.add_argument("--n_null", type=int, default=DEFAULT_N_NULL,
                        help=f"Null distribution iterations (default {DEFAULT_N_NULL})")
    parser.add_argument("--n_null_shuffle", type=int, default=1000,
                        help="Null iterations for shuffle null (default 1000, "
                             "slower than fixed_denom)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed")
    parser.add_argument("--pt_min_ms", type=float, default=300.0,
                        help="Minimum processing time in ms")
    parser.add_argument("--monkey", choices=["M", "S", "both"],
                        default="both",
                        help="Monkey filter: M, S, or both (default: both)")
    parser.add_argument("--balance",
                        choices=["none", "saccade", "stimulus", "joint"],
                        default="none",
                        help="Trial balancing mode for condition averaging "
                             "(default: none)")
    parser.add_argument("--cases", nargs="+", default=None,
                        help="Specific cases to run (e.g., case_i case_iv). "
                             "Default: all 7 cases")
    parser.add_argument("--out_dir", default=None,
                        help="Output base directory (default: "
                             "out/axis_alignment_pt{X}_summary/)")
    parser.add_argument("--skip_figures", action="store_true",
                        help="Skip figure generation (for parallel runs)")
    parser.add_argument("--figures_only", action="store_true",
                        help="Load saved JSONs and regenerate figures only")
    args = parser.parse_args()

    # Build cases with PT-scaled windows
    pt_tag = f"pt{int(args.pt_min_ms)}"
    cases_dict = build_cases(args.pt_min_ms)
    win_stim, win_sacc = make_windows(args.pt_min_ms)

    # Determine output directory (monkey-aware)
    monkey_list = ["M", "S"] if args.monkey == "both" else [args.monkey]
    bal_suffix = {"none": "nobal", "saccade": "sbal",
                  "stimulus": "cbal", "joint": "jbal"}[args.balance]

    if args.out_dir:
        base_out = Path(args.out_dir)
    else:
        base_out = (PROJECT / "out"
                    / f"axis_alignment_{pt_tag}_summary")

    cases_to_run = args.cases if args.cases else CASE_ORDER
    cond_modes = ["simple", "rich"] if args.cond_mode == "both" else [args.cond_mode]

    # --- Figures-only mode: load saved JSONs and plot ---
    if args.figures_only:
        print("=" * 70)
        print("FIGURES ONLY — loading saved JSON results")
        print("=" * 70)
        for monkey in monkey_list:
            out_dir = base_out / f"monkey_{monkey}" / "alignment_index"
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n  Monkey {monkey} → {out_dir}")
            for cond_mode in cond_modes:
                all_results = {}
                for case_key in cases_to_run:
                    jpath = (out_dir
                             / f"AI_{case_key}_{args.filter}_{cond_mode}"
                               f"_{bal_suffix}.json")
                    if jpath.exists():
                        with open(jpath) as f:
                            all_results[case_key] = json.load(f)
                        print(f"  [loaded] {jpath.name}")
                if all_results:
                    print(f"  Generating figures for {args.filter}/{cond_mode} "
                          f"({len(all_results)} cases)...")
                    plot_variance_curves(all_results, out_dir,
                                         args.filter, cond_mode,
                                         bal_suffix=bal_suffix)
                    plot_ai_barplot(all_results, out_dir, args.filter,
                                   cond_mode, bal_suffix=bal_suffix)
        print("[done]")
        return

    # Determine which nulls to run
    run_fixed = args.null_method in ("fixed_denom", "both")
    run_shuffle = args.null_method in ("shuffle", "both")
    run_elsayed = args.null_method == "elsayed"
    need_session_data = run_shuffle

    print("=" * 70)
    print("POOLED ALIGNMENT INDEX (AI) — revised null distributions")
    print("=" * 70)
    print(f"  Filter: {args.filter}")
    print(f"  Cond modes: {cond_modes}")
    print(f"  Null method: {args.null_method}")
    if run_fixed:
        print(f"    → fixed_denom: {args.n_null} iterations")
    if run_shuffle:
        print(f"    → shuffle: {args.n_null_shuffle} iterations")
    if run_elsayed:
        print(f"    → elsayed (original): {args.n_null} iterations")
    print(f"  K (PCs): {args.K}")
    print(f"  PT min: {args.pt_min_ms} ms")
    print(f"  Monkey: {args.monkey}")
    print(f"  Balance: {args.balance} ({bal_suffix})")
    print(f"  Cases: {cases_to_run}")
    print(f"  Stim window: {win_stim}")
    print(f"  Sacc window: {win_sacc}")

    for monkey in monkey_list:
        out_dir = base_out / f"monkey_{monkey}" / "alignment_index"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n  Output: {out_dir}")

        print(f"\n{'#' * 70}")
        print(f"  MONKEY: {monkey}")
        print(f"{'#' * 70}")

        for cond_mode in cond_modes:
            print(f"\n{'=' * 70}")
            print(f"  CONDITION MODE: {cond_mode.upper()}")
            print(f"{'=' * 70}")

            all_results = {}

            for case_key in cases_to_run:
                if case_key not in cases_dict:
                    print(f"  [warn] Unknown case: {case_key}")
                    continue

                case_def = cases_dict[case_key]
                print(f"\n{'─' * 60}")
                print(f"  Case {case_def['label']} ({case_def['type']})")
                print(f"    C: {case_def['C_align']} {case_def['C_win']} "
                      f"ori={case_def['C_ori']} label={case_def['C_label']}")
                print(f"    S: {case_def['S_align']} {case_def['S_win']} "
                      f"ori={case_def['S_ori']} label={case_def['S_label']}")
                print(f"{'─' * 60}")

                # Build pooled matrices (+ session data if shuffle null needed)
                D_C, D_S, info, session_data = build_pooled_matrices(
                    case_def, args.filter, cond_mode, args.pt_min_ms,
                    collect_session_data=need_session_data,
                    monkey_filter=monkey,
                    balance=args.balance)

                if D_C is None or D_S is None:
                    print(f"    [skip] Not enough data")
                    continue

                # Normalize (Elsayed style)
                print(f"    Normalizing (range + {NORM_CONSTANT})...")
                D_C_norm, D_S_norm, norm_factors = normalize_elsayed(
                    D_C, D_S, NORM_CONSTANT)

                # Compute observed AI
                print(f"    Computing AI with K={args.K} PCs...")
                ai_result = compute_alignment_index(D_C_norm, D_S_norm,
                                                    K=args.K)
                print(f"    AI = {ai_result['AI']:.4f}")
                print(f"    Cat→Cat cumulative: "
                      f"{ai_result['cum_DD'][-1]:.1f}%")
                print(f"    Cat→Sacc cumulative: "
                      f"{ai_result['cum_DM'][-1]:.1f}%")

                # --- Run null distribution(s) ---
                null_results_all = {}

                if run_fixed:
                    print(f"\n    --- Fixed-denom null "
                          f"({args.n_null} iters) ---")
                    nr_fixed = _run_null_and_pvalue(
                        "fixed_denom",
                        lambda: generate_null_fixed_denom(
                            D_C_norm, D_S_norm, K=args.K,
                            n_null=args.n_null, seed=args.seed),
                        ai_result, "geom")
                    null_results_all["fixed_denom"] = nr_fixed

                if run_shuffle:
                    D_C_centered = (D_C_norm
                                    - D_C_norm.mean(axis=1, keepdims=True))
                    PCs_C, _, _ = compute_pca_subspace(D_C_norm, args.K)
                    var_DD = compute_variance_explained_per_pc(
                        D_C_centered, PCs_C)
                    sum_DD = float(np.sum(var_DD))

                    print(f"\n    --- Shuffle null "
                          f"({args.n_null_shuffle} iters) ---")
                    nr_shuf = _run_null_and_pvalue(
                        "shuffle",
                        lambda: generate_null_shuffle(
                            session_data, case_def, cond_mode,
                            D_C_norm, PCs_C, sum_DD, norm_factors,
                            K=args.K, n_null=args.n_null_shuffle,
                            seed=args.seed + 1),
                        ai_result, "shuf")
                    null_results_all["shuffle"] = nr_shuf

                if run_elsayed:
                    print(f"\n    --- Elsayed null "
                          f"({args.n_null} iters, REFERENCE) ---")
                    nr_els = _run_null_and_pvalue(
                        "elsayed",
                        lambda: generate_null_elsayed(
                            D_C_norm, D_S_norm, K=args.K,
                            n_null=args.n_null, seed=args.seed),
                        ai_result, "els")
                    null_results_all["elsayed"] = nr_els

                # Choose PRIMARY null (prefer fixed_denom > shuffle > elsayed)
                if "fixed_denom" in null_results_all:
                    primary_null = null_results_all["fixed_denom"]
                elif "shuffle" in null_results_all:
                    primary_null = null_results_all["shuffle"]
                else:
                    primary_null = null_results_all.get("elsayed", {})

                p_value = primary_null.get("p_orth", np.nan)

                result = {
                    "case": case_key,
                    "case_label": case_def["label"],
                    "case_type": case_def["type"],
                    "filter": args.filter,
                    "cond_mode": cond_mode,
                    "monkey": monkey,
                    "balance": args.balance,
                    "pt_min_ms": args.pt_min_ms,
                    "timestamp": datetime.now().isoformat(),
                    **ai_result,
                    "null_mean": primary_null.get("null_mean", np.nan),
                    "null_std": primary_null.get("null_std", np.nan),
                    "null_ci_lo": primary_null.get("null_ci_lo", np.nan),
                    "null_ci_hi": primary_null.get("null_ci_hi", np.nan),
                    "n_valid_null": primary_null.get("n_valid_null", 0),
                    "manifold_dim": primary_null.get("manifold_dim", 0),
                    "null_method": primary_null.get("null_method",
                                                    "unknown"),
                    **info,
                    "p_value": p_value,
                    "p_orth": primary_null.get("p_orth", np.nan),
                    "p_align": primary_null.get("p_align", np.nan),
                    "delta": primary_null.get("delta", np.nan),
                    "win_C": list(case_def["C_win"]),
                    "win_S": list(case_def["S_win"]),
                }

                # Add secondary null stats
                if ("shuffle" in null_results_all
                        and "fixed_denom" in null_results_all):
                    sn = null_results_all["shuffle"]
                    result["shuffle_null_mean"] = sn.get("null_mean",
                                                         np.nan)
                    result["shuffle_null_std"] = sn.get("null_std",
                                                        np.nan)
                    result["shuffle_null_ci_lo"] = sn.get("null_ci_lo",
                                                          np.nan)
                    result["shuffle_null_ci_hi"] = sn.get("null_ci_hi",
                                                          np.nan)
                    result["shuffle_p_orth"] = sn.get("p_orth", np.nan)
                    result["shuffle_p_align"] = sn.get("p_align",
                                                       np.nan)
                    result["shuffle_delta"] = sn.get("delta", np.nan)

                all_results[case_key] = result
                save_result(result, out_dir, case_key, args.filter,
                            cond_mode, bal_suffix=bal_suffix)

            # Generate figures for this condition mode
            if all_results and not args.skip_figures:
                print(f"\n  Generating figures...")
                plot_variance_curves(all_results, out_dir, args.filter,
                                     cond_mode, bal_suffix=bal_suffix)
                plot_ai_barplot(all_results, out_dir, args.filter,
                                cond_mode, bal_suffix=bal_suffix)
            elif args.skip_figures:
                print(f"\n  [skip_figures] Skipping figure generation")

    print(f"\n{'=' * 70}")
    print(f"[done] All results saved to {base_out}")
    print("=" * 70)


if __name__ == "__main__":
    main()
