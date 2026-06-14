#!/usr/bin/env python3
"""
Cross-Session Aggregated TDR Visualization (Fig 3c analog)

Produces a 4-panel CROSS-SESSION AVERAGED figure per monkey/case.

For each session j:
  1. Project condition-mean trajectories onto sC_j and sS_j at each time bin
  2. Sign-align: flip so C+ -> positive sC, S+ -> positive sS
  3. Center: subtract grand mean across conditions at each time bin
  4. Normalize (Strategy C): divide both axes by max(sigma_C, sigma_S)

Then average across sessions with SEM.

Panels:
  1. Direction-level trajectories (up to 12 conditions, mean across sessions)
  2. Two-epoch snapshots (mean +/- SEM error bars)
  3. Collapsed 4-trajectory (mean +/- SEM shading)
  4. Time-course selectivity (mean delta_C/delta_S +/- SEM shading)

MODES:
  --mode same  : Both axes from same cache (cases i, ii, iii)
  --mode cross : C axis from stim cache, S axis from sacc cache (cases iv-vii)

USAGE:
  # Aggregated figure for monkey M, same-alignment case i
  python cli/cross_projection_plot.py --mode same --monkey M \\
    --sid_list sid_list.txt --out_root out \\
    --axes_tag axes_peakbin_saccCS-sacc-horizontal-20mssw-pt200 \\
    --orientation horizontal --win_C -0.20 0.00 --win_S -0.20 0.00 \\
    --pt_min_ms 200 --tag pt200_case_i_correctonly

  # Cross-alignment case iv
  python cli/cross_projection_plot.py --mode cross --monkey M \\
    --sid_list sid_list.txt --out_root out \\
    --align_C stim --axes_tag_C axes_peakbin_stimC-stim-horizontal-20mssw-pt200 \\
    --orientation_C horizontal --win_C 0.00 0.20 \\
    --align_S sacc --axes_tag_S axes_peakbin_saccCS-sacc-horizontal-20mssw-pt200 \\
    --orientation_S horizontal --win_S -0.20 0.00 \\
    --pt_min_ms 200 --tag pt200_case_iv_correctonly
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from paperflow.norm import sliding_window_cache_data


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


def get_monkey(sid: str) -> str:
    return "M" if sid.startswith("2020") else "S"


def get_fef_area(sid: str) -> str:
    return "MFEF" if get_monkey(sid) == "M" else "SFEF"


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if np.isfinite(n) and n > 1e-10 else np.zeros_like(v)


def trial_mask(cache: Dict, orientation: str, pt_min_ms: Optional[float]) -> np.ndarray:
    """Build trial mask matching existing pipeline filters."""
    N = cache["Z"].shape[0]
    keep = np.ones(N, dtype=bool)
    keep &= cache.get("lab_is_correct", np.ones(N, dtype=bool)).astype(bool)
    if orientation != "pooled" and "lab_orientation" in cache:
        keep &= (cache["lab_orientation"].astype(str) == orientation)
    if pt_min_ms is not None and "lab_PT_ms" in cache:
        PT = cache["lab_PT_ms"].astype(float)
        keep &= np.isfinite(PT) & (PT >= float(pt_min_ms))
    return keep


def get_cache_sigma(cache: Dict, axes_meta: Dict) -> np.ndarray:
    """Get per-unit std used for z-scoring in this cache."""
    norm_mode = axes_meta.get("norm", "global") if axes_meta else "global"
    if norm_mode == "baseline":
        norm_sd = axes_meta.get("norm_sd")
        if norm_sd is not None and len(norm_sd) > 0:
            sd = np.asarray(norm_sd, dtype=np.float64)
            sd[sd < 1e-10] = 1.0
            return sd
    if "X" in cache:
        X = cache["X"]
        Xf = X.reshape(-1, X.shape[-1]).astype(np.float64)
        sd = np.nanstd(Xf, axis=0, ddof=1)
    elif "Z" in cache:
        Z = cache["Z"]
        Zf = Z.reshape(-1, Z.shape[-1]).astype(np.float64)
        sd = np.nanstd(Zf, axis=0, ddof=1)
    else:
        raise KeyError("Cache missing both 'X' and 'Z'")
    sd[~np.isfinite(sd) | (sd < 1e-10)] = 1.0
    return sd


def qc_check(qc_path: Path, threshold_C: float, threshold_S: float) -> bool:
    """Return True if session passes QC, False if it should be skipped."""
    if not qc_path.exists():
        return True
    try:
        with open(qc_path) as f:
            qc = json.load(f)
        auc_C = qc.get("auc_C", [])
        if auc_C and max(auc_C) < threshold_C:
            return False
        auc_S = qc.get("auc_S_raw", qc.get("auc_S_inv", []))
        if auc_S and max(auc_S) < threshold_S:
            return False
    except Exception:
        pass
    return True


def _smooth(x: np.ndarray, sigma: int) -> np.ndarray:
    """Gaussian smooth a 1D array."""
    if sigma <= 0:
        return x
    try:
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(x, sigma)
    except ImportError:
        kernel = np.ones(2 * sigma + 1) / (2 * sigma + 1)
        return np.convolve(x, kernel, mode="same")


# =============================================================================
# Color palettes
# =============================================================================

RED_DIRS = {75, 135, 195}     # C = +1
GREEN_DIRS = {15, 255, 315}   # C = -1

DIR_COLORS = {
    75: "#CC2222", 135: "#EE6633", 195: "#FF9944",
    15: "#2255CC", 255: "#3399AA", 315: "#44BBCC",
}

COLLAPSED_COLORS = {
    (+1, +1): "#CC3333", (+1, -1): "#FF9999",
    (-1, +1): "#3333CC", (-1, -1): "#9999FF",
}
COLLAPSED_LABELS = {
    (+1, +1): "C+ S+", (+1, -1): "C+ S\u2212",
    (-1, +1): "C\u2212 S+", (-1, -1): "C\u2212 S\u2212",
}


def _get_dir_color(d: int) -> str:
    return DIR_COLORS.get(d, "#888888")


def _dir_category(d: int) -> int:
    if d in RED_DIRS:
        return +1
    if d in GREEN_DIRS:
        return -1
    return 0


# =============================================================================
# Per-session projection computation
# =============================================================================

def compute_session_projections(
    Z: np.ndarray,              # (N_trials, B, U)
    time_s: np.ndarray,         # (B,)
    sC: np.ndarray,             # (U,) unit vector
    sS: np.ndarray,             # (U,) unit vector
    C_labels: np.ndarray,       # (N_trials,)
    S_labels: np.ndarray,       # (N_trials,)
    R_labels: np.ndarray,       # (N_trials,) direction degrees
    smooth_sigma: int = 3,
) -> Optional[Dict]:
    """
    Compute per-condition projection time series for one session.

    Returns dict with:
      - time_s: (B,)
      - collapsed: {(c_sign, s_sign): {"proj_sC": (B,), "proj_sS": (B,)}}
      - direction_level: {(direction, s_sign): {"proj_sC": (B,), "proj_sS": (B,)}}
      - sigma_C, sigma_S, sigma_joint (before normalization)
    Or None if insufficient data.
    """
    sC = unit_vec(sC)
    sS = unit_vec(sS)

    valid = np.isfinite(C_labels) & np.isfinite(S_labels) & np.isfinite(R_labels)
    if valid.sum() < 20:
        return None

    R_rounded = np.round(R_labels).astype(int)
    B = len(time_s)

    # --- Collapsed conditions (2C x 2S) ---
    collapsed = {}
    for c_sign in [+1, -1]:
        for s_sign in [+1, -1]:
            mask = valid & (np.sign(C_labels) == c_sign) & (np.sign(S_labels) == s_sign)
            if mask.sum() < 3:
                continue
            mean_act = np.nanmean(Z[mask], axis=0)  # (B, U)
            proj_sC = mean_act @ sC   # (B,)
            proj_sS = mean_act @ sS   # (B,)
            if smooth_sigma > 0:
                proj_sC = _smooth(proj_sC, smooth_sigma)
                proj_sS = _smooth(proj_sS, smooth_sigma)
            collapsed[(c_sign, s_sign)] = {
                "proj_sC": proj_sC,
                "proj_sS": proj_sS,
            }

    if len(collapsed) < 4:
        return None  # need all 4 conditions

    # --- Direction-level conditions ---
    unique_dirs = sorted(np.unique(R_rounded[valid]))
    direction_level = {}
    for d in unique_dirs:
        for s_sign in [+1, -1]:
            mask = valid & (R_rounded == d) & (np.sign(S_labels) == s_sign)
            if mask.sum() < 3:
                continue
            mean_act = np.nanmean(Z[mask], axis=0)
            proj_sC = mean_act @ sC
            proj_sS = mean_act @ sS
            if smooth_sigma > 0:
                proj_sC = _smooth(proj_sC, smooth_sigma)
                proj_sS = _smooth(proj_sS, smooth_sigma)
            direction_level[(d, s_sign)] = {
                "proj_sC": proj_sC,
                "proj_sS": proj_sS,
            }

    return {
        "time_s": time_s,
        "collapsed": collapsed,
        "direction_level": direction_level,
    }


def sign_align_center_normalize(projs: Dict) -> Optional[Dict]:
    """
    Apply sign-alignment, centering, and Strategy C normalization.

    1. Sign-align: flip so C+ projects positive on sC, S+ positive on sS
    2. Center: subtract grand mean across conditions at each time bin
    3. Normalize: divide both axes by max(sigma_C, sigma_S)

    Returns modified projections, or None if normalization fails.
    """
    collapsed = projs["collapsed"]
    direction_level = projs["direction_level"]

    # --- Step 1: Sign alignment ---
    # Compute mean sC projection across C+ conditions vs C- conditions
    mean_Cp_sC = np.mean([collapsed[k]["proj_sC"]
                          for k in collapsed if k[0] == +1], axis=0)
    mean_Cm_sC = np.mean([collapsed[k]["proj_sC"]
                          for k in collapsed if k[0] == -1], axis=0)
    # If overall C+ < C- on sC, flip sC
    flip_sC = 1.0 if np.mean(mean_Cp_sC - mean_Cm_sC) >= 0 else -1.0

    mean_Sp_sS = np.mean([collapsed[k]["proj_sS"]
                          for k in collapsed if k[1] == +1], axis=0)
    mean_Sm_sS = np.mean([collapsed[k]["proj_sS"]
                          for k in collapsed if k[1] == -1], axis=0)
    flip_sS = 1.0 if np.mean(mean_Sp_sS - mean_Sm_sS) >= 0 else -1.0

    # Apply sign flip to all projections
    for d in [collapsed, direction_level]:
        for k in d:
            d[k]["proj_sC"] = d[k]["proj_sC"] * flip_sC
            d[k]["proj_sS"] = d[k]["proj_sS"] * flip_sS

    # --- Step 2: Center (subtract grand mean across conditions) ---
    K_collapsed = len(collapsed)
    grand_mean_sC = np.mean([collapsed[k]["proj_sC"] for k in collapsed], axis=0)
    grand_mean_sS = np.mean([collapsed[k]["proj_sS"] for k in collapsed], axis=0)

    for d in [collapsed, direction_level]:
        for k in d:
            d[k]["proj_sC"] = d[k]["proj_sC"] - grand_mean_sC
            d[k]["proj_sS"] = d[k]["proj_sS"] - grand_mean_sS

    # --- Step 3: Normalize (Strategy C) ---
    # sigma_C = max_t |mean(C+) - mean(C-)| projected onto sC
    mean_Cp_sC = np.mean([collapsed[k]["proj_sC"]
                          for k in collapsed if k[0] == +1], axis=0)
    mean_Cm_sC = np.mean([collapsed[k]["proj_sC"]
                          for k in collapsed if k[0] == -1], axis=0)
    sigma_C = np.max(np.abs(mean_Cp_sC - mean_Cm_sC))

    # sigma_S = max_t |mean(S+) - mean(S-)| projected onto sS
    mean_Sp_sS = np.mean([collapsed[k]["proj_sS"]
                          for k in collapsed if k[1] == +1], axis=0)
    mean_Sm_sS = np.mean([collapsed[k]["proj_sS"]
                          for k in collapsed if k[1] == -1], axis=0)
    sigma_S = np.max(np.abs(mean_Sp_sS - mean_Sm_sS))

    sigma_joint = max(sigma_C, sigma_S)
    if sigma_joint < 1e-10:
        return None  # degenerate session

    for d in [collapsed, direction_level]:
        for k in d:
            d[k]["proj_sC"] = d[k]["proj_sC"] / sigma_joint
            d[k]["proj_sS"] = d[k]["proj_sS"] / sigma_joint

    projs["sigma_C"] = sigma_C
    projs["sigma_S"] = sigma_S
    projs["sigma_joint"] = sigma_joint
    return projs


def aggregate_sessions(all_projs: List[Dict]) -> Optional[Dict]:
    """
    Average across sessions with SEM.

    Returns dict with mean/sem for each condition, or None if too few sessions.
    """
    if len(all_projs) < 2:
        if len(all_projs) == 1:
            # Single session: return as-is with zero SEM
            p = all_projs[0]
            result = {"time_s": p["time_s"], "n_sessions": 1}
            for panel in ["collapsed", "direction_level"]:
                result[panel] = {}
                for k, v in p[panel].items():
                    result[panel][k] = {
                        "mean_sC": v["proj_sC"], "sem_sC": np.zeros_like(v["proj_sC"]),
                        "mean_sS": v["proj_sS"], "sem_sS": np.zeros_like(v["proj_sS"]),
                    }
            return result
        return None

    time_s = all_projs[0]["time_s"]
    B = len(time_s)
    J = len(all_projs)

    result = {"time_s": time_s, "n_sessions": J}

    for panel in ["collapsed", "direction_level"]:
        result[panel] = {}

        # Collect all condition keys across sessions
        all_keys = set()
        for p in all_projs:
            all_keys.update(p[panel].keys())

        for k in sorted(all_keys):
            # Gather projections from sessions that have this condition
            sC_list = []
            sS_list = []
            for p in all_projs:
                if k in p[panel]:
                    sC_arr = p[panel][k]["proj_sC"]
                    sS_arr = p[panel][k]["proj_sS"]
                    # Handle potential time-axis length mismatch
                    if len(sC_arr) == B:
                        sC_list.append(sC_arr)
                        sS_list.append(sS_arr)

            if len(sC_list) < 2:
                continue

            sC_mat = np.array(sC_list)  # (n_sess, B)
            sS_mat = np.array(sS_list)
            n = len(sC_list)

            result[panel][k] = {
                "mean_sC": np.mean(sC_mat, axis=0),
                "sem_sC": np.std(sC_mat, axis=0, ddof=1) / np.sqrt(n),
                "mean_sS": np.mean(sS_mat, axis=0),
                "sem_sS": np.std(sS_mat, axis=0, ddof=1) / np.sqrt(n),
                "n_sessions": n,
            }

    return result


# =============================================================================
# Aggregated 4-panel figure
# =============================================================================

def make_aggregated_tdr_figure(
    agg: Dict,
    win_early: Tuple[float, float],
    win_late: Tuple[float, float],
    monkey: str = "",
    case_label: str = "",
    save_path: Optional[Path] = None,
):
    """
    Generate 4-panel cross-session averaged TDR figure.
    """
    time_s = agg["time_s"]
    n_sess = agg["n_sessions"]
    collapsed = agg["collapsed"]
    direction_level = agg["direction_level"]

    if not collapsed:
        print("  [skip] No collapsed conditions in aggregated data")
        return

    fig, axes_arr = plt.subplots(1, 4, figsize=(22, 5.5))

    # ==================================================================
    # Panel 1: Direction-level trajectories (mean across sessions)
    # ==================================================================
    ax1 = axes_arr[0]

    unique_dirs = sorted(set(k[0] for k in direction_level))

    for d in unique_dirs:
        color = _get_dir_color(d)
        for s_sign in [+1, -1]:
            k = (d, s_sign)
            if k not in direction_level:
                continue
            v = direction_level[k]
            mx, my = v["mean_sS"], v["mean_sC"]

            ls = "-" if s_sign > 0 else "--"
            lw = 2.0 if s_sign > 0 else 1.5

            ax1.plot(mx, my, color=color, ls=ls, lw=lw, alpha=0.85, zorder=3)
            ax1.scatter(mx[0], my[0], c=color, s=20, marker='o',
                        zorder=4, edgecolors='k', linewidths=0.3)
            end_marker = '>' if s_sign > 0 else '<'
            ax1.scatter(mx[-1], my[-1], c=color, s=60, marker=end_marker,
                        zorder=4, edgecolors='k', linewidths=0.5)

    ax1.axhline(0, color='gray', lw=0.5, ls=':')
    ax1.axvline(0, color='gray', lw=0.5, ls=':')
    ax1.set_xlabel("sS projection (norm.)", fontsize=10)
    ax1.set_ylabel("sC projection (norm.)", fontsize=10)
    ax1.set_title("Direction-level trajectories", fontsize=11)

    legend_1 = []
    for d in unique_dirs:
        cat_lbl = "Red" if _dir_category(d) == 1 else "Green"
        legend_1.append(Line2D([0], [0], color=_get_dir_color(d), lw=2,
                                label=f"{d}\u00b0 ({cat_lbl})"))
    legend_1.append(Line2D([0], [0], color='gray', ls='-', lw=2, label='S+'))
    legend_1.append(Line2D([0], [0], color='gray', ls='--', lw=1.5, label='S\u2212'))
    ax1.legend(handles=legend_1, fontsize=6, loc='best', ncol=2)

    # ==================================================================
    # Panel 2: Two-epoch snapshots with error bars
    # ==================================================================
    ax2 = axes_arr[1]

    def _snapshot_agg(t_win, data_dict):
        """Mean +/- SEM at a time window for each condition."""
        mask_t = (time_s >= t_win[0]) & (time_s <= t_win[1])
        if not np.any(mask_t):
            return {}
        pts = {}
        for k, v in data_dict.items():
            mx = np.mean(v["mean_sS"][mask_t])
            my = np.mean(v["mean_sC"][mask_t])
            sx = np.mean(v["sem_sS"][mask_t])
            sy = np.mean(v["sem_sC"][mask_t])
            pts[k] = (mx, my, sx, sy)
        return pts

    pts_early = _snapshot_agg(win_early, collapsed)
    pts_late = _snapshot_agg(win_late, collapsed)

    # Plot early (open) and late (filled) with error bars
    for k in sorted(collapsed.keys()):
        color = COLLAPSED_COLORS[k]
        if k in pts_early:
            mx, my, sx, sy = pts_early[k]
            ax2.errorbar(mx, my, xerr=sx, yerr=sy, fmt='o', mfc='none',
                         mec=color, ecolor=color, ms=10, mew=1.5,
                         capsize=3, zorder=4, alpha=0.7)
        if k in pts_late:
            mx, my, sx, sy = pts_late[k]
            ax2.errorbar(mx, my, xerr=sx, yerr=sy, fmt='s', mfc=color,
                         mec='k', ecolor=color, ms=9, mew=0.5,
                         capsize=3, zorder=5)

    # Arrows from early to late
    for k in sorted(collapsed.keys()):
        if k in pts_early and k in pts_late:
            ex, ey = pts_early[k][0], pts_early[k][1]
            lx, ly = pts_late[k][0], pts_late[k][1]
            ax2.annotate("", xy=(lx, ly), xytext=(ex, ey),
                         arrowprops=dict(arrowstyle="->", color='gray',
                                         lw=0.8, alpha=0.4))

    ax2.axhline(0, color='gray', lw=0.5, ls=':')
    ax2.axvline(0, color='gray', lw=0.5, ls=':')
    ax2.set_xlabel("sS projection (norm.)", fontsize=10)
    ax2.set_ylabel("sC projection (norm.)", fontsize=10)
    e_lbl = f"[{win_early[0]:.2f},{win_early[1]:.2f}]"
    l_lbl = f"[{win_late[0]:.2f},{win_late[1]:.2f}]"
    ax2.set_title(f"Snapshots\nopen={e_lbl}s  filled={l_lbl}s", fontsize=10)
    legend_2 = [
        Line2D([0], [0], marker='o', color='w', markeredgecolor='gray',
               markeredgewidth=1.5, markersize=8, label=f'Early {e_lbl}'),
        Line2D([0], [0], marker='s', color='gray', markeredgecolor='k',
               markersize=8, label=f'Late {l_lbl}'),
    ]
    ax2.legend(handles=legend_2, fontsize=7, loc='best')

    # ==================================================================
    # Panel 3: Collapsed 4-trajectory with SEM shading
    # ==================================================================
    ax3 = axes_arr[2]

    for k in sorted(collapsed.keys()):
        v = collapsed[k]
        mx, my = v["mean_sS"], v["mean_sC"]
        color = COLLAPSED_COLORS[k]
        label = COLLAPSED_LABELS[k]

        ax3.plot(mx, my, color=color, lw=2.5, label=label, zorder=3)
        ax3.scatter(mx[0], my[0], c=color, s=30, marker='o',
                    zorder=4, edgecolors='k', linewidths=0.3)
        ax3.scatter(mx[-1], my[-1], c=color, s=80, marker='>',
                    zorder=4, edgecolors='k', linewidths=0.5)

        # SEM tube (sample a few points for error bars to avoid clutter)
        n_markers = min(8, len(mx))
        idx = np.linspace(0, len(mx) - 1, n_markers, dtype=int)
        sx = v["sem_sS"][idx]
        sy = v["sem_sC"][idx]
        ax3.errorbar(mx[idx], my[idx], xerr=sx, yerr=sy, fmt='none',
                     ecolor=color, alpha=0.3, capsize=0, lw=1)

    ax3.axhline(0, color='gray', lw=0.5, ls=':')
    ax3.axvline(0, color='gray', lw=0.5, ls=':')
    ax3.set_xlabel("sS projection (norm.)", fontsize=10)
    ax3.set_ylabel("sC projection (norm.)", fontsize=10)
    ax3.set_title("Collapsed trajectories (2C \u00d7 2S)", fontsize=11)
    ax3.legend(fontsize=7, loc='best')

    # ==================================================================
    # Panel 4: Time-course selectivity with SEM
    # ==================================================================
    ax4 = axes_arr[3]

    # Per-condition sC projection lines
    for k in sorted(collapsed.keys()):
        v = collapsed[k]
        color = COLLAPSED_COLORS[k]
        ls = "-" if k[1] > 0 else "--"
        ax4.plot(time_s, v["mean_sC"], color=color, ls=ls, lw=1.5, alpha=0.7)

    # Selectivity: delta_C on sC, delta_S on sS
    ax4_twin = ax4.twinx()

    # Category selectivity: mean(C+) - mean(C-) on sC axis
    keys_Cp = [k for k in collapsed if k[0] == +1]
    keys_Cm = [k for k in collapsed if k[0] == -1]
    if keys_Cp and keys_Cm:
        mean_Cp = np.mean([collapsed[k]["mean_sC"] for k in keys_Cp], axis=0)
        mean_Cm = np.mean([collapsed[k]["mean_sC"] for k in keys_Cm], axis=0)
        cat_sel = mean_Cp - mean_Cm
        # SEM of selectivity: propagate from individual condition SEMs
        sem_Cp = np.sqrt(np.mean([collapsed[k]["sem_sC"]**2 for k in keys_Cp], axis=0))
        sem_Cm = np.sqrt(np.mean([collapsed[k]["sem_sC"]**2 for k in keys_Cm], axis=0))
        cat_sem = np.sqrt(sem_Cp**2 + sem_Cm**2)
        ax4_twin.fill_between(time_s, cat_sel - cat_sem, cat_sel + cat_sem,
                              alpha=0.12, color='red')
        ax4_twin.plot(time_s, cat_sel, color='red', lw=1.5, alpha=0.6,
                      label='\u0394C on sC')

    # Saccade selectivity: mean(S+) - mean(S-) on sS axis
    keys_Sp = [k for k in collapsed if k[1] == +1]
    keys_Sm = [k for k in collapsed if k[1] == -1]
    if keys_Sp and keys_Sm:
        mean_Sp = np.mean([collapsed[k]["mean_sS"] for k in keys_Sp], axis=0)
        mean_Sm = np.mean([collapsed[k]["mean_sS"] for k in keys_Sm], axis=0)
        sacc_sel = mean_Sp - mean_Sm
        sem_Sp = np.sqrt(np.mean([collapsed[k]["sem_sS"]**2 for k in keys_Sp], axis=0))
        sem_Sm = np.sqrt(np.mean([collapsed[k]["sem_sS"]**2 for k in keys_Sm], axis=0))
        sacc_sem = np.sqrt(sem_Sp**2 + sem_Sm**2)
        ax4_twin.fill_between(time_s, sacc_sel - sacc_sem, sacc_sel + sacc_sem,
                              alpha=0.12, color='green')
        ax4_twin.plot(time_s, sacc_sel, color='green', lw=1.5, alpha=0.6,
                      label='\u0394S on sS')

    ax4.set_xlabel("Time (s, sacc-aligned)", fontsize=10)
    ax4.set_ylabel("sC projection (lines)", fontsize=10)
    ax4_twin.set_ylabel("Selectivity \u0394 (shading)", fontsize=10)
    ax4.set_title("Time course of projections", fontsize=11)

    # Mark epoch windows
    for (ws, we), c in [(win_early, 'orange'), (win_late, 'purple')]:
        ax4.axvspan(ws, we, alpha=0.08, color=c)
        ax4.axvline(ws, color=c, lw=0.5, ls='--', alpha=0.5)
        ax4.axvline(we, color=c, lw=0.5, ls='--', alpha=0.5)

    ax4_twin.legend(fontsize=7, loc='upper right')

    # Suptitle
    fig.suptitle(
        f"TDR Cross-Projection (aggregated) \u2014 {case_label} \u2014 "
        f"Monkey {monkey} (n={n_sess} sessions)",
        fontsize=13, fontweight='bold')
    fig.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"  [saved] {save_path}")
    plt.close(fig)


# =============================================================================
# Paper-quality standalone panels
# =============================================================================

def _save_panel(fig, base_path: Path):
    """Save a figure as PNG, PDF, and SVG."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    for ext in [".png", ".pdf", ".svg"]:
        p = base_path.with_suffix(ext)
        fig.savefig(p, dpi=300, bbox_inches='tight')
    print(f"  [saved] {base_path.stem} (.png, .pdf, .svg)")


def make_paper_panel_a(
    agg: Dict,
    monkey: str = "",
    case_label: str = "",
    n_sess: int = 0,
    save_base: Optional[Path] = None,
):
    """
    Paper-quality Panel A: Direction-level trajectories.

    Single panel, clean styling, no title clutter.
    """
    time_s = agg["time_s"]
    direction_level = agg["direction_level"]
    unique_dirs = sorted(set(k[0] for k in direction_level))

    fig, ax = plt.subplots(figsize=(5.5, 5))

    for d in unique_dirs:
        color = _get_dir_color(d)
        for s_sign in [+1, -1]:
            k = (d, s_sign)
            if k not in direction_level:
                continue
            v = direction_level[k]
            mx, my = v["mean_sS"], v["mean_sC"]

            ls = "-" if s_sign > 0 else "--"
            lw = 2.0 if s_sign > 0 else 1.5

            ax.plot(mx, my, color=color, ls=ls, lw=lw, alpha=0.85, zorder=3)
            ax.scatter(mx[0], my[0], c=color, s=20, marker='o',
                       zorder=4, edgecolors='k', linewidths=0.3)
            end_marker = '>' if s_sign > 0 else '<'
            ax.scatter(mx[-1], my[-1], c=color, s=60, marker=end_marker,
                       zorder=4, edgecolors='k', linewidths=0.5)

    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.axvline(0, color='gray', lw=0.5, ls=':')
    ax.set_xlabel("Saccade axis projection (norm.)", fontsize=12)
    ax.set_ylabel("Category axis projection (norm.)", fontsize=12)

    # Legend
    legend_elems = []
    for d in unique_dirs:
        cat_lbl = "Red" if _dir_category(d) == 1 else "Green"
        legend_elems.append(Line2D([0], [0], color=_get_dir_color(d), lw=2,
                                    label=f"{d}\u00b0 ({cat_lbl})"))
    legend_elems.append(Line2D([0], [0], color='gray', ls='-', lw=2,
                                label='Sacc Left'))
    legend_elems.append(Line2D([0], [0], color='gray', ls='--', lw=1.5,
                                label='Sacc Right'))
    ax.legend(handles=legend_elems, fontsize=8, loc='best', ncol=2,
              framealpha=0.9)

    ax.set_title(f"Monkey {monkey}  (n={n_sess})", fontsize=12)
    ax.tick_params(labelsize=10)
    fig.tight_layout()

    if save_base:
        _save_panel(fig, save_base)
    plt.close(fig)


def make_paper_panel_c(
    agg: Dict,
    monkey: str = "",
    case_label: str = "",
    n_sess: int = 0,
    save_base: Optional[Path] = None,
):
    """
    Paper-quality Panel C: Collapsed 4-trajectory (2C x 2S).

    Clean lines, start/end markers, no SEM error-bar crosses.
    Labels use readable condition names.
    """
    collapsed = agg["collapsed"]

    PAPER_LABELS = {
        (+1, +1): "Red, Sacc Left",
        (+1, -1): "Red, Sacc Right",
        (-1, +1): "Green, Sacc Left",
        (-1, -1): "Green, Sacc Right",
    }

    fig, ax = plt.subplots(figsize=(5.5, 5))

    for k in sorted(collapsed.keys()):
        v = collapsed[k]
        mx, my = v["mean_sS"], v["mean_sC"]
        color = COLLAPSED_COLORS[k]
        label = PAPER_LABELS[k]

        ax.plot(mx, my, color=color, lw=2.5, label=label, zorder=3)
        # Start marker
        ax.scatter(mx[0], my[0], c=color, s=30, marker='o',
                   zorder=4, edgecolors='k', linewidths=0.3)
        # End marker
        ax.scatter(mx[-1], my[-1], c=color, s=80, marker='>',
                   zorder=4, edgecolors='k', linewidths=0.5)

    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.axvline(0, color='gray', lw=0.5, ls=':')
    ax.set_xlabel("Saccade axis projection (norm.)", fontsize=12)
    ax.set_ylabel("Category axis projection (norm.)", fontsize=12)
    ax.legend(fontsize=9, loc='best', framealpha=0.9)
    ax.set_title(f"Monkey {monkey}  (n={n_sess})", fontsize=12)
    ax.tick_params(labelsize=10)
    fig.tight_layout()

    if save_base:
        _save_panel(fig, save_base)
    plt.close(fig)


# =============================================================================
# Session collection: same-alignment
# =============================================================================

def collect_same_alignment(
    out_root: Path,
    sids: List[str],
    axes_tag: str,
    orientation: str,
    pt_min_ms: float,
    sliding_window_bins: int,
    sliding_step_bins: int,
    smooth_sigma: int = 3,
    qc_threshold_C: float = 0.65,
    qc_threshold_S: float = 0.65,
) -> List[Dict]:
    """Load all sessions and compute normalized projections for same-alignment."""
    all_projs = []
    for sid in sids:
        area = get_fef_area(sid)
        cache_path = out_root / "sacc" / sid / "caches" / f"area_{area}.npz"
        axes_path = out_root / "sacc" / sid / "axes" / axes_tag / f"axes_{area}.npz"
        qc_path = out_root / "sacc" / sid / "qc" / axes_tag / f"qc_axes_{area}.json"

        if not cache_path.exists() or not axes_path.exists():
            continue
        if not qc_check(qc_path, qc_threshold_C, qc_threshold_S):
            print(f"  [qc-fail] {sid}")
            continue

        cache = load_npz(cache_path)
        axes_data = load_npz(axes_path)

        if sliding_window_bins > 0 and sliding_step_bins > 0:
            cache, _ = sliding_window_cache_data(
                cache, sliding_window_bins, sliding_step_bins)

        sC = axes_data.get("sC", np.array([]))
        sS_raw = axes_data.get("sS_raw", np.array([]))
        if sC.size == 0 or sS_raw.size == 0:
            continue
        sC = unit_vec(sC.ravel())
        sS_raw = unit_vec(sS_raw.ravel())

        keep = trial_mask(cache, orientation, pt_min_ms)
        N_all = cache["Z"].shape[0]
        Z = cache["Z"][keep].astype(float)
        time_s = cache["time"].astype(float)
        C_labels = cache.get("lab_C", np.full(N_all, np.nan))[keep].astype(float)
        S_labels = cache.get("lab_S", np.full(N_all, np.nan))[keep].astype(float)
        R_labels = cache.get("lab_R", np.full(N_all, np.nan))[keep].astype(float)

        projs = compute_session_projections(
            Z, time_s, sC, sS_raw, C_labels, S_labels, R_labels,
            smooth_sigma=smooth_sigma)
        if projs is None:
            print(f"  [skip] {sid}: insufficient data")
            continue

        normed = sign_align_center_normalize(projs)
        if normed is None:
            print(f"  [skip] {sid}: degenerate normalization")
            continue

        print(f"  [ok] {sid}: {keep.sum()} trials, {Z.shape[2]} units, "
              f"sigma_C={normed['sigma_C']:.3f} sigma_S={normed['sigma_S']:.3f}")
        all_projs.append(normed)

    return all_projs


# =============================================================================
# Session collection: cross-alignment
# =============================================================================

def collect_cross_alignment(
    out_root: Path,
    sids: List[str],
    axes_tag_C: str, align_C: str, orientation_C: str,
    axes_tag_S: str, align_S: str, orientation_S: str,
    pt_min_ms: float,
    smooth_sigma: int = 3,
    qc_threshold_C: float = 0.65,
    qc_threshold_S: float = 0.65,
    data_cache: str = "S",   # "S" = use S cache data (default), "C" = use C cache data
) -> List[Dict]:
    """
    Load all sessions and compute normalized projections for cross-alignment.

    data_cache controls which cache provides the trajectory data:
      "S" (default): S axis's cache (e.g., sacc-horizontal). Tests if C axis
           generalizes to S-orientation trials.
      "C": C axis's cache (e.g., stim-vertical). Tests if S axis generalizes
           to C-orientation trials.
    """
    all_projs = []
    for sid in sids:
        area = get_fef_area(sid)

        cache_path_C = out_root / align_C / sid / "caches" / f"area_{area}.npz"
        cache_path_S = out_root / align_S / sid / "caches" / f"area_{area}.npz"
        axes_path_C = out_root / align_C / sid / "axes" / axes_tag_C / f"axes_{area}.npz"
        axes_path_S = out_root / align_S / sid / "axes" / axes_tag_S / f"axes_{area}.npz"

        if not all(p.exists() for p in [cache_path_C, cache_path_S,
                                         axes_path_C, axes_path_S]):
            continue

        # QC
        qc_C = out_root / align_C / sid / "qc" / axes_tag_C / f"qc_axes_{area}.json"
        qc_S = out_root / align_S / sid / "qc" / axes_tag_S / f"qc_axes_{area}.json"
        if not qc_check(qc_C, qc_threshold_C, 0.0):
            print(f"  [qc-fail] {sid} (C axis)")
            continue
        if not qc_check(qc_S, 0.0, qc_threshold_S):
            print(f"  [qc-fail] {sid} (S axis)")
            continue

        cache_C = load_npz(cache_path_C)
        cache_S = load_npz(cache_path_S)
        axes_C_data = load_npz(axes_path_C)
        axes_S_data = load_npz(axes_path_S)

        sC_Z = axes_C_data.get("sC", np.array([])).ravel()
        sS_Z = axes_S_data.get("sS_raw", np.array([])).ravel()
        if sC_Z.size == 0 or sS_Z.size == 0:
            continue
        if cache_C["Z"].shape[2] != cache_S["Z"].shape[2]:
            continue

        # Get sigmas for coordinate conversion
        meta_C = axes_C_data.get("meta", {})
        meta_S = axes_S_data.get("meta", {})
        if isinstance(meta_C, str):
            meta_C = json.loads(meta_C)
        if isinstance(meta_S, str):
            meta_S = json.loads(meta_S)

        sigma_C = get_cache_sigma(cache_C, meta_C)
        sigma_S = get_cache_sigma(cache_S, meta_S)

        if data_cache == "S":
            # Project S-cache data; convert sC to S-cache Z-space
            sC_proj = unit_vec(sC_Z * (sigma_S / sigma_C))
            sS_proj = unit_vec(sS_Z)
            data_src = cache_S
            data_orientation = orientation_S
            # Sacc cache: 5ms native bins
            native_bin = 5.0
        else:
            # Project C-cache data; convert sS to C-cache Z-space
            sC_proj = unit_vec(sC_Z)
            sS_proj = unit_vec(sS_Z * (sigma_C / sigma_S))
            data_src = cache_C
            data_orientation = orientation_C
            # Determine native bin size by alignment
            native_bin = 10.0 if align_C == "stim" else 5.0

        # Apply sliding window to data cache
        sw_bins = int(20.0 / native_bin)
        sw_step = int(10.0 / native_bin)
        if sw_bins > 0 and sw_step > 0:
            data_src, _ = sliding_window_cache_data(data_src, sw_bins, sw_step)

        keep = trial_mask(data_src, data_orientation, pt_min_ms)
        N_all = data_src["Z"].shape[0]
        Z = data_src["Z"][keep].astype(float)
        time_s = data_src["time"].astype(float)
        C_labels = data_src.get("lab_C", np.full(N_all, np.nan))[keep].astype(float)
        S_labels = data_src.get("lab_S", np.full(N_all, np.nan))[keep].astype(float)
        R_labels = data_src.get("lab_R", np.full(N_all, np.nan))[keep].astype(float)

        projs = compute_session_projections(
            Z, time_s, sC_proj, sS_proj, C_labels, S_labels, R_labels,
            smooth_sigma=smooth_sigma)
        if projs is None:
            print(f"  [skip] {sid}: insufficient data")
            continue

        normed = sign_align_center_normalize(projs)
        if normed is None:
            print(f"  [skip] {sid}: degenerate normalization")
            continue

        src_lbl = "S-cache" if data_cache == "S" else "C-cache"
        print(f"  [ok] {sid}: {keep.sum()} trials ({src_lbl}), {Z.shape[2]} units, "
              f"sigma_C={normed['sigma_C']:.3f} sigma_S={normed['sigma_S']:.3f}")
        all_projs.append(normed)

    return all_projs


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Cross-session aggregated TDR visualization.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Session selection
    parser.add_argument("--sid_list", required=True,
                        help="File with list of session IDs")
    parser.add_argument("--monkey", required=True, choices=["M", "S"],
                        help="Monkey filter (M or S)")

    # Mode
    parser.add_argument("--mode", choices=["same", "cross"], required=True)

    # Paths
    parser.add_argument("--out_root", default="out")

    # Same-alignment args
    parser.add_argument("--axes_tag", help="Axes tag (same-alignment)")
    parser.add_argument("--orientation", default="horizontal")

    # Cross-alignment args
    parser.add_argument("--align_C", default="stim", choices=["stim", "sacc"])
    parser.add_argument("--axes_tag_C", help="Axes tag for C axis")
    parser.add_argument("--orientation_C", default="horizontal")
    parser.add_argument("--align_S", default="sacc", choices=["stim", "sacc"])
    parser.add_argument("--axes_tag_S", help="Axes tag for S axis")
    parser.add_argument("--orientation_S", default="horizontal")
    parser.add_argument("--data_cache", default="S", choices=["S", "C"],
                        help="Which cache provides trajectory data: "
                             "'S' (default) = S axis cache, 'C' = C axis cache")

    # Windows
    parser.add_argument("--win_C", nargs=2, type=float, default=[-0.20, -0.10])
    parser.add_argument("--win_S", nargs=2, type=float, default=[-0.10, 0.00])

    # Common
    parser.add_argument("--pt_min_ms", type=float, default=200.0)
    parser.add_argument("--smooth_sigma_bins", type=int, default=3)
    parser.add_argument("--qc_threshold_C", type=float, default=0.65)
    parser.add_argument("--qc_threshold_S", type=float, default=0.65)
    parser.add_argument("--sliding_window_ms", type=float, default=20.0)
    parser.add_argument("--sliding_step_ms", type=float, default=10.0)

    # Output
    parser.add_argument("--tag", default="tdr")

    args = parser.parse_args()
    out_root = Path(args.out_root)

    # Load session list, filter by monkey
    sid_list_path = Path(args.sid_list)
    if not sid_list_path.exists():
        raise SystemExit(f"Session list not found: {sid_list_path}")
    all_sids = []
    with open(sid_list_path) as f:
        for line in f:
            sid = line.strip()
            if sid and not sid.startswith("#"):
                all_sids.append(sid)
    sids = [s for s in all_sids if get_monkey(s) == args.monkey]

    if not sids:
        raise SystemExit(f"No sessions for monkey {args.monkey}")

    # Output
    # Organize by PT: out/tdr/pt200/pt200_case_i_correctonly/
    pt_prefix = args.tag.split("_case_")[0] if "_case_" in args.tag else args.tag
    save_dir = out_root / "tdr" / pt_prefix / args.tag
    save_dir.mkdir(parents=True, exist_ok=True)

    # Sliding window
    native_bin_ms_sacc = 5.0
    sw_bins = int(args.sliding_window_ms / native_bin_ms_sacc)
    sw_step = int(args.sliding_step_ms / native_bin_ms_sacc)

    print("=" * 70)
    print("TDR CROSS-PROJECTION (aggregated)")
    print("=" * 70)
    print(f"[info] Mode: {args.mode}, Monkey: {args.monkey}")
    print(f"[info] Sessions: {len(sids)}")
    print(f"[info] Tag: {args.tag}")

    # Collect projections across sessions
    if args.mode == "same":
        if not args.axes_tag:
            raise SystemExit("--axes_tag required for same mode")
        all_projs = collect_same_alignment(
            out_root, sids, args.axes_tag, args.orientation,
            args.pt_min_ms, sw_bins, sw_step,
            smooth_sigma=args.smooth_sigma_bins,
            qc_threshold_C=args.qc_threshold_C,
            qc_threshold_S=args.qc_threshold_S,
        )
    else:
        if not args.axes_tag_C or not args.axes_tag_S:
            raise SystemExit("--axes_tag_C and --axes_tag_S required for cross mode")
        all_projs = collect_cross_alignment(
            out_root, sids,
            args.axes_tag_C, args.align_C, args.orientation_C,
            args.axes_tag_S, args.align_S, args.orientation_S,
            args.pt_min_ms,
            smooth_sigma=args.smooth_sigma_bins,
            qc_threshold_C=args.qc_threshold_C,
            qc_threshold_S=args.qc_threshold_S,
            data_cache=args.data_cache,
        )

    print(f"\n[info] Collected {len(all_projs)} sessions")

    if not all_projs:
        print("[skip] No valid sessions — no figure generated")
        return

    # Aggregate
    agg = aggregate_sessions(all_projs)
    if agg is None:
        print("[skip] Aggregation failed")
        return

    # Determine epoch windows for snapshot panel
    win_C = tuple(args.win_C)
    win_S = tuple(args.win_S)
    # For cross-alignment with stim-aligned win_C, convert to sacc-aligned
    if args.mode == "cross" and win_C[0] >= 0:
        pt_s = args.pt_min_ms / 1000.0
        win_early = (-pt_s, -pt_s / 2.0)
    else:
        win_early = win_C

    save_path = save_dir / f"tdr_monkey_{args.monkey}.png"

    make_aggregated_tdr_figure(
        agg, win_early=win_early, win_late=win_S,
        monkey=args.monkey, case_label=args.tag,
        save_path=save_path,
    )

    # --- Paper-quality standalone panels (PNG + PDF + SVG) ---
    n_sess = agg["n_sessions"]
    make_paper_panel_a(
        agg, monkey=args.monkey, case_label=args.tag, n_sess=n_sess,
        save_base=save_dir / f"panel_a_monkey_{args.monkey}",
    )
    make_paper_panel_c(
        agg, monkey=args.monkey, case_label=args.tag, n_sess=n_sess,
        save_base=save_dir / f"panel_c_monkey_{args.monkey}",
    )

    # --- Save aggregated data as NPZ ---
    npz_path = save_dir / f"tdr_monkey_{args.monkey}.npz"
    npz_data = {
        "time_s": agg["time_s"],
        "n_sessions": np.array([agg["n_sessions"]]),
        "monkey": np.array([args.monkey]),
        "tag": np.array([args.tag]),
        "win_early": np.array(win_early),
        "win_late": np.array(win_S),
        "pt_min_ms": np.array([args.pt_min_ms]),
    }
    # Save collapsed conditions (2C x 2S)
    for (c_sign, s_sign), v in sorted(agg["collapsed"].items()):
        prefix = f"collapsed_C{'+' if c_sign > 0 else '-'}_S{'+' if s_sign > 0 else '-'}"
        npz_data[f"{prefix}_mean_sC"] = v["mean_sC"]
        npz_data[f"{prefix}_sem_sC"] = v["sem_sC"]
        npz_data[f"{prefix}_mean_sS"] = v["mean_sS"]
        npz_data[f"{prefix}_sem_sS"] = v["sem_sS"]
        if "n_sessions" in v:
            npz_data[f"{prefix}_n_sessions"] = np.array([v["n_sessions"]])
    # Save direction-level conditions
    for (d, s_sign), v in sorted(agg["direction_level"].items()):
        prefix = f"dir{d}_S{'+' if s_sign > 0 else '-'}"
        npz_data[f"{prefix}_mean_sC"] = v["mean_sC"]
        npz_data[f"{prefix}_sem_sC"] = v["sem_sC"]
        npz_data[f"{prefix}_mean_sS"] = v["mean_sS"]
        npz_data[f"{prefix}_sem_sS"] = v["sem_sS"]
        if "n_sessions" in v:
            npz_data[f"{prefix}_n_sessions"] = np.array([v["n_sessions"]])
    # Save per-session normalization info
    session_sigma_C = np.array([p.get("sigma_C", np.nan) for p in all_projs])
    session_sigma_S = np.array([p.get("sigma_S", np.nan) for p in all_projs])
    session_sigma_joint = np.array([p.get("sigma_joint", np.nan) for p in all_projs])
    npz_data["session_sigma_C"] = session_sigma_C
    npz_data["session_sigma_S"] = session_sigma_S
    npz_data["session_sigma_joint"] = session_sigma_joint

    np.savez_compressed(npz_path, **npz_data)
    print(f"  [saved] {npz_path}")

    # --- Save summary JSON ---
    json_path = save_dir / f"tdr_monkey_{args.monkey}.json"
    json_data = {
        "monkey": args.monkey,
        "tag": args.tag,
        "mode": args.mode,
        "n_sessions": int(agg["n_sessions"]),
        "pt_min_ms": args.pt_min_ms,
        "win_early": list(win_early),
        "win_late": list(win_S),
        "session_sigma_C": session_sigma_C.tolist(),
        "session_sigma_S": session_sigma_S.tolist(),
        "session_sigma_joint": session_sigma_joint.tolist(),
        "collapsed_conditions": sorted(
            [f"C{'+' if k[0]>0 else '-'}_S{'+' if k[1]>0 else '-'}"
             for k in agg["collapsed"]]
        ),
        "direction_conditions": sorted(
            [f"dir{k[0]}_S{'+' if k[1]>0 else '-'}"
             for k in agg["direction_level"]]
        ),
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"  [saved] {json_path}")

    # Also save to summary directory
    summary_dir = (out_root / f"axis_alignment_{pt_prefix}_summary"
                   / f"monkey_{args.monkey}" / "tdr")
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / f"tdr_{args.tag}.png"
    import shutil
    shutil.copy2(save_path, summary_path)
    print(f"  [copied] {summary_path}")

    print(f"\n{'=' * 70}")
    print(f"[done] Aggregated TDR: {save_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
