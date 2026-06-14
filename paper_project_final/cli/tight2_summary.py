#!/usr/bin/env python3
"""
Comprehensive summary for the tightened 7-case alignment analysis.

Generates all the same figure types as the original 6-case summary
(axis_alignment_all_cases_summary.sbatch), but for 7 cases with
tightened search parameters.

Output goes to: out/axis_alignment_all_cases_figs_tight2/
  - alignment_summary/    (histograms, scatter, boxplot, bar chart)
  - temporal/             (temporal alignment curves)
  - window_comparison/    (per-case CS windows, C window comparisons)

Does NOT overwrite any original figures.
"""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from collections import defaultdict

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT = Path("/project/bdoiron/dracoxu/rct-fsflow/paper_project_final")

# =============================================================================
# SEVEN-CASE DEFINITIONS (tightened)
# =============================================================================
CASE_ORDER = ['case_i', 'case_ii', 'case_iii', 'case_iv', 'case_v', 'case_vi', 'case_vii']

CASE_LABELS = {
    'case_i':   'Case i: Sacc C&S (horiz)',
    'case_ii':  'Case ii: Sacc C&S (pooled)',
    'case_iii': 'Case iii: Sacc C&S (vert)',
    'case_iv':  'Case iv: Stim-C(horiz) vs Sacc-S(horiz)',
    'case_v':   'Case v: Stim-C(pool) vs Sacc-S(pool)',
    'case_vi':  'Case vi: Stim-C(vert) vs Sacc-S(horiz)',
    'case_vii': 'Case vii: Sacc-C(vert) vs Sacc-S(horiz)',
}

CASE_COLORS = {
    'case_i':   '#3498db',   # blue
    'case_ii':  '#2ecc71',   # green
    'case_iii': '#1abc9c',   # teal
    'case_iv':  '#e74c3c',   # red
    'case_v':   '#9b59b6',   # purple
    'case_vi':  '#f39c12',   # orange
    'case_vii': '#e67e22',   # dark orange
}

# Result file locations — maps (case_tag, filter_tag, null_method) to (base_dir, prefix)
# Same-alignment cases → out[_nofilter]/sacc/alignment/{tag}/
#   - cov null:     axis_cov_{sid}.json
#   - shuffle null: axis_shuffle_{sid}.json
# Cross-alignment cases → out[_nofilter]/cross_alignment/{tag}/
#   - cov null:     cross_{tag}_{sid}.json
#   - shuffle null: cross_shuffle_{tag}_{sid}.json
def _case_configs(null_method: str):
    """Build mapping from case tags to result directories for a given null method."""
    if null_method not in ("cov", "shuffle"):
        raise ValueError(f"null_method must be 'cov' or 'shuffle', got {null_method!r}")
    configs = {}
    for filter_tag in ["correctonly", "alltrials"]:
        out_root = "out" if filter_tag == "correctonly" else "out_nofilter"
        tag_prefix = "tight2_"
        # Same-alignment (sacc)
        for case_key in ["case_i", "case_ii", "case_iii"]:
            tag = f"{tag_prefix}{case_key}_{filter_tag}"
            prefix = "axis_cov_" if null_method == "cov" else "axis_shuffle_"
            configs[(case_key, filter_tag)] = {
                "base": f"{out_root}/sacc/alignment/{tag}",
                "prefix": prefix,
                "type": "same",
            }
        # Cross-alignment and cross-orientation (vii)
        for case_key in ["case_iv", "case_v", "case_vi", "case_vii"]:
            tag = f"{tag_prefix}{case_key}_{filter_tag}"
            prefix = f"cross_{tag}_" if null_method == "cov" else f"cross_shuffle_{tag}_"
            configs[(case_key, filter_tag)] = {
                "base": f"{out_root}/cross_alignment/{tag}",
                "prefix": prefix,
                "type": "cross",
            }
    return configs

# Axes tags for window timing analysis
AXES_INFO = {
    'case_i':   {'C': ('sacc', 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2'),
                 'S': ('sacc', 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2')},
    'case_ii':  {'C': ('sacc', 'axes_peakbin_saccCS-sacc-pooled-20mssw-tight2'),
                 'S': ('sacc', 'axes_peakbin_saccCS-sacc-pooled-20mssw-tight2')},
    'case_iii': {'C': ('sacc', 'axes_peakbin_saccCS-sacc-vertical-20mssw-tight2'),
                 'S': ('sacc', 'axes_peakbin_saccCS-sacc-vertical-20mssw-tight2')},
    'case_iv':  {'C': ('stim', 'axes_peakbin_stimC-stim-horizontal-20mssw-tight2'),
                 'S': ('sacc', 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2')},
    'case_v':   {'C': ('stim', 'axes_peakbin_stimC-stim-pooled-20mssw-tight2'),
                 'S': ('sacc', 'axes_peakbin_saccCS-sacc-pooled-20mssw-tight2')},
    'case_vi':  {'C': ('stim', 'axes_peakbin_stimC-stim-vertical-20mssw-tight2'),
                 'S': ('sacc', 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2')},
    'case_vii': {'C': ('sacc', 'axes_peakbin_saccCS-sacc-vertical-20mssw-tight2'),
                 'S': ('sacc', 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2')},
}

# =============================================================================
# QC THRESHOLD — only include sessions with peak AUC >= threshold for all axes
# =============================================================================
QC_PEAK_THRESHOLD = 0.65

_qc_cache: dict[tuple[str, str], set[str]] = {}  # (case_key, filter_tag) -> set of passing sids


def _get_peak_auc(out_root: Path, align: str, sid: str, tag: str, feature: str) -> float:
    """Get peak decoding AUC for feature (C or S) from axes_summary.json (FEF only)."""
    area = get_fef_area(sid)
    path = out_root / align / sid / "axes" / tag / "axes_summary.json"
    if not path.exists():
        return 0.0
    try:
        with open(path) as f:
            summary = json.load(f)
    except Exception:
        return 0.0
    per_area = summary.get("per_area_results") or {}
    fef = per_area.get(area, {})
    if not fef:
        for a, data in per_area.items():
            if a in ("MFEF", "SFEF", "FEF") and data:
                fef = data
                break
    val = fef.get(f"win{feature}_peak_auc") or fef.get(f"win{feature}_cv_best", 0.0)
    return float(val) if val else 0.0


def get_qc_passed_sessions(case_key: str, filter_tag: str) -> set[str]:
    """Return set of session IDs passing QC for all axes used by a case.

    Checks peak AUC >= QC_PEAK_THRESHOLD for every axis (C, S) in AXES_INFO.
    Results are cached per (case_key, filter_tag).
    """
    key = (case_key, filter_tag)
    if key in _qc_cache:
        return _qc_cache[key]

    if QC_PEAK_THRESHOLD <= 0:
        _qc_cache[key] = None  # type: ignore[assignment]  # None = no filtering
        return None  # type: ignore[return-value]

    axes_info = AXES_INFO.get(case_key)
    if axes_info is None:
        _qc_cache[key] = None  # type: ignore[assignment]
        return None  # type: ignore[return-value]

    nofilter = "_nofilter" if filter_tag == "alltrials" else ""
    out_root = PROJECT / ("out_nofilter" if filter_tag == "alltrials" else "out")

    sacc_dir = out_root / "sacc"
    if not sacc_dir.exists():
        _qc_cache[key] = set()
        return set()

    all_sids = sorted([d.name for d in sacc_dir.iterdir() if d.is_dir() and d.name.isdigit()])
    passed = set()
    for sid in all_sids:
        ok = True
        for feature, (align, base_tag) in axes_info.items():
            tag = base_tag + nofilter
            auc = _get_peak_auc(out_root, align, sid, tag, feature)
            if auc < QC_PEAK_THRESHOLD:
                ok = False
                break
        if ok:
            passed.add(sid)

    _qc_cache[key] = passed
    return passed


# Map temporal orientation to the matching same-alignment case for QC
_TEMPORAL_ORIENT_TO_CASE = {
    "horizontal": "case_i",
    "pooled": "case_ii",
    "vertical": "case_iii",
}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def is_fef_area(area: str) -> bool:
    return area in ["MFEF", "SFEF", "FEF"]

def get_fef_area(sid: str) -> str:
    return "MFEF" if sid.startswith("202") and int(sid[:4]) <= 2021 else "SFEF"

def get_monkey(sid: str) -> str:
    return "M" if sid.startswith("2020") else "S"

def load_case_results(case_key: str, filter_tag: str, null_method: str = "cov") -> list:
    """Load all session JSON results for a case, filtered by QC threshold."""
    cfg = _case_configs(null_method).get((case_key, filter_tag))
    if cfg is None:
        return []
    results_dir = PROJECT / cfg["base"]
    if not results_dir.exists():
        return []

    qc_sids = get_qc_passed_sessions(case_key, filter_tag)

    results = []
    for jf in sorted(results_dir.glob(f"{cfg['prefix']}*.json")):
        try:
            with open(jf) as f:
                data = json.load(f)
            # Filter to FEF only
            if "area" in data and not is_fef_area(data.get("area", "")):
                continue
            # QC filter
            if qc_sids is not None and data.get("sid", "") not in qc_sids:
                continue
            results.append(data)
        except Exception as e:
            print(f"  [warn] Failed to load {jf}: {e}")
    return results


def load_case_stability(case_key: str, filter_tag: str) -> list:
    """Load per-session stability JSONs for a case, filtered by QC threshold."""
    # Base directories match either null_method; use cov config for base path.
    cfg = _case_configs("cov").get((case_key, filter_tag))
    if cfg is None:
        return []
    results_dir = PROJECT / cfg["base"]
    if not results_dir.exists():
        return []

    qc_sids = get_qc_passed_sessions(case_key, filter_tag)
    out = []
    for jf in sorted(results_dir.glob("stability_*.json")):
        try:
            with open(jf) as f:
                data = json.load(f)
            if "area" in data and not is_fef_area(data.get("area", "")):
                continue
            if qc_sids is not None and data.get("sid", "") not in qc_sids:
                continue
            out.append(data)
        except Exception:
            continue
    return out

def summarize_case(results: list) -> dict | None:
    if not results:
        return None
    a_obs = [r["a_obs"] for r in results if "a_obs" in r]
    # Some analyses store p_orth explicitly (cov null), others store p_less (shuffle null).
    p_orth = [r.get("p_orth", r.get("p_less")) for r in results if ("p_orth" in r or "p_less" in r)]
    null_mean = [r["null_mean"] for r in results if "null_mean" in r]
    D_eff = [r["D_eff"] for r in results if "D_eff" in r]
    n = len(results)
    p_orth_f = [p for p in p_orth if p is not None and np.isfinite(p)]
    n_sig = sum(1 for p in p_orth_f if p < 0.05)
    deltas = [r["a_obs"] - r["null_mean"] for r in results if "a_obs" in r and "null_mean" in r]
    return {
        "n_sessions": n, "n_significant": n_sig,
        "pct_significant": 100.0 * n_sig / n if n > 0 else 0,
        "a_obs_mean": np.mean(a_obs), "a_obs_std": np.std(a_obs),
        "p_orth_median": np.median(p_orth_f) if p_orth_f else np.nan,
        "null_mean_mean": np.mean(null_mean), "D_eff_mean": np.mean(D_eff) if D_eff else np.nan,
        "delta_mean": np.mean(deltas), "delta_std": np.std(deltas),
    }

def load_axes_metadata(axes_path: Path) -> dict:
    try:
        d = np.load(axes_path, allow_pickle=True)
        return json.loads(str(d.get('meta', '{}')))
    except Exception:
        return {}

def get_session_rt(sid: str, area: str, out_root: Path) -> float | None:
    cache_path = out_root / "stim" / sid / "caches" / f"area_{area}.npz"
    if not cache_path.exists():
        return None
    try:
        d = np.load(cache_path, allow_pickle=True)
        pt = d['lab_PT_ms']
        valid = pt[np.isfinite(pt) & (pt > 0) & (pt < 1000)]
        return float(np.median(valid)) if len(valid) > 0 else None
    except Exception:
        return None

def load_win_from_summary(out_root: Path, align: str, sid: str, tag: str, win_key: str) -> list | None:
    """Load a selected window (e.g. winC_selected) from axes_summary.json."""
    path = out_root / align / sid / "axes" / tag / "axes_summary.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            summary = json.load(f)
    except Exception:
        return None
    per_area = summary.get("per_area_results") or {}
    area = get_fef_area(sid)
    # Try specific FEF area first
    if area in per_area and per_area[area] and win_key in per_area[area]:
        return per_area[area][win_key]
    # Fallback to any FEF area
    for a, data in per_area.items():
        if is_fef_area(a) and data and win_key in data:
            return data[win_key]
    # Fallback to top-level key (e.g. winC_selected -> winC)
    top_key = win_key.replace("_selected", "")
    return summary.get(top_key)


def load_rt_array(out_root: Path, sid: str) -> np.ndarray | None:
    """Load RT array from sacc cache file, filtered to valid range."""
    area = get_fef_area(sid)
    for alt_area in [area, "MFEF", "MLIP", "SFEF", "SLIP"]:
        cache_path = out_root / "sacc" / sid / "caches" / f"area_{alt_area}.npz"
        if not cache_path.exists():
            continue
        try:
            d = np.load(cache_path, allow_pickle=True)
            if "lab_PT_ms" not in d:
                continue
            rt = d["lab_PT_ms"].astype(float)
            valid = np.isfinite(rt) & (rt > 100) & (rt < 1000)
            rt = rt[valid]
            if len(rt) >= 10:
                return rt
        except Exception:
            continue
    return None


def save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[saved] {path}")

# =============================================================================
# FIGURE FUNCTIONS — alignment_summary/
# =============================================================================

def plot_seven_cases_histogram(results_dict: dict, out_path: Path, title: str):
    """2x4 grid (7 panels + 1 legend) of |cos(θ)| histograms."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes_flat = axes.flatten()

    for idx, case_key in enumerate(CASE_ORDER):
        ax = axes_flat[idx]
        results = results_dict.get(case_key, [])
        if not results:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=12)
            ax.set_title(CASE_LABELS[case_key], fontsize=9)
            ax.set_xlim(0, 1)
            continue

        a_obs = np.array([r["a_obs"] for r in results])
        null_mean = np.array([r["null_mean"] for r in results])
        p_orths = [r.get("p_orth", r.get("p_less", 0.5)) for r in results]
        color = CASE_COLORS[case_key]

        ax.hist(a_obs, bins=12, alpha=0.7, color=color, edgecolor='white', label='Observed')
        ax.axvline(np.mean(a_obs), color=color, linestyle='-', linewidth=2.5)
        ax.axvline(np.mean(null_mean), color='black', linestyle='--', linewidth=2, label='Null mean')

        n_sig = sum(1 for p in p_orths if p < 0.05)
        delta = np.mean(a_obs) - np.mean(null_mean)
        stats = f"|cos|={np.mean(a_obs):.3f}±{np.std(a_obs):.3f}\n"
        stats += f"null={np.mean(null_mean):.3f}\nΔ={delta:.3f}\n"
        stats += f"Sig: {n_sig}/{len(p_orths)}"
        ax.text(0.98, 0.98, stats, transform=ax.transAxes, va='top', ha='right', fontsize=8,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
        ax.set_xlabel("|cos(θ)|", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title(CASE_LABELS[case_key], fontsize=9, fontweight='bold')
        ax.legend(loc='upper left', fontsize=7)
        ax.set_xlim(0, max(0.6, np.max(a_obs) * 1.1))

    # Use last panel for legend/info
    ax_leg = axes_flat[7]
    ax_leg.axis('off')
    legend_text = "TIGHTENED PARAMETERS:\n"
    legend_text += "Sacc: [-150, 0] ms\nStim: [0, 200] ms\nMax len: 200 ms\n\n"
    legend_text += "Cases i-iii: Same-alignment\n(both C & S sacc-aligned)\n\n"
    legend_text += "Cases iv-vi: Cross-alignment\n(stim-C vs sacc-S)\n\n"
    legend_text += "Case vii: Cross-orientation\n(sacc-C vert vs sacc-S horiz)"
    ax_leg.text(0.1, 0.95, legend_text, transform=ax_leg.transAxes, va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_fig(fig, out_path)


def plot_obs_vs_null_scatter(results_dict: dict, out_path: Path, title: str):
    """Scatter plot: observed vs null for all 7 cases."""
    fig, ax = plt.subplots(figsize=(10, 8))
    all_obs, all_null = [], []

    for case_key in CASE_ORDER:
        results = results_dict.get(case_key, [])
        if not results:
            continue
        a_obs = np.array([r["a_obs"] for r in results])
        null_mean = np.array([r["null_mean"] for r in results])
        color = CASE_COLORS[case_key]
        ax.scatter(null_mean, a_obs, c=color, s=60, alpha=0.7, edgecolors='k',
                   linewidths=0.5, label=CASE_LABELS[case_key])
        ax.scatter([np.mean(null_mean)], [np.mean(a_obs)], c=color, s=200,
                   marker='*', edgecolors='k', linewidths=1.5, zorder=10)
        all_obs.extend(a_obs); all_null.extend(null_mean)

    if all_obs:
        lim = [0, max(max(all_null), max(all_obs)) * 1.1]
        ax.plot(lim, lim, 'k--', alpha=0.5, linewidth=2, label='y=x')
        ax.set_xlim(lim); ax.set_ylim(lim)

    ax.set_xlabel('Null mean |cos(θ)|', fontsize=14)
    ax.set_ylabel('Observed |cos(θ)|', fontsize=14)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig(fig, out_path)


def plot_cos_comparison_boxplot(results_dict: dict, out_path: Path, title: str):
    """Box plot comparing |cos(θ)| across all 7 cases."""
    fig, ax = plt.subplots(figsize=(16, 7))
    positions_obs, positions_null = [], []
    data_obs, data_null = [], []
    colors_list, labels = [], []

    pos = 1
    for case_key in CASE_ORDER:
        results = results_dict.get(case_key, [])
        if not results:
            pos += 3; continue
        a_obs = [r["a_obs"] for r in results]
        null_mean = [r["null_mean"] for r in results]
        data_null.append(null_mean); data_obs.append(a_obs)
        positions_null.append(pos); positions_obs.append(pos + 1)
        colors_list.append(CASE_COLORS[case_key])
        labels.append(CASE_LABELS[case_key])
        pos += 3

    bp_null = ax.boxplot(data_null, positions=positions_null, widths=0.6,
                         patch_artist=True, showfliers=False)
    for patch in bp_null['boxes']:
        patch.set_facecolor('lightgray'); patch.set_alpha(0.7)

    bp_obs = ax.boxplot(data_obs, positions=positions_obs, widths=0.6,
                        patch_artist=True, showfliers=False)
    for patch, color in zip(bp_obs['boxes'], colors_list):
        patch.set_facecolor(color); patch.set_alpha(0.7)

    rng = np.random.default_rng(42)
    for i, (pn, po, dn, do) in enumerate(zip(positions_null, positions_obs, data_null, data_obs)):
        jn = rng.uniform(-0.15, 0.15, len(dn))
        jo = rng.uniform(-0.15, 0.15, len(do))
        ax.scatter(pn + jn, dn, c='gray', s=20, alpha=0.5, zorder=5)
        ax.scatter(po + jo, do, c=colors_list[i], s=20, alpha=0.7, zorder=5, edgecolors='k', linewidths=0.3)
        for j in range(len(dn)):
            ax.plot([pn, po], [dn[j], do[j]], 'k-', alpha=0.15, linewidth=0.5)

    tick_pos = [(pn + po) / 2 for pn, po in zip(positions_null, positions_obs)]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([l.split(':')[0].replace('Case ', '') for l in labels], fontsize=11)
    ax.set_ylabel('|cos(θ)|', fontsize=14)
    ax.set_xlabel('Case', fontsize=14)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, max([max(d) for d in data_obs + data_null]) * 1.1)
    ax.legend(['Null', 'Observed'], loc='upper right', fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)

    # Separator line between same-align (i-iii) and cross-align (iv-vii)
    if len(CASE_ORDER) > 3 and len(positions_null) > 3:
        sep_x = (positions_obs[2] + positions_null[3]) / 2
        ax.axvline(x=sep_x, color='black', linestyle=':', alpha=0.3)
    plt.tight_layout()
    save_fig(fig, out_path)


def plot_summary_bar_chart(results_dict: dict, out_path: Path, title: str):
    """Bar chart: mean |cos(θ)| and % significant for all 7 cases."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    case_names, a_obs_means, a_obs_sems, null_means_list = [], [], [], []
    delta_means, pct_sig_list, colors_list = [], [], []

    for case_key in CASE_ORDER:
        results = results_dict.get(case_key, [])
        if not results:
            continue
        a_obs = np.array([r["a_obs"] for r in results])
        null_mean = np.array([r["null_mean"] for r in results])
        p_orths = [r.get("p_orth", r.get("p_less", 0.5)) for r in results]
        case_names.append(CASE_LABELS[case_key].split(':')[0])
        a_obs_means.append(np.mean(a_obs))
        a_obs_sems.append(np.std(a_obs) / np.sqrt(len(a_obs)))
        null_means_list.append(np.mean(null_mean))
        delta_means.append(np.mean(a_obs - null_mean))
        pct_sig_list.append(100 * sum(1 for p in p_orths if p < 0.05) / len(p_orths))
        colors_list.append(CASE_COLORS[case_key])

    x = np.arange(len(case_names))
    w = 0.35
    ax1.bar(x - w/2, null_means_list, w, label='Null', color='lightgray', edgecolor='k')
    ax1.bar(x + w/2, a_obs_means, w, label='Observed', color=colors_list,
            edgecolor='k', yerr=a_obs_sems, capsize=3)
    ax1.set_ylabel('Mean |cos(θ)|', fontsize=12)
    ax1.set_xticks(x); ax1.set_xticklabels(case_names, fontsize=9, rotation=45, ha='right')
    ax1.set_title('Mean Observed vs Null |cos(θ)|', fontsize=12, fontweight='bold')
    ax1.legend(); ax1.grid(True, axis='y', alpha=0.3)
    for bar, delta in zip(ax1.patches[len(case_names):], delta_means):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'Δ={delta:.3f}', ha='center', va='bottom', fontsize=7, color='darkred')

    bars = ax2.bar(x, pct_sig_list, width=0.6, color=colors_list, edgecolor='k')
    ax2.axhline(5, color='red', linestyle='--', alpha=0.7, label='5% chance')
    ax2.set_ylabel('% Sessions p_orth < 0.05', fontsize=12)
    ax2.set_xticks(x); ax2.set_xticklabels(case_names, fontsize=9, rotation=45, ha='right')
    ax2.set_title('Sessions More Orthogonal Than Chance', fontsize=12, fontweight='bold')
    ax2.legend(); ax2.set_ylim(0, 100); ax2.grid(True, axis='y', alpha=0.3)
    for bar, pct in zip(bars, pct_sig_list):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f'{pct:.0f}%',
                 ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_fig(fig, out_path)


def plot_alignment_vs_stability(filter_tag: str, out_path: Path):
    """Scatter: observed alignment vs split-half alignment stability, all 7 cases."""
    label = "Correct Only" if filter_tag == "correctonly" else "All Trials"
    fig, ax = plt.subplots(figsize=(10, 7))

    # Use covariance-null results for the observed alignment values (a_obs)
    for case_key in CASE_ORDER:
        align_res = load_case_results(case_key, filter_tag, null_method="cov")
        stab_res = load_case_stability(case_key, filter_tag)
        if not align_res or not stab_res:
            continue

        a_by_sid = {r["sid"]: r.get("a_obs") for r in align_res if "sid" in r and "a_obs" in r}
        s_by_sid = {r["sid"]: r.get("align_split_half_mean") for r in stab_res if "sid" in r}

        xs, ys = [], []
        for sid, a in a_by_sid.items():
            s = s_by_sid.get(sid)
            if a is None or s is None:
                continue
            if not (np.isfinite(a) and np.isfinite(s)):
                continue
            xs.append(a)
            ys.append(s)

        if not xs:
            continue

        ax.scatter(xs, ys, s=70, alpha=0.7, c=CASE_COLORS[case_key],
                   edgecolors="k", linewidths=0.4, label=CASE_LABELS[case_key])

    ax.set_xlabel("Observed |cos(θ)| (from cov-null runs)", fontsize=12)
    ax.set_ylabel("Split-half stability of |cos(θ)| (mean)", fontsize=12)
    ax.set_title(f"Alignment vs Stability — Tightened ({label})", fontsize=13, fontweight="bold")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    save_fig(fig, out_path)


# =============================================================================
# FIGURE FUNCTIONS — window_comparison/
# =============================================================================

def plot_cs_window_per_case(case_key: str, filter_tag: str, out_root: Path, figs_dir: Path):
    """Horizontal bar chart of per-session C & S windows for one case."""
    axes_info = AXES_INFO.get(case_key)
    if axes_info is None:
        return

    nofilter = "_nofilter" if filter_tag == "alltrials" else ""
    sessions = sorted([d.name for d in (PROJECT / "out" / "sacc").iterdir()
                        if d.is_dir() and d.name.isdigit()]) if (PROJECT / "out" / "sacc").exists() else []

    qc_sids = get_qc_passed_sessions(case_key, filter_tag)

    rows = []
    for sid in sessions:
        if qc_sids is not None and sid not in qc_sids:
            continue
        area = get_fef_area(sid)
        rt = get_session_rt(sid, area, PROJECT / "out")
        for feat, (align, base_tag) in axes_info.items():
            tag = base_tag + nofilter
            axes_path = out_root / align / sid / "axes" / tag / f"axes_{area}.npz"
            meta = load_axes_metadata(axes_path)
            if not meta:
                continue
            key = f"win{feat}_selected"
            win = meta.get(key)
            if win:
                rows.append({"sid": sid, "feature": feat, "align": align,
                             "win_start_ms": win[0]*1000, "win_end_ms": win[1]*1000,
                             "rt_ms": rt if rt else np.nan})

    if not rows:
        return
    df = pd.DataFrame(rows)
    unique_sids = sorted(df['sid'].unique())
    n = len(unique_sids)

    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.4)))
    for row_idx, sid in enumerate(unique_sids):
        sd = df[df['sid'] == sid]
        rt_val = sd['rt_ms'].iloc[0] if not np.isnan(sd['rt_ms'].iloc[0]) else None
        for _, r in sd.iterrows():
            color = '#e74c3c' if r['feature'] == 'C' else '#3498db'
            offset = 0.15 if r['feature'] == 'S' else -0.15
            label = f"{r['feature']} ({r['align']})" if row_idx == 0 else None
            ax.barh(row_idx + offset, r['win_end_ms'] - r['win_start_ms'],
                    left=r['win_start_ms'], height=0.25, color=color, alpha=0.7,
                    label=label, edgecolor='white', linewidth=0.5)

    orient_map = {'case_i': 'horiz', 'case_ii': 'pooled', 'case_iii': 'vert',
                  'case_iv': 'horiz', 'case_v': 'pooled', 'case_vi': 'vert→horiz',
                  'case_vii': 'vert→horiz'}
    ax.set_yticks(range(n))
    ax.set_yticklabels(unique_sids, fontsize=7)
    ax.set_xlabel('Time (ms relative to alignment event)', fontsize=11)
    ax.set_title(f"Selected Windows — {CASE_LABELS[case_key]} ({orient_map.get(case_key,'')}, {filter_tag})", fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    save_fig(fig, figs_dir / f"CS_window_{case_key}_{filter_tag}.pdf")


def plot_window_absolute_timeline(filter_tag: str, out_root: Path, figs_dir: Path):
    """All-sessions window comparison on stimulus-aligned absolute timeline.
    
    Shows stim-C (red, fixed) vs sacc-S (blue, varies with RT) for Case vi.
    """
    nofilter = "_nofilter" if filter_tag == "alltrials" else ""
    stim_tag = f"axes_peakbin_stimC-stim-vertical-20mssw-tight2{nofilter}"
    sacc_tag = f"axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2{nofilter}"

    sessions = sorted([d.name for d in (out_root / "sacc").iterdir()
                        if d.is_dir() and d.name.isdigit()]) if (out_root / "sacc").exists() else []

    qc_sids = get_qc_passed_sessions('case_vi', filter_tag)

    all_data = []
    for sid in sessions:
        if qc_sids is not None and sid not in qc_sids:
            continue
        area = get_fef_area(sid)
        # Load stim C window
        stim_path = out_root / "stim" / sid / "axes" / stim_tag / "axes_summary.json"
        sacc_path = out_root / "sacc" / sid / "axes" / sacc_tag / "axes_summary.json"
        if not stim_path.exists() or not sacc_path.exists():
            continue

        with open(stim_path) as f:
            stim_sum = json.load(f)
        with open(sacc_path) as f:
            sacc_sum = json.load(f)

        per_area = stim_sum.get("per_area_results") or {}
        fef = area if area in per_area else next((a for a in per_area if is_fef_area(a)), None)
        stim_winC = per_area.get(fef, {}).get("winC_selected") if fef else stim_sum.get("winC")
        per_area_s = sacc_sum.get("per_area_results") or {}
        fef_s = area if area in per_area_s else next((a for a in per_area_s if is_fef_area(a)), None)
        sacc_winS = per_area_s.get(fef_s, {}).get("winS_selected") if fef_s else sacc_sum.get("winS")

        if stim_winC is None or sacc_winS is None:
            continue

        # Load RT
        cache_path = out_root / "sacc" / sid / "caches" / f"area_{area}.npz"
        if not cache_path.exists():
            continue
        try:
            c = np.load(cache_path, allow_pickle=True)
            rt = c["lab_PT_ms"].astype(float)
            valid = np.isfinite(rt) & (rt > 100) & (rt < 1000)
            rt = rt[valid]
        except Exception:
            continue
        if len(rt) < 10:
            continue

        stim_C_ms = [stim_winC[0]*1000, stim_winC[1]*1000]
        sacc_S_ms = [sacc_winS[0]*1000, sacc_winS[1]*1000]
        rt_med = np.median(rt)
        rt_q10, rt_q90 = np.percentile(rt, [10, 90])

        all_data.append({
            "sid": sid,
            "stim_C_ms": stim_C_ms,
            "sacc_S_abs_median": [rt_med + sacc_S_ms[0], rt_med + sacc_S_ms[1]],
            "sacc_S_abs_q10": [rt_q10 + sacc_S_ms[0], rt_q10 + sacc_S_ms[1]],
            "sacc_S_abs_q90": [rt_q90 + sacc_S_ms[0], rt_q90 + sacc_S_ms[1]],
            "rt_median": rt_med,
        })

    if not all_data:
        return

    all_data.sort(key=lambda x: x["rt_median"])
    n = len(all_data)

    fig, ax = plt.subplots(figsize=(12, max(8, n * 0.4)))
    for i, r in enumerate(all_data):
        y = i * 2
        s, e = r["stim_C_ms"]
        ax.add_patch(plt.Rectangle((s, y + 0.2), e - s, 0.6,
                     facecolor='red', edgecolor='darkred', alpha=0.7))
        sq10, sq90e = r["sacc_S_abs_q10"][0], r["sacc_S_abs_q90"][1]
        ax.add_patch(plt.Rectangle((sq10, y - 0.8), sq90e - sq10, 0.6,
                     facecolor='blue', alpha=0.15))
        sm_s, sm_e = r["sacc_S_abs_median"]
        ax.add_patch(plt.Rectangle((sm_s, y - 0.8), sm_e - sm_s, 0.6,
                     facecolor='blue', edgecolor='darkblue', alpha=0.7))
        ax.text(-40, y, r["sid"], fontsize=7, ha='right', va='center')

    mean_rt = np.mean([r["rt_median"] for r in all_data])
    ax.axvline(0, color='orange', linewidth=2, label='Stimulus onset')
    ax.axvline(mean_rt, color='purple', linestyle='--', linewidth=2,
               label=f'Mean saccade (~{mean_rt:.0f}ms)')
    ax.legend(handles=[
        mpatches.Patch(color='red', alpha=0.7, label='Stim-C (case vi)'),
        mpatches.Patch(color='blue', alpha=0.7, label='Sacc-S (median RT)'),
        mpatches.Patch(color='blue', alpha=0.15, label='Sacc-S RT range (10-90%)')
    ], loc='upper right', fontsize=9)
    ax.set_xlim(-60, 500); ax.set_ylim(-1.5, n * 2); ax.set_yticks([])
    ax.set_xlabel("Time from Stimulus Onset (ms)")
    ax.set_title(f"Window Positions on Absolute Timeline — Case vi ({filter_tag})")
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    save_fig(fig, figs_dir / f"window_absolute_timeline_{filter_tag}.pdf")


# =============================================================================
# DUAL-TIMELINE WINDOW FIGURES
# =============================================================================

# Case configs for dual-timeline plots
# Same-alignment cases: both C & S are sacc-aligned
SAME_ALIGN_WINDOW_CASES = [
    {
        'case_key': 'case_i',
        'title_base': 'Case i: Sacc-C & Sacc-S (Horizontal)',
        'C_tag': 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2',
        'S_tag': 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2',
        'same_summary': True,
    },
    {
        'case_key': 'case_ii',
        'title_base': 'Case ii: Sacc-C & Sacc-S (Pooled)',
        'C_tag': 'axes_peakbin_saccCS-sacc-pooled-20mssw-tight2',
        'S_tag': 'axes_peakbin_saccCS-sacc-pooled-20mssw-tight2',
        'same_summary': True,
    },
    {
        'case_key': 'case_iii',
        'title_base': 'Case iii: Sacc-C & Sacc-S (Vertical)',
        'C_tag': 'axes_peakbin_saccCS-sacc-vertical-20mssw-tight2',
        'S_tag': 'axes_peakbin_saccCS-sacc-vertical-20mssw-tight2',
        'same_summary': True,
    },
    {
        'case_key': 'case_vii',
        'title_base': 'Case vii: Sacc-C(vert) & Sacc-S(horiz)',
        'C_tag': 'axes_peakbin_saccCS-sacc-vertical-20mssw-tight2',
        'S_tag': 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2',
        'same_summary': False,
    },
]

# Cross-alignment cases: C stim-aligned, S sacc-aligned
CROSS_ALIGN_WINDOW_CASES = [
    {
        'case_key': 'case_iv',
        'title_base': 'Case iv: Stim-C(horiz) & Sacc-S(horiz)',
        'C_tag': 'axes_peakbin_stimC-stim-horizontal-20mssw-tight2',
        'S_tag': 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2',
    },
    {
        'case_key': 'case_v',
        'title_base': 'Case v: Stim-C(pool) & Sacc-S(pool)',
        'C_tag': 'axes_peakbin_stimC-stim-pooled-20mssw-tight2',
        'S_tag': 'axes_peakbin_saccCS-sacc-pooled-20mssw-tight2',
    },
    {
        'case_key': 'case_vi',
        'title_base': 'Case vi: Stim-C(vert) & Sacc-S(horiz)',
        'C_tag': 'axes_peakbin_stimC-stim-vertical-20mssw-tight2',
        'S_tag': 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2',
    },
]


def _get_sessions(out_root: Path) -> list[str]:
    """Get list of session IDs from the sacc directory."""
    sacc_dir = out_root / "sacc"
    if not sacc_dir.exists():
        return []
    return sorted([d.name for d in sacc_dir.iterdir() if d.is_dir() and d.name.isdigit()])


def plot_same_align_stim_timeline(case_info: dict, filter_tag: str, out_root: Path, figs_dir: Path):
    """Same-alignment cases (both sacc-aligned) plotted on stimulus-onset timeline.

    Both C and S windows are converted from sacc-time to stim-time via RT.
    Each window gets RT variability shading (10–90 percentile).
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    nofilter = "_nofilter" if filter_tag == "alltrials" else ""
    c_tag = case_info['C_tag'] + nofilter
    s_tag = case_info['S_tag'] + nofilter

    sessions = _get_sessions(out_root)
    qc_sids = get_qc_passed_sessions(case_info['case_key'], filter_tag)
    session_data = []

    for sid in sessions:
        if qc_sids is not None and sid not in qc_sids:
            continue
        # Load C window
        if case_info['same_summary']:
            win_C = load_win_from_summary(out_root, 'sacc', sid, c_tag, 'winC_selected')
            win_S = load_win_from_summary(out_root, 'sacc', sid, c_tag, 'winS_selected')
        else:
            win_C = load_win_from_summary(out_root, 'sacc', sid, c_tag, 'winC_selected')
            win_S = load_win_from_summary(out_root, 'sacc', sid, s_tag, 'winS_selected')

        if win_C is None or win_S is None:
            continue

        rt = load_rt_array(out_root, sid)
        if rt is None:
            continue

        win_C_ms = [win_C[0] * 1000, win_C[1] * 1000]
        win_S_ms = [win_S[0] * 1000, win_S[1] * 1000]
        rt_median = np.median(rt)
        rt_q10, rt_q90 = np.percentile(rt, [10, 90])

        # Convert sacc → stim: stim_time = sacc_time + RT
        session_data.append({
            "sid": sid,
            "win_C_stim_median": [rt_median + win_C_ms[0], rt_median + win_C_ms[1]],
            "win_C_stim_q10": [rt_q10 + win_C_ms[0], rt_q10 + win_C_ms[1]],
            "win_C_stim_q90": [rt_q90 + win_C_ms[0], rt_q90 + win_C_ms[1]],
            "win_S_stim_median": [rt_median + win_S_ms[0], rt_median + win_S_ms[1]],
            "win_S_stim_q10": [rt_q10 + win_S_ms[0], rt_q10 + win_S_ms[1]],
            "win_S_stim_q90": [rt_q90 + win_S_ms[0], rt_q90 + win_S_ms[1]],
            "rt_median": rt_median,
        })

    if not session_data:
        return
    session_data.sort(key=lambda x: x["rt_median"])
    n = len(session_data)

    fig, ax = plt.subplots(figsize=(14, max(8, n * 0.4)))
    y_positions = np.arange(n) * 2

    for i, r in enumerate(session_data):
        y = y_positions[i]

        # C window (blue) on stim timeline
        c_start, c_end = r["win_C_stim_median"]
        ax.add_patch(plt.Rectangle((c_start, y + 0.2), c_end - c_start, 0.5,
                                   facecolor='blue', alpha=0.7, edgecolor='darkblue', linewidth=1))
        # C RT variability
        ax.plot([r["win_C_stim_q10"][0], r["win_C_stim_q90"][1]], [y + 0.45, y + 0.45],
                color='blue', alpha=0.25, linewidth=6, solid_capstyle='butt')

        # S window (green) on stim timeline
        s_start, s_end = r["win_S_stim_median"]
        ax.add_patch(plt.Rectangle((s_start, y + 0.9), s_end - s_start, 0.5,
                                   facecolor='green', alpha=0.7, edgecolor='darkgreen', linewidth=1))
        # S RT variability
        ax.plot([r["win_S_stim_q10"][0], r["win_S_stim_q90"][1]], [y + 1.15, y + 1.15],
                color='green', alpha=0.25, linewidth=6, solid_capstyle='butt')

        ax.text(-45, y + 0.7, f"{r['sid']} RT={r['rt_median']:.0f}", fontsize=7, va='center', ha='left')

    ax.axvline(0, color='green', linestyle='--', linewidth=2, alpha=0.7, label='Stim onset')
    ax.set_xlim(-50, 500)
    ax.set_xlabel("Time from Stimulus Onset (ms)")
    legend_elements = [
        Patch(facecolor='blue', alpha=0.7, edgecolor='darkblue', label='C window (sacc→stim, median RT)'),
        Patch(facecolor='green', alpha=0.7, edgecolor='darkgreen', label='S window (sacc→stim, median RT)'),
        Line2D([0], [0], color='blue', alpha=0.25, linewidth=6, label='C window RT range (10-90%)'),
        Line2D([0], [0], color='green', alpha=0.25, linewidth=6, label='S window RT range (10-90%)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8)
    ax.set_ylim(-1, n * 2)
    ax.set_yticks([])
    ax.set_title(f"{case_info['title_base']} → Stim Timeline\n({filter_tag})")
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    save_fig(fig, figs_dir / f"CS_window_{case_info['case_key']}_stimaligned_{filter_tag}.pdf")


def plot_cross_stim_timeline(case_info: dict, filter_tag: str, out_root: Path, figs_dir: Path):
    """Cross-alignment cases on stimulus-onset timeline.

    C is stim-aligned (plotted directly), S is sacc-aligned (converted via RT).
    S gets RT variability shading.
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    nofilter = "_nofilter" if filter_tag == "alltrials" else ""
    c_tag = case_info['C_tag'] + nofilter
    s_tag = case_info['S_tag'] + nofilter

    sessions = _get_sessions(out_root)
    qc_sids = get_qc_passed_sessions(case_info['case_key'], filter_tag)
    session_data = []

    for sid in sessions:
        if qc_sids is not None and sid not in qc_sids:
            continue
        win_C = load_win_from_summary(out_root, 'stim', sid, c_tag, 'winC_selected')
        win_S = load_win_from_summary(out_root, 'sacc', sid, s_tag, 'winS_selected')

        if win_C is None or win_S is None:
            continue

        rt = load_rt_array(out_root, sid)
        if rt is None:
            continue

        win_C_ms = [win_C[0] * 1000, win_C[1] * 1000]
        win_S_ms = [win_S[0] * 1000, win_S[1] * 1000]
        rt_median = np.median(rt)
        rt_q10, rt_q90 = np.percentile(rt, [10, 90])

        # S: sacc → stim: stim_time = sacc_time + RT
        session_data.append({
            "sid": sid,
            "win_C_ms": win_C_ms,  # already stim-aligned
            "win_S_stim_median": [rt_median + win_S_ms[0], rt_median + win_S_ms[1]],
            "win_S_stim_q10": [rt_q10 + win_S_ms[0], rt_q10 + win_S_ms[1]],
            "win_S_stim_q90": [rt_q90 + win_S_ms[0], rt_q90 + win_S_ms[1]],
            "rt_median": rt_median,
        })

    if not session_data:
        return
    session_data.sort(key=lambda x: x["rt_median"])
    n = len(session_data)

    fig, ax = plt.subplots(figsize=(14, max(8, n * 0.4)))
    y_positions = np.arange(n) * 2

    for i, r in enumerate(session_data):
        y = y_positions[i]

        # C window (red) — stim-aligned, fixed
        c_start, c_end = r["win_C_ms"]
        ax.add_patch(plt.Rectangle((c_start, y + 0.2), c_end - c_start, 0.6,
                                   facecolor='red', alpha=0.7, edgecolor='darkred', linewidth=1))

        # S window (blue) — sacc → stim via median RT
        s_start, s_end = r["win_S_stim_median"]
        ax.add_patch(plt.Rectangle((s_start, y + 0.8), s_end - s_start, 0.6,
                                   facecolor='blue', alpha=0.7, edgecolor='darkblue', linewidth=1))
        # S RT variability
        ax.plot([r["win_S_stim_q10"][0], r["win_S_stim_q90"][1]], [y + 1.1, y + 1.1],
                color='blue', alpha=0.3, linewidth=8, solid_capstyle='butt')

        ax.text(-75, y + 0.7, f"{r['sid']} RT={r['rt_median']:.0f}", fontsize=7, va='center', ha='left')

    ax.axvline(0, color='green', linestyle='--', linewidth=2, alpha=0.7, label='Stim onset')
    ax.set_xlim(-80, 500)
    ax.set_xlabel("Time from Stimulus Onset (ms)")
    legend_elements = [
        Patch(facecolor='red', alpha=0.7, edgecolor='darkred', label='C window (stim-aligned)'),
        Patch(facecolor='blue', alpha=0.7, edgecolor='darkblue', label='S window (sacc→stim, median RT)'),
        Line2D([0], [0], color='blue', alpha=0.3, linewidth=8, label='S window RT range (10-90%)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    ax.set_ylim(-1, n * 2)
    ax.set_yticks([])
    ax.set_title(f"{case_info['title_base']} → Stim Timeline\n({filter_tag})")
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    save_fig(fig, figs_dir / f"CS_window_{case_info['case_key']}_stimaligned_{filter_tag}.pdf")


def plot_cross_sacc_timeline(case_info: dict, filter_tag: str, out_root: Path, figs_dir: Path):
    """Cross-alignment cases on saccade-onset timeline.

    S is sacc-aligned (plotted directly), C is stim-aligned (converted via RT).
    C gets RT variability shading.
    sacc_time = stim_time - RT
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    nofilter = "_nofilter" if filter_tag == "alltrials" else ""
    c_tag = case_info['C_tag'] + nofilter
    s_tag = case_info['S_tag'] + nofilter

    sessions = _get_sessions(out_root)
    qc_sids = get_qc_passed_sessions(case_info['case_key'], filter_tag)
    session_data = []

    for sid in sessions:
        if qc_sids is not None and sid not in qc_sids:
            continue
        win_C = load_win_from_summary(out_root, 'stim', sid, c_tag, 'winC_selected')
        win_S = load_win_from_summary(out_root, 'sacc', sid, s_tag, 'winS_selected')

        if win_C is None or win_S is None:
            continue

        rt = load_rt_array(out_root, sid)
        if rt is None:
            continue

        win_C_ms = [win_C[0] * 1000, win_C[1] * 1000]
        win_S_ms = [win_S[0] * 1000, win_S[1] * 1000]
        rt_median = np.median(rt)
        rt_q10, rt_q90 = np.percentile(rt, [10, 90])

        # C: stim → sacc: sacc_time = stim_time - RT
        # q90 RT → earliest sacc time, q10 RT → latest sacc time
        session_data.append({
            "sid": sid,
            "win_S_ms": win_S_ms,  # already sacc-aligned
            "win_C_sacc_median": [win_C_ms[0] - rt_median, win_C_ms[1] - rt_median],
            "win_C_sacc_q10": [win_C_ms[0] - rt_q90, win_C_ms[1] - rt_q90],   # q90 RT → earliest
            "win_C_sacc_q90": [win_C_ms[0] - rt_q10, win_C_ms[1] - rt_q10],   # q10 RT → latest
            "rt_median": rt_median,
        })

    if not session_data:
        return
    session_data.sort(key=lambda x: x["rt_median"])
    n = len(session_data)

    fig, ax = plt.subplots(figsize=(14, max(8, n * 0.4)))
    y_positions = np.arange(n) * 2

    for i, r in enumerate(session_data):
        y = y_positions[i]

        # C window (red) — stim → sacc via median RT
        c_start, c_end = r["win_C_sacc_median"]
        ax.add_patch(plt.Rectangle((c_start, y + 0.2), c_end - c_start, 0.5,
                                   facecolor='red', alpha=0.7, edgecolor='darkred', linewidth=1))
        # C RT variability
        ax.plot([r["win_C_sacc_q10"][0], r["win_C_sacc_q90"][1]], [y + 0.45, y + 0.45],
                color='red', alpha=0.25, linewidth=6, solid_capstyle='butt')

        # S window (green) — already sacc-aligned
        s_start, s_end = r["win_S_ms"]
        ax.add_patch(plt.Rectangle((s_start, y + 0.9), s_end - s_start, 0.5,
                                   facecolor='green', alpha=0.7, edgecolor='darkgreen', linewidth=1))

        ax.text(-295, y + 0.7, f"{r['sid']} RT={r['rt_median']:.0f}", fontsize=7, va='center', ha='left')

    ax.axvline(0, color='purple', linestyle='--', linewidth=2, alpha=0.7, label='Saccade onset')
    ax.set_xlim(-300, 200)
    ax.set_xlabel("Time from Saccade Onset (ms)")
    legend_elements = [
        Patch(facecolor='red', alpha=0.7, edgecolor='darkred', label='C window (stim→sacc, median RT)'),
        Patch(facecolor='green', alpha=0.7, edgecolor='darkgreen', label='S window (sacc-aligned)'),
        Line2D([0], [0], color='red', alpha=0.25, linewidth=6, label='C window RT range (10-90%)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8)
    ax.set_ylim(-1, n * 2)
    ax.set_yticks([])
    ax.set_title(f"{case_info['title_base']} → Sacc Timeline\n({filter_tag})")
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    save_fig(fig, figs_dir / f"CS_window_{case_info['case_key']}_saccaligned_{filter_tag}.pdf")


# =============================================================================
# FIGURE FUNCTIONS — temporal/
# =============================================================================

def plot_temporal_alignment(filter_tag: str, figs_dir: Path):
    """Generate temporal alignment curves for tightened axes."""
    out_root = PROJECT / "out" if filter_tag == "correctonly" else PROJECT / "out_nofilter"
    ORIENT_COLORS = {"horizontal": "#3498db", "pooled": "#2ecc71", "vertical": "#9b59b6"}

    all_orient_results = {}
    for orient in ["horizontal", "pooled", "vertical"]:
        tag = f"tight2_temporal_alignment_{orient}_{filter_tag}"
        results_dir = out_root / "temporal_alignment" / tag
        if not results_dir.exists():
            all_orient_results[orient] = []
            continue
        # QC filter: use the matching same-alignment case
        qc_case = _TEMPORAL_ORIENT_TO_CASE.get(orient)
        qc_sids = get_qc_passed_sessions(qc_case, filter_tag) if qc_case else None
        results = []
        for jf in sorted(results_dir.glob("temporal_*.json")):
            try:
                with open(jf) as f:
                    data = json.load(f)
                if not is_fef_area(data.get("area", "")):
                    continue
                if qc_sids is not None and data.get("sid", "") not in qc_sids:
                    continue
                results.append(data)
            except Exception:
                pass
        all_orient_results[orient] = results

    SESSION_COLORS = plt.cm.tab20(np.linspace(0, 1, 24))

    # Individual figures per orientation
    for orient, results in all_orient_results.items():
        if not results:
            continue
        fig, ax = plt.subplots(figsize=(12, 8))
        session_groups = defaultdict(list)
        for r in results:
            session_groups[r["sid"]].append(r)

        all_a, all_t, null_means_t = [], [], []
        for i, (sid, sr) in enumerate(sorted(session_groups.items())):
            color = SESSION_COLORS[i % len(SESSION_COLORS)]
            for r in sr:
                times = np.array(r["window_centers_ms"])
                aligns = np.array(r["alignments"])
                ax.plot(times, aligns, color=color, alpha=0.7, linewidth=1.5,
                        label=sid if r == sr[0] else None)
                all_a.extend(aligns); all_t.extend(times)
                if "null_mean" in r and r["null_mean"] is not None:
                    null_means_t.append(r["null_mean"])

        # Mean curve
        if all_t:
            bins = np.arange(-350, 201, 20)
            mt, ma = [], []
            for t in bins:
                mask = (np.array(all_t) >= t - 10) & (np.array(all_t) < t + 10)
                if np.any(mask):
                    mt.append(t); ma.append(np.mean(np.array(all_a)[mask]))
            if mt:
                ax.plot(mt, ma, 'k-', linewidth=3, alpha=0.9, label='Mean', zorder=100)

        if null_means_t:
            nm = np.mean(null_means_t)
            ax.axhline(nm, color='red', linestyle='-', linewidth=2, alpha=0.8,
                       label=f'Null mean ({nm:.3f})')

        ax.axvline(0, color='purple', linestyle='--', linewidth=2, alpha=0.7, label='Saccade onset')
        ax.set_xlabel('Time from Saccade Onset (ms)', fontsize=14)
        ax.set_ylabel('|cos(θ)| (C-S Alignment)', fontsize=14)
        ax.set_title(f"Temporal C-S Alignment (Tightened, FEF): {orient.capitalize()} ({filter_tag})",
                     fontsize=12, fontweight='bold')
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7, ncol=2)
        ax.set_xlim(-360, 210)
        ax.set_ylim(0, min(0.8, max(all_a) * 1.1) if all_a else 0.5)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        save_fig(fig, figs_dir / f"temporal_alignment_{orient}_{filter_tag}.pdf")

    # 3-panel comparison
    if any(all_orient_results.values()):
        fig, axes_arr = plt.subplots(1, 3, figsize=(18, 6))
        for ax, orient in zip(axes_arr, ["horizontal", "pooled", "vertical"]):
            results = all_orient_results.get(orient, [])
            if not results:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                ax.set_title(orient.capitalize()); continue

            session_groups = defaultdict(list)
            for r in results:
                session_groups[r["sid"]].append(r)
            all_a, all_t, nms = [], [], []
            for i, (sid, sr) in enumerate(sorted(session_groups.items())):
                c = SESSION_COLORS[i % len(SESSION_COLORS)]
                for r in sr:
                    t = np.array(r["window_centers_ms"]); a = np.array(r["alignments"])
                    ax.plot(t, a, color=c, alpha=0.5, linewidth=1)
                    all_a.extend(a); all_t.extend(t)
                    if "null_mean" in r and r["null_mean"] is not None:
                        nms.append(r["null_mean"])
            if nms:
                ax.axhline(np.mean(nms), color='red', linestyle='-', linewidth=2, alpha=0.7)
            if all_t:
                bins = np.arange(-350, 201, 20); mt, ma = [], []
                for tb in bins:
                    mask = (np.array(all_t) >= tb - 10) & (np.array(all_t) < tb + 10)
                    if np.any(mask):
                        mt.append(tb); ma.append(np.mean(np.array(all_a)[mask]))
                if mt:
                    ax.plot(mt, ma, color=ORIENT_COLORS[orient], linewidth=3, zorder=100)
            ax.axvline(0, color='purple', linestyle='--', linewidth=2, alpha=0.7)
            ax.set_xlabel('Time from Saccade (ms)', fontsize=11)
            ax.set_ylabel('|cos(θ)|', fontsize=11)
            ax.set_title(f"{orient.capitalize()} Trials", fontsize=11, fontweight='bold')
            ax.set_xlim(-360, 210); ax.set_ylim(0, 0.5); ax.grid(True, alpha=0.3)

        plt.suptitle(f"Temporal C-S Alignment (Tightened, FEF) — {filter_tag}", fontsize=13, fontweight='bold')
        plt.tight_layout()
        save_fig(fig, figs_dir / f"temporal_alignment_comparison_{filter_tag}.pdf")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 80)
    print("COMPREHENSIVE TIGHT2 SUMMARY — 7 CASES")
    print(f"QC_PEAK_THRESHOLD = {QC_PEAK_THRESHOLD}")
    print("=" * 80)

    base_figs = PROJECT / "out" / "axis_alignment_all_cases_figs_tight2"
    align_dir = base_figs / "alignment_summary"
    window_dir = base_figs / "window_comparison"
    temporal_dir = base_figs / "temporal"

    # =========================================================================
    # 0. QC FILTER REPORT
    # =========================================================================
    print("\n--- QC FILTER REPORT ---")
    for filter_tag in ["correctonly", "alltrials"]:
        print(f"\n  {filter_tag.upper()}:")
        for case_key in CASE_ORDER:
            qc_sids = get_qc_passed_sessions(case_key, filter_tag)
            if qc_sids is None:
                print(f"    {CASE_LABELS[case_key]}: no filtering")
            else:
                # Get total sessions from sacc dir
                out_root = PROJECT / ("out_nofilter" if filter_tag == "alltrials" else "out")
                sacc_dir = out_root / "sacc"
                total = len([d for d in sacc_dir.iterdir() if d.is_dir() and d.name.isdigit()]) if sacc_dir.exists() else 0
                excluded = sorted(set(d.name for d in sacc_dir.iterdir() if d.is_dir() and d.name.isdigit()) - qc_sids) if sacc_dir.exists() else []
                print(f"    {CASE_LABELS[case_key]}: {len(qc_sids)}/{total} pass"
                      + (f"  (excluded: {', '.join(excluded)})" if excluded else ""))

    # =========================================================================
    # 1. SUMMARY STATISTICS (cov-null and shuffle-null)
    # =========================================================================
    print("\n--- SUMMARY STATISTICS ---")
    all_summaries_cov = []
    all_summaries_shuffle = []

    for filter_tag in ["correctonly", "alltrials"]:
        label = "CORRECT-ONLY" if filter_tag == "correctonly" else "ALL TRIALS"
        print(f"\n{'─'*70}\n  {label}\n{'─'*70}")
        for null_method in ["cov", "shuffle"]:
            print(f"\n  Null method: {null_method}")
            for case_key in CASE_ORDER:
                results = load_case_results(case_key, filter_tag, null_method=null_method)
                s = summarize_case(results)
                if s is None:
                    print(f"    {CASE_LABELS[case_key]}: No results")
                    continue
                s["case"] = case_key
                s["filter"] = filter_tag
                s["label"] = CASE_LABELS[case_key]
                s["null_method"] = null_method
                (all_summaries_cov if null_method == "cov" else all_summaries_shuffle).append(s)
                direction = "more orthogonal" if s["delta_mean"] < 0 else "more aligned"
                print(f"    {CASE_LABELS[case_key]} (N={s['n_sessions']})")
                print(f"      |cos|={s['a_obs_mean']:.4f}±{s['a_obs_std']:.4f}, null={s['null_mean_mean']:.4f}, Δ={s['delta_mean']:.4f} ({direction})")
                print(f"      Sig: {s['n_significant']}/{s['n_sessions']} ({s['pct_significant']:.0f}%)")

    if all_summaries_cov:
        df = pd.DataFrame(all_summaries_cov)
        csv_path = PROJECT / "out" / "axis_alignment_tight2_seven_cases_summary.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n[saved] {csv_path}")
    if all_summaries_shuffle:
        df = pd.DataFrame(all_summaries_shuffle)
        csv_path = PROJECT / "out" / "axis_alignment_tight2_seven_cases_summary_shuffle.csv"
        df.to_csv(csv_path, index=False)
        print(f"[saved] {csv_path}")

    # =========================================================================
    # 2. ALIGNMENT SUMMARY FIGURES (two null methods)
    # =========================================================================
    print("\n--- ALIGNMENT SUMMARY FIGURES ---")
    for filter_tag in ["correctonly", "alltrials"]:
        label = "Correct Only" if filter_tag == "correctonly" else "All Trials"
        for null_method in ["cov", "shuffle"]:
            results_dict = {}
            for case_key in CASE_ORDER:
                r = load_case_results(case_key, filter_tag, null_method=null_method)
                if r:
                    results_dict[case_key] = r

            if not results_dict:
                print(f"  [skip] No data for {filter_tag} ({null_method})")
                continue

            suffix = "" if null_method == "cov" else "_shufnull"
            null_label = "Covariance Null" if null_method == "cov" else "Shuffle+Retrain Null"

            plot_seven_cases_histogram(results_dict,
                align_dir / f"seven_cases_summary_{filter_tag}{suffix}.pdf",
                f"Seven Cases: |cos(θ)| Distributions — Tightened ({label}, {null_label})")
            plot_obs_vs_null_scatter(results_dict,
                align_dir / f"obs_vs_null_{filter_tag}{suffix}.pdf",
                f"Observed vs Null |cos(θ)| — Tightened ({label}, {null_label})")
            plot_cos_comparison_boxplot(results_dict,
                align_dir / f"cos_comparison_{filter_tag}{suffix}.pdf",
                f"|cos(θ)| Comparison — Tightened ({label}, {null_label})")
            plot_summary_bar_chart(results_dict,
                align_dir / f"summary_bar_chart_{filter_tag}{suffix}.pdf",
                f"Summary Statistics — Tightened ({label}, {null_label})")

        # Stability figure (independent of null method)
        plot_alignment_vs_stability(
            filter_tag,
            align_dir / f"alignment_vs_stability_{filter_tag}.pdf",
        )

    # =========================================================================
    # 3. WINDOW COMPARISON FIGURES
    # =========================================================================
    print("\n--- WINDOW COMPARISON FIGURES ---")
    for filter_tag in ["correctonly", "alltrials"]:
        out_root = PROJECT / "out" if filter_tag == "correctonly" else PROJECT / "out_nofilter"

        # Basic per-case window figures (relative to own alignment event)
        for case_key in CASE_ORDER:
            plot_cs_window_per_case(case_key, filter_tag, out_root, window_dir)
        plot_window_absolute_timeline(filter_tag, out_root, window_dir)

        # Dual-timeline: same-alignment cases → stim timeline
        print(f"\n  Generating stim-timeline for same-align cases ({filter_tag})...")
        for case_info in SAME_ALIGN_WINDOW_CASES:
            plot_same_align_stim_timeline(case_info, filter_tag, out_root, window_dir)

        # Dual-timeline: cross-alignment cases → stim timeline
        print(f"  Generating stim-timeline for cross-align cases ({filter_tag})...")
        for case_info in CROSS_ALIGN_WINDOW_CASES:
            plot_cross_stim_timeline(case_info, filter_tag, out_root, window_dir)

        # Dual-timeline: cross-alignment cases → sacc timeline
        print(f"  Generating sacc-timeline for cross-align cases ({filter_tag})...")
        for case_info in CROSS_ALIGN_WINDOW_CASES:
            plot_cross_sacc_timeline(case_info, filter_tag, out_root, window_dir)

    # =========================================================================
    # 4. TEMPORAL ALIGNMENT FIGURES
    # =========================================================================
    print("\n--- TEMPORAL ALIGNMENT FIGURES ---")
    for filter_tag in ["correctonly", "alltrials"]:
        plot_temporal_alignment(filter_tag, temporal_dir)

    print("\n" + "=" * 80)
    print(f"[done] All figures saved to: {base_figs}")
    print("=" * 80)


if __name__ == "__main__":
    main()
