#!/usr/bin/env python3
"""
PT>300 Alignment Summary — All three versions × all cases.

Generates cos_comparison-style plots (paired null/obs boxplots with jittered
dots and connecting lines) for each version × filter × null method.

Output: out/axis_alignment_pt300_summary/
"""
from __future__ import annotations

import json
import csv
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path("/project/bdoiron/dracoxu/rct-fsflow/paper_project_final")

# Module-level monkey filter — set in main(), used by load_case_results()
_MONKEY_FILTER: str | None = None

# =============================================================================
# CASE DEFINITIONS PER VERSION
# =============================================================================

# All three versions now share the same 7-case structure:
#   Same-align:  i=sacc-h, ii=sacc-p, iii=sacc-v
#   Cross-align: iv=stim-h, v=stim-p, vi=stim-v(→sacc-h), vii=sacc-v(→sacc-h)

TIGHT_CASE_ORDER = ['case_i', 'case_ii', 'case_iii', 'case_iv', 'case_v', 'case_vi', 'case_vii']
TIGHT_CASES = {
    'case_i':   {'type': 'same',  'label': 'i\n(sacc-h)'},
    'case_ii':  {'type': 'same',  'label': 'ii\n(sacc-p)'},
    'case_iii': {'type': 'same',  'label': 'iii\n(sacc-v)'},
    'case_iv':  {'type': 'cross', 'label': 'iv\n(stim-h)'},
    'case_v':   {'type': 'cross', 'label': 'v\n(stim-p)'},
    'case_vi':  {'type': 'cross', 'label': 'vi\n(stim-v)'},
    'case_vii': {'type': 'cross', 'label': 'vii\n(sacc-v→h)'},
}
TIGHT_SAME = ['case_i', 'case_ii', 'case_iii']
TIGHT_CROSS = ['case_iv', 'case_v', 'case_vi', 'case_vii']

VERSIONS = {
    'original': {
        'tag_prefix': 'pt300_',
        'cases': TIGHT_CASES,
        'case_order': TIGHT_CASE_ORDER,
        'same_cases': TIGHT_SAME,
        'cross_cases': TIGHT_CROSS,
    },
    'tight': {
        'tag_prefix': 'pt300_tight_',
        'cases': TIGHT_CASES,
        'case_order': TIGHT_CASE_ORDER,
        'same_cases': TIGHT_SAME,
        'cross_cases': TIGHT_CROSS,
    },
    'tight2': {
        'tag_prefix': 'pt300_tight2_',
        'cases': TIGHT_CASES,
        'case_order': TIGHT_CASE_ORDER,
        'same_cases': TIGHT_SAME,
        'cross_cases': TIGHT_CROSS,
    },
}

CASE_COLORS = {
    'case_i':   '#3498db',
    'case_ii':  '#2ecc71',
    'case_iii': '#1abc9c',
    'case_iv':  '#e74c3c',
    'case_v':   '#9b59b6',
    'case_vi':  '#f39c12',
    'case_vii': '#e67e22',
}


# =============================================================================
# LOADING
# =============================================================================

def _get_monkey_from_sid(sid: str) -> str:
    """Return 'M' for sessions starting with '2020', else 'S'."""
    return "M" if sid.startswith("2020") else "S"


def load_case_results(version_key: str, case_key: str,
                      filter_tag: str, null_method: str = "cov",
                      rich_cond: bool = False,
                      monkey_filter: str | None = None) -> list[dict]:
    ver = VERSIONS[version_key]
    tag = f"{ver['tag_prefix']}{case_key}_{filter_tag}"
    if rich_cond:
        tag += "_rich"
    out_root = "out" if filter_tag == "correctonly" else "out_nofilter"
    case_type = ver['cases'][case_key]['type']

    if case_type == 'same':
        base_dir = PROJECT / out_root / "sacc" / "alignment" / tag
        if null_method == "cov":
            prefix = "axis_cov_"
        else:
            prefix = "axis_shuffle_"
    else:
        base_dir = PROJECT / out_root / "cross_alignment" / tag
        if null_method == "cov":
            prefix = f"cross_{tag}_"
        else:
            prefix = f"cross_shuffle_{tag}_"

    results = []
    if not base_dir.exists():
        return results
    for f in sorted(base_dir.glob(f"{prefix}*.json")):
        try:
            with open(f) as fh:
                data = json.load(fh)
            if "a_obs" not in data or "null_mean" not in data:
                continue
            # Normalize p-value key names across null methods
            if "p_align" not in data:
                # shuffle same-alignment uses p_greater / p_less
                data["p_align"] = data.get("p_greater", 0.5)
                data["p_orth"] = data.get("p_less", 0.5)
            # Monkey filter
            if monkey_filter:
                sid = data.get("sid", "")
                if not sid:
                    # Try to extract SID from filename (e.g., axis_cov_20200327.json)
                    stem = f.stem
                    parts = stem.split("_")
                    sid = parts[-1] if parts else ""
                if _get_monkey_from_sid(sid) != monkey_filter:
                    continue
            results.append(data)
        except Exception:
            continue
    return results


def save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    png_path = path.with_suffix('.png')
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [saved] {path.name} + .png")


# =============================================================================
# THE MAIN FIGURE: cos_comparison paired boxplot
# =============================================================================

def plot_cos_comparison(version_key: str, filter_tag: str, null_method: str,
                        out_dir: Path, rich_cond: bool = False):
    """Paired null/obs boxplot with jittered dots and session-linking lines."""
    ver = VERSIONS[version_key]
    case_order = ver['case_order']
    cases = ver['cases']
    same_cases = ver['same_cases']

    # Collect data
    positions_null, positions_obs = [], []
    data_null, data_obs = [], []
    colors_list, labels = [], []
    loaded_keys = []

    pos = 1
    for ck in case_order:
        results = load_case_results(version_key, ck, filter_tag, null_method,
                                    rich_cond=rich_cond,
                                    monkey_filter=_MONKEY_FILTER)
        if not results:
            pos += 3
            continue
        a_obs = [r["a_obs"] for r in results]
        null_mean = [r["null_mean"] for r in results]
        data_null.append(null_mean)
        data_obs.append(a_obs)
        positions_null.append(pos)
        positions_obs.append(pos + 1)
        colors_list.append(CASE_COLORS[ck])
        labels.append(cases[ck]['label'])
        loaded_keys.append(ck)
        pos += 3

    if not data_obs:
        rich_tag = " (rich)" if rich_cond else ""
        print(f"  [skip] No data for {version_key} {filter_tag} {null_method}{rich_tag}")
        return

    fig, ax = plt.subplots(figsize=(16, 7))

    # Null boxplots (gray)
    bp_null = ax.boxplot(data_null, positions=positions_null, widths=0.6,
                         patch_artist=True, showfliers=False)
    for patch in bp_null['boxes']:
        patch.set_facecolor('lightgray')
        patch.set_alpha(0.7)

    # Observed boxplots (colored)
    bp_obs = ax.boxplot(data_obs, positions=positions_obs, widths=0.6,
                        patch_artist=True, showfliers=False)
    for patch, color in zip(bp_obs['boxes'], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Jittered dots + connecting lines
    rng = np.random.default_rng(42)
    for i, (pn, po, dn, do) in enumerate(
            zip(positions_null, positions_obs, data_null, data_obs)):
        jn = rng.uniform(-0.15, 0.15, len(dn))
        jo = rng.uniform(-0.15, 0.15, len(do))
        ax.scatter(pn + jn, dn, c='gray', s=20, alpha=0.5, zorder=5)
        ax.scatter(po + jo, do, c=colors_list[i], s=20, alpha=0.7,
                   zorder=5, edgecolors='k', linewidths=0.3)
        for j in range(min(len(dn), len(do))):
            ax.plot([pn, po], [dn[j], do[j]], 'k-', alpha=0.15, linewidth=0.5)

    # Separator between same-align and cross-align
    n_same = sum(1 for ck in loaded_keys if ck in same_cases)
    if 0 < n_same < len(loaded_keys):
        sep_x = (positions_obs[n_same - 1] + positions_null[n_same]) / 2
        ax.axvline(x=sep_x, color='black', linestyle=':', alpha=0.3)

    tick_pos = [(pn + po) / 2 for pn, po in zip(positions_null, positions_obs)]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('|cos(θ)|', fontsize=14)
    ax.set_xlabel('Case', fontsize=14)

    null_label = "Covariance Null" if null_method == "cov" else "Shuffle+Retrain Null"
    if rich_cond and null_method == "cov":
        null_label += " (Rich Cond)"
    filter_label = "Correct Only" if filter_tag == "correctonly" else "All Trials"
    ax.set_title(
        f"|cos(θ)| Comparison — PT>300 {version_key.upper()} ({filter_label}, {null_label})",
        fontsize=14, fontweight='bold')

    ymax = max(max(d) for d in data_obs + data_null) if data_obs else 1.0
    ax.set_ylim(0, ymax * 1.15)

    # Legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='lightgray', label='Null'),
                       Patch(facecolor='orange', label='Observed')],
              loc='upper right', fontsize=11)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()

    suffix = "" if null_method == "cov" else "_shufnull"
    rich_suffix = "_rich" if rich_cond else ""
    fname = f"cos_comparison_{version_key}_{filter_tag}{suffix}{rich_suffix}.pdf"
    save_fig(fig, out_dir / fname)


# =============================================================================
# WINDOW COMPARISON PLOTS
# =============================================================================

# Axes tags per version (for loading axes_summary.json)
AXES_TAGS = {
    'original': {
        'stim_vertical':   'axes_peakbin_stimC-stim-vertical-20mssw-pt300',
        'stim_horizontal': 'axes_peakbin_stimC-stim-horizontal-20mssw-pt300',
        'stim_pooled':     'axes_peakbin_stimC-stim-pooled-20mssw-pt300',
        'sacc_horizontal': 'axes_peakbin_saccCS-sacc-horizontal-20mssw-pt300',
        'sacc_pooled':     'axes_peakbin_saccCS-sacc-pooled-20mssw-pt300',
        'sacc_vertical':   'axes_peakbin_saccCS-sacc-vertical-20mssw-pt300',
    },
    'tight': {
        'stim_vertical':   'axes_peakbin_stimC-stim-vertical-20mssw-tight-pt300',
        'stim_horizontal': 'axes_peakbin_stimC-stim-horizontal-20mssw-tight-pt300',
        'stim_pooled':     'axes_peakbin_stimC-stim-pooled-20mssw-tight-pt300',
        'sacc_horizontal': 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight-pt300',
        'sacc_pooled':     'axes_peakbin_saccCS-sacc-pooled-20mssw-tight-pt300',
        'sacc_vertical':   'axes_peakbin_saccCS-sacc-vertical-20mssw-tight-pt300',
    },
    'tight2': {
        'stim_vertical':   'axes_peakbin_stimC-stim-vertical-20mssw-tight2-pt300',
        'stim_horizontal': 'axes_peakbin_stimC-stim-horizontal-20mssw-tight2-pt300',
        'stim_pooled':     'axes_peakbin_stimC-stim-pooled-20mssw-tight2-pt300',
        'sacc_horizontal': 'axes_peakbin_saccCS-sacc-horizontal-20mssw-tight2-pt300',
        'sacc_pooled':     'axes_peakbin_saccCS-sacc-pooled-20mssw-tight2-pt300',
        'sacc_vertical':   'axes_peakbin_saccCS-sacc-vertical-20mssw-tight2-pt300',
    },
}

# nofilter suffix for alltrials
def _ax_tag(version_key: str, ax_key: str, filter_tag: str) -> str:
    base = AXES_TAGS[version_key][ax_key]
    if filter_tag == "alltrials":
        return base + "_nofilter"
    return base


def is_fef_area(area: str) -> bool:
    return area in ["MFEF", "SFEF", "FEF"]


def get_fef_area(sid: str) -> str:
    return "MFEF" if sid.startswith("202") and int(sid[:4]) <= 2021 else "SFEF"


def _load_window(out_root: Path, align: str, sid: str, tag: str, area: str,
                 feature: str = "C") -> list | None:
    """Load selected window [start_s, end_s] from axes_summary.json."""
    p = out_root / align / sid / "axes" / tag / "axes_summary.json"
    if not p.exists():
        return None
    try:
        d = json.load(open(p))
        par = d.get("per_area_results") or {}
        fef = area if area in par else next((a for a in par if is_fef_area(a)), None)
        if fef is None:
            return None
        key = f"win{feature}_selected"
        return par[fef].get(key)
    except Exception:
        return None


def _load_rt(out_root: Path, sid: str, area: str) -> np.ndarray | None:
    """Load RT distribution from cache."""
    cache_path = out_root / "sacc" / sid / "caches" / f"area_{area}.npz"
    if not cache_path.exists():
        return None
    try:
        c = np.load(cache_path, allow_pickle=True)
        rt = c["lab_PT_ms"].astype(float)
        valid = np.isfinite(rt) & (rt > 300) & (rt < 1000)  # PT>300 filter
        rt = rt[valid]
        return rt if len(rt) >= 10 else None
    except Exception:
        return None


# Which axes to load for each case's C and S
CASE_AXES = {
    # tight/tight2 cases
    'case_i':   {'C_align': 'sacc', 'C_ax': 'sacc_horizontal', 'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_horizontal', 'S_feat': 'S'},
    'case_ii':  {'C_align': 'sacc', 'C_ax': 'sacc_pooled',     'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_pooled',     'S_feat': 'S'},
    'case_iii': {'C_align': 'sacc', 'C_ax': 'sacc_vertical',   'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_vertical',   'S_feat': 'S'},
    'case_iv':  {'C_align': 'stim', 'C_ax': 'stim_horizontal', 'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_horizontal', 'S_feat': 'S'},
    'case_v':   {'C_align': 'stim', 'C_ax': 'stim_pooled',     'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_pooled',     'S_feat': 'S'},
    'case_vi':  {'C_align': 'stim', 'C_ax': 'stim_vertical',   'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_horizontal', 'S_feat': 'S'},
    'case_vii': {'C_align': 'sacc', 'C_ax': 'sacc_vertical',   'C_feat': 'S',
                 'S_align': 'sacc', 'S_ax': 'sacc_horizontal', 'S_feat': 'S'},
}

# Original version now uses same case structure as tight/tight2
ORIG_CASE_AXES = {
    'case_i':   {'C_align': 'sacc', 'C_ax': 'sacc_horizontal', 'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_horizontal', 'S_feat': 'S'},
    'case_ii':  {'C_align': 'sacc', 'C_ax': 'sacc_pooled',     'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_pooled',     'S_feat': 'S'},
    'case_iii': {'C_align': 'sacc', 'C_ax': 'sacc_vertical',   'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_vertical',   'S_feat': 'S'},
    'case_iv':  {'C_align': 'stim', 'C_ax': 'stim_horizontal', 'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_horizontal', 'S_feat': 'S'},
    'case_v':   {'C_align': 'stim', 'C_ax': 'stim_pooled',     'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_pooled',     'S_feat': 'S'},
    'case_vi':  {'C_align': 'stim', 'C_ax': 'stim_vertical',   'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_horizontal', 'S_feat': 'S'},
    'case_vii': {'C_align': 'sacc', 'C_ax': 'sacc_vertical',   'C_feat': 'C',
                 'S_align': 'sacc', 'S_ax': 'sacc_horizontal', 'S_feat': 'S'},
}


def plot_window_timeline(version_key: str, case_key: str, filter_tag: str,
                         out_dir: Path):
    """Window timeline for a given version/case on stim-aligned absolute time."""
    import matplotlib.patches as mpatches

    ver = VERSIONS[version_key]
    cases_info = ver['cases']
    if case_key not in cases_info:
        return

    case_axes = ORIG_CASE_AXES if version_key == 'original' else CASE_AXES
    if case_key not in case_axes:
        return
    ca = case_axes[case_key]
    case_type = cases_info[case_key]['type']
    case_label = cases_info[case_key]['label'].replace('\n', ' ')

    out_root = PROJECT / ("out" if filter_tag == "correctonly" else "out_nofilter")

    C_tag = _ax_tag(version_key, ca['C_ax'], filter_tag)
    S_tag = _ax_tag(version_key, ca['S_ax'], filter_tag)

    sessions = sorted([d.name for d in (out_root / "sacc").iterdir()
                       if d.is_dir() and d.name.isdigit()]) if (out_root / "sacc").exists() else []

    all_data = []
    for sid in sessions:
        area = get_fef_area(sid)

        winC = _load_window(out_root, ca['C_align'], sid, C_tag, area, ca['C_feat'])
        winS = _load_window(out_root, ca['S_align'], sid, S_tag, area, ca['S_feat'])
        if winC is None or winS is None:
            continue

        rt = _load_rt(out_root, sid, area)
        if rt is None:
            continue

        winC_ms = [winC[0] * 1000, winC[1] * 1000]
        winS_ms = [winS[0] * 1000, winS[1] * 1000]
        rt_med = np.median(rt)
        rt_q10, rt_q90 = np.percentile(rt, [10, 90])

        # Convert to stim-aligned absolute time
        if ca['C_align'] == 'stim':
            C_abs = winC_ms  # already stim-aligned
        else:  # sacc-aligned → stim-aligned via RT
            C_abs = [rt_med + winC_ms[0], rt_med + winC_ms[1]]

        if ca['S_align'] == 'stim':
            S_abs_med = winS_ms
            S_abs_q10 = winS_ms
            S_abs_q90 = winS_ms
        else:  # sacc-aligned → stim-aligned via RT
            S_abs_med = [rt_med + winS_ms[0], rt_med + winS_ms[1]]
            S_abs_q10 = [rt_q10 + winS_ms[0], rt_q10 + winS_ms[1]]
            S_abs_q90 = [rt_q90 + winS_ms[0], rt_q90 + winS_ms[1]]

        all_data.append({
            "sid": sid,
            "C_abs": C_abs,
            "S_abs_med": S_abs_med,
            "S_abs_q10": S_abs_q10,
            "S_abs_q90": S_abs_q90,
            "rt_median": rt_med,
            "winC_ms": winC_ms,
            "winS_ms": winS_ms,
        })

    if not all_data:
        print(f"    [skip] No window data: {version_key} {case_key} {filter_tag}")
        return

    all_data.sort(key=lambda x: x["rt_median"])
    n = len(all_data)

    fig, ax = plt.subplots(figsize=(14, max(8, n * 0.45)))
    for i, r in enumerate(all_data):
        y = i * 2

        # C window (red)
        cs, ce = r["C_abs"]
        ax.add_patch(plt.Rectangle((cs, y + 0.2), ce - cs, 0.6,
                     facecolor='red', edgecolor='darkred', alpha=0.7))

        # S window RT range (light blue background)
        sq10, sq90e = r["S_abs_q10"][0], r["S_abs_q90"][1]
        ax.add_patch(plt.Rectangle((sq10, y - 0.8), sq90e - sq10, 0.6,
                     facecolor='blue', alpha=0.15))

        # S window median RT (blue)
        sm_s, sm_e = r["S_abs_med"]
        ax.add_patch(plt.Rectangle((sm_s, y - 0.8), sm_e - sm_s, 0.6,
                     facecolor='blue', edgecolor='darkblue', alpha=0.7))

        label_txt = f"{r['sid']} RT={r['rt_median']:.0f}"
        ax.text(-50, y - 0.3, label_txt, fontsize=7, ha='right', va='center')

    mean_rt = np.mean([r["rt_median"] for r in all_data])
    ax.axvline(0, color='orange', linewidth=2)
    ax.axvline(mean_rt, color='purple', linestyle='--', linewidth=1.5)

    C_align_lbl = "stim" if ca['C_align'] == 'stim' else 'sacc'
    S_align_lbl = "stim" if ca['S_align'] == 'stim' else 'sacc'

    ax.legend(handles=[
        mpatches.Patch(color='red', alpha=0.7,
                       label=f'C window ({C_align_lbl}-aligned)'),
        mpatches.Patch(color='blue', alpha=0.7,
                       label=f'S window ({S_align_lbl}-aligned, median RT)'),
        mpatches.Patch(color='blue', alpha=0.15,
                       label='S window RT range (10-90%)'),
        plt.Line2D([0], [0], color='orange', linewidth=2, label='Stim onset'),
        plt.Line2D([0], [0], color='purple', linestyle='--', linewidth=1.5,
                   label=f'Mean saccade (~{mean_rt:.0f}ms)'),
    ], loc='upper right', fontsize=8)

    ax.set_xlim(-60, 500)
    ax.set_ylim(-1.5, n * 2)
    ax.set_yticks([])
    ax.set_xlabel("Time from Stimulus Onset (ms)", fontsize=12)
    ax.set_title(
        f"{version_key.upper()} — {case_label} — Window Timeline ({filter_tag}, PT>300)",
        fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    fname = f"window_{version_key}_{case_key}_{filter_tag}.pdf"
    save_fig(fig, out_dir / fname)


def plot_cross_version_windows(case_key: str, filter_tag: str, out_dir: Path):
    """Side-by-side comparison of the SAME case's windows across all 3 versions.

    Each row = one session. Three columns of colored bars (original, tight, tight2).
    """
    import matplotlib.patches as mpatches

    # Determine which case_axes mapping to use per version
    versions_to_plot = []
    for vk in ['original', 'tight', 'tight2']:
        ver = VERSIONS[vk]
        if case_key not in ver['cases']:
            continue
        ca_map = ORIG_CASE_AXES if vk == 'original' else CASE_AXES
        if case_key not in ca_map:
            continue
        versions_to_plot.append((vk, ca_map[case_key]))

    if len(versions_to_plot) < 2:
        return

    # Collect data per session per version
    out_root = PROJECT / ("out" if filter_tag == "correctonly" else "out_nofilter")
    sessions = sorted([d.name for d in (out_root / "sacc").iterdir()
                       if d.is_dir() and d.name.isdigit()]) if (out_root / "sacc").exists() else []

    # version -> sid -> {C_abs, S_abs_med, rt_median}
    ver_data = {}
    all_sids = set()
    for vk, ca in versions_to_plot:
        ver_data[vk] = {}
        C_tag = _ax_tag(vk, ca['C_ax'], filter_tag)
        S_tag = _ax_tag(vk, ca['S_ax'], filter_tag)

        for sid in sessions:
            area = get_fef_area(sid)
            winC = _load_window(out_root, ca['C_align'], sid, C_tag, area, ca['C_feat'])
            winS = _load_window(out_root, ca['S_align'], sid, S_tag, area, ca['S_feat'])
            if winC is None or winS is None:
                continue
            rt = _load_rt(out_root, sid, area)
            if rt is None:
                continue

            winC_ms = [winC[0] * 1000, winC[1] * 1000]
            winS_ms = [winS[0] * 1000, winS[1] * 1000]
            rt_med = np.median(rt)

            if ca['C_align'] == 'stim':
                C_abs = winC_ms
            else:
                C_abs = [rt_med + winC_ms[0], rt_med + winC_ms[1]]

            if ca['S_align'] == 'stim':
                S_abs_med = winS_ms
            else:
                S_abs_med = [rt_med + winS_ms[0], rt_med + winS_ms[1]]

            ver_data[vk][sid] = {
                'C_abs': C_abs, 'S_abs_med': S_abs_med,
                'rt_median': rt_med,
                'winC_ms': winC_ms, 'winS_ms': winS_ms,
            }
            all_sids.add(sid)

    # Only keep sessions present in all versions
    common_sids = sorted(all_sids)
    # Sort by RT from first version with data
    ref_vk = versions_to_plot[0][0]
    common_sids = [s for s in common_sids if s in ver_data[ref_vk]]
    common_sids.sort(key=lambda s: ver_data[ref_vk][s]['rt_median'])

    if not common_sids:
        return

    n = len(common_sids)
    ver_colors = {'original': '#e74c3c', 'tight': '#3498db', 'tight2': '#2ecc71'}
    ver_offsets = {'original': 0.6, 'tight': 0.0, 'tight2': -0.6}

    fig, ax = plt.subplots(figsize=(14, max(8, n * 0.55)))

    for i, sid in enumerate(common_sids):
        y_base = i * 3

        for vk, ca in versions_to_plot:
            if sid not in ver_data[vk]:
                continue
            r = ver_data[vk][sid]
            off = ver_offsets[vk]
            color = ver_colors[vk]

            # C window
            cs, ce = r['C_abs']
            ax.add_patch(plt.Rectangle((cs, y_base + off + 0.05), ce - cs, 0.5,
                         facecolor=color, edgecolor='k', alpha=0.6, linewidth=0.5))

            # S window
            ss, se = r['S_abs_med']
            ax.add_patch(plt.Rectangle((ss, y_base + off + 0.05), se - ss, 0.5,
                         facecolor=color, edgecolor='k', alpha=0.3, linewidth=0.5,
                         hatch='//'))

        rt_val = ver_data[ref_vk].get(sid, {}).get('rt_median', 0)
        ax.text(-50, y_base, f"{sid}\nRT={rt_val:.0f}", fontsize=7,
                ha='right', va='center')

    mean_rt = np.mean([ver_data[ref_vk][s]['rt_median']
                       for s in common_sids if s in ver_data[ref_vk]])
    ax.axvline(0, color='orange', linewidth=2)
    ax.axvline(mean_rt, color='purple', linestyle='--', linewidth=1.5)

    legend_handles = []
    for vk, _ in versions_to_plot:
        legend_handles.append(
            mpatches.Patch(color=ver_colors[vk], alpha=0.6,
                           label=f'{vk.upper()} C window'))
        legend_handles.append(
            mpatches.Patch(color=ver_colors[vk], alpha=0.3, hatch='//',
                           label=f'{vk.upper()} S window'))
    legend_handles.append(plt.Line2D([0], [0], color='orange', linewidth=2,
                                     label='Stim onset'))
    legend_handles.append(plt.Line2D([0], [0], color='purple', linestyle='--',
                                     linewidth=1.5, label=f'Mean sacc (~{mean_rt:.0f}ms)'))

    ax.legend(handles=legend_handles, loc='upper right', fontsize=7, ncol=2)
    ax.set_xlim(-60, 500)
    ax.set_ylim(-1.5, n * 3)
    ax.set_yticks([])
    ax.set_xlabel("Time from Stimulus Onset (ms)", fontsize=12)

    case_lbl = VERSIONS[versions_to_plot[0][0]]['cases'].get(
        case_key, {}).get('label', case_key).replace('\n', ' ')
    ax.set_title(
        f"Cross-Version Window Comparison — {case_lbl} ({filter_tag}, PT>300)",
        fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    fname = f"window_crossversion_{case_key}_{filter_tag}.pdf"
    save_fig(fig, out_dir / fname)


def plot_window_summary_strip(filter_tag: str, out_dir: Path):
    """Summary strip plot: C and S window centers across all versions and cases.

    One figure showing where each version's windows land for each case.
    """
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    for ax_idx, vk in enumerate(['original', 'tight', 'tight2']):
        ax = axes[ax_idx]
        ver = VERSIONS[vk]
        case_order = ver['case_order']
        ca_map = ORIG_CASE_AXES if vk == 'original' else CASE_AXES

        out_root = PROJECT / ("out" if filter_tag == "correctonly" else "out_nofilter")

        y_pos = 0
        yticks, ylabels = [], []

        for ck in case_order:
            if ck not in ca_map:
                continue
            ca = ca_map[ck]
            C_tag = _ax_tag(vk, ca['C_ax'], filter_tag)
            S_tag = _ax_tag(vk, ca['S_ax'], filter_tag)

            sessions = sorted([d.name for d in (out_root / "sacc").iterdir()
                               if d.is_dir() and d.name.isdigit()]) \
                if (out_root / "sacc").exists() else []

            C_centers, S_centers = [], []
            for sid in sessions:
                area = get_fef_area(sid)
                winC = _load_window(out_root, ca['C_align'], sid, C_tag, area, ca['C_feat'])
                winS = _load_window(out_root, ca['S_align'], sid, S_tag, area, ca['S_feat'])
                rt = _load_rt(out_root, sid, area)
                if winC is None or winS is None or rt is None:
                    continue

                rt_med = np.median(rt)
                winC_ms = [winC[0] * 1000, winC[1] * 1000]
                winS_ms = [winS[0] * 1000, winS[1] * 1000]

                if ca['C_align'] == 'stim':
                    C_center = (winC_ms[0] + winC_ms[1]) / 2
                else:
                    C_center = rt_med + (winC_ms[0] + winC_ms[1]) / 2

                if ca['S_align'] == 'stim':
                    S_center = (winS_ms[0] + winS_ms[1]) / 2
                else:
                    S_center = rt_med + (winS_ms[0] + winS_ms[1]) / 2

                C_centers.append(C_center)
                S_centers.append(S_center)

            if not C_centers:
                y_pos += 1
                continue

            color = CASE_COLORS.get(ck, 'gray')
            rng = np.random.default_rng(42)
            jitter = rng.uniform(-0.15, 0.15, len(C_centers))

            ax.scatter(C_centers, [y_pos + j for j in jitter], c='red',
                       s=15, alpha=0.6, zorder=5, marker='o', edgecolors='darkred',
                       linewidths=0.3)
            ax.scatter(S_centers, [y_pos + j for j in jitter], c='blue',
                       s=15, alpha=0.6, zorder=5, marker='s', edgecolors='darkblue',
                       linewidths=0.3)

            yticks.append(y_pos)
            ylabels.append(ver['cases'][ck]['label'].replace('\n', ' '))
            y_pos += 1

        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=9)
        ax.axvline(0, color='orange', linewidth=1.5, alpha=0.7)
        ax.set_title(f"{vk.upper()} (PT>300, {filter_tag})", fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        ax.set_xlim(-60, 400)

    axes[-1].set_xlabel("Time from Stimulus Onset (ms)", fontsize=12)

    # Common legend
    axes[0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='red', linestyle='', markersize=6,
                   label='C window center'),
        plt.Line2D([0], [0], marker='s', color='blue', linestyle='', markersize=6,
                   label='S window center'),
        plt.Line2D([0], [0], color='orange', linewidth=1.5, label='Stim onset'),
    ], loc='upper right', fontsize=9)

    plt.suptitle(f"Window Selection Summary — All Versions (PT>300, {filter_tag})",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_fig(fig, out_dir / f"window_summary_strip_{filter_tag}.pdf")


# =============================================================================
# ALIGNMENT INDEX (AI) — Pooled results from alignment_index_pooled.py
# =============================================================================

AI_CASE_ORDER = ['case_i', 'case_ii', 'case_iii',
                 'case_iv', 'case_v', 'case_vi', 'case_vii']

AI_CASE_LABELS = {
    'case_i':   'i (sacc-h)',
    'case_ii':  'ii (sacc-p)',
    'case_iii': 'iii (sacc-v)',
    'case_iv':  'iv (stim-h)',
    'case_v':   'v (stim-p)',
    'case_vi':  'vi (stim-v)',
    'case_vii': 'vii (sacc-v→h)',
}


def load_ai_result(case_key: str, filter_tag: str,
                   cond_mode: str) -> dict | None:
    """Load one AI result JSON from the alignment_index directory."""
    ai_dir = PROJECT / "out" / "axis_alignment_pt300_summary" / "alignment_index"
    fname = f"AI_{case_key}_{filter_tag}_{cond_mode}.json"
    path = ai_dir / fname
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def print_ai_summary():
    """Print a summary table of all AI results."""
    print(f"\n{'━' * 70}")
    print(f"  ALIGNMENT INDEX (Elsayed/Peysakhovich, pooled across sessions)")
    print(f"{'━' * 70}")

    for filter_tag in ['correctonly', 'alltrials']:
        for cond_mode in ['simple', 'rich']:
            cond_lbl = "Simple (C±1)" if cond_mode == "simple" else "Rich (R dirs)"
            filter_lbl = "Correct" if filter_tag == "correctonly" else "AllTrials"
            print(f"\n  {filter_lbl} / {cond_lbl}:")

            for ck in AI_CASE_ORDER:
                r = load_ai_result(ck, filter_tag, cond_mode)
                if r is None:
                    print(f"    {AI_CASE_LABELS[ck]}: No data")
                    continue
                AI = r.get("AI", float("nan"))
                p_val = r.get("p_value", 1.0)
                null_mean = r.get("null_mean", float("nan"))
                n_neurons = r.get("n_neurons", 0)
                sig = "**" if p_val < 0.01 else ("*" if p_val < 0.05 else "")
                print(f"    {AI_CASE_LABELS[ck]}: AI={AI:.4f} "
                      f"null={null_mean:.4f} p={p_val:.4f} "
                      f"N={n_neurons} {sig}")


def plot_ai_summary_comparison(out_dir: Path):
    """
    Plot side-by-side AI comparison: simple vs rich conditioning.

    One figure per filter mode, showing all 7 cases with both condition modes.
    """
    for filter_tag in ['correctonly', 'alltrials']:
        cases_with_data = []
        for ck in AI_CASE_ORDER:
            r_simple = load_ai_result(ck, filter_tag, 'simple')
            r_rich = load_ai_result(ck, filter_tag, 'rich')
            if r_simple is not None or r_rich is not None:
                cases_with_data.append(ck)

        if not cases_with_data:
            continue

        fig, ax = plt.subplots(figsize=(max(10, len(cases_with_data) * 2), 5))
        x = np.arange(len(cases_with_data))
        width = 0.35

        for j, (cond_mode, offset, color, label) in enumerate([
            ('simple', -width / 2, '#3498db', 'Simple (C±1)'),
            ('rich',    width / 2, '#e74c3c', 'Rich (R dirs)'),
        ]):
            ai_vals, null_los, null_his, null_means = [], [], [], []
            p_vals = []
            for ck in cases_with_data:
                r = load_ai_result(ck, filter_tag, cond_mode)
                if r is None:
                    ai_vals.append(np.nan)
                    null_los.append(np.nan)
                    null_his.append(np.nan)
                    null_means.append(np.nan)
                    p_vals.append(1.0)
                else:
                    ai_vals.append(r.get("AI", np.nan))
                    null_los.append(r.get("null_ci_lo", np.nan))
                    null_his.append(r.get("null_ci_hi", np.nan))
                    null_means.append(r.get("null_mean", np.nan))
                    p_vals.append(r.get("p_value", 1.0))

            for i in range(len(cases_with_data)):
                if np.isnan(ai_vals[i]):
                    continue
                # Null CI
                ci_lo = null_los[i]
                ci_hi = null_his[i]
                ax.bar(x[i] + offset, ci_hi - ci_lo, bottom=ci_lo,
                       width=width * 0.9, color='lightgray', edgecolor='gray',
                       alpha=0.5)
                # Null mean
                ax.hlines(null_means[i], x[i] + offset - width * 0.4,
                          x[i] + offset + width * 0.4,
                          colors='gray', linewidth=1)
                # Observed AI
                ax.plot(x[i] + offset, ai_vals[i], 'o', color=color,
                        markersize=8, zorder=5, markeredgecolor='k',
                        markeredgewidth=0.5)
                # Significance
                if p_vals[i] < 0.001:
                    ax.text(x[i] + offset, ai_vals[i] + 0.015, '***',
                            ha='center', fontsize=8, fontweight='bold')
                elif p_vals[i] < 0.01:
                    ax.text(x[i] + offset, ai_vals[i] + 0.015, '**',
                            ha='center', fontsize=8, fontweight='bold')
                elif p_vals[i] < 0.05:
                    ax.text(x[i] + offset, ai_vals[i] + 0.015, '*',
                            ha='center', fontsize=8, fontweight='bold')

            # Legend entry
            from matplotlib.lines import Line2D
            ax.plot([], [], 'o', color=color, markersize=8,
                    markeredgecolor='k', label=label)

        # Separator between same and cross
        n_same = sum(1 for ck in cases_with_data[:3] if ck in cases_with_data)
        if 0 < n_same < len(cases_with_data):
            ax.axvline(n_same - 0.5, color='black', linestyle=':', alpha=0.3)

        ax.set_xticks(x)
        ax.set_xticklabels([AI_CASE_LABELS[ck] for ck in cases_with_data],
                           fontsize=10)
        ax.set_ylabel('Alignment Index', fontsize=12)
        ax.set_ylim(0, 1.0)
        filter_lbl = "Correct Only" if filter_tag == "correctonly" else "All Trials"
        ax.set_title(
            f"Alignment Index — Simple vs Rich ({filter_lbl}, PT>300)\n"
            f"Dots = observed AI, Gray bars = null 95% CI",
            fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, axis='y', alpha=0.3)

        plt.tight_layout()
        fname = f"ai_comparison_simple_vs_rich_{filter_tag}"
        save_fig(fig, out_dir / f"{fname}.pdf")


# =============================================================================
# CSV EXPORT
# =============================================================================

def generate_csv(out_dir: Path):
    rows = []
    for vk in ['original', 'tight', 'tight2']:
        ver = VERSIONS[vk]
        for filter_tag in ['correctonly', 'alltrials']:
            for null_method in ['cov', 'shuffle']:
                for rich_cond in [False, True]:
                    # Only cov null has rich variant
                    if rich_cond and null_method != "cov":
                        continue
                    for ck in ver['case_order']:
                        results = load_case_results(
                            vk, ck, filter_tag, null_method,
                            rich_cond=rich_cond,
                            monkey_filter=_MONKEY_FILTER)
                        if not results:
                            continue
                        a_obs = [r["a_obs"] for r in results]
                        null_means = [r["null_mean"] for r in results]
                        deltas = [r["a_obs"] - r["null_mean"] for r in results]
                        n_sig = sum(1 for r in results if r.get("p_align", 1.0) < 0.05)
                        method_label = null_method
                        if rich_cond:
                            method_label += "_rich"
                        rows.append({
                            'version': vk,
                            'case': ck,
                            'filter': filter_tag,
                            'null_method': method_label,
                            'case_label': ver['cases'][ck]['label'].replace('\n', ' '),
                            'case_type': ver['cases'][ck]['type'],
                            'n_sessions': len(results),
                            'a_obs_mean': f"{np.mean(a_obs):.4f}",
                            'a_obs_std': f"{np.std(a_obs):.4f}",
                            'null_mean_mean': f"{np.mean(null_means):.4f}",
                            'delta_mean': f"{np.mean(deltas):.4f}",
                            'n_significant': n_sig,
                            'pct_significant': f"{100 * n_sig / len(results):.0f}",
                        })
    if rows:
        csv_path = out_dir / "pt300_all_versions_summary.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  [saved] {csv_path.name}")


def generate_ai_csv(out_dir: Path):
    """Generate separate CSV for Alignment Index results."""
    rows = []
    for filter_tag in ['correctonly', 'alltrials']:
        for cond_mode in ['simple', 'rich']:
            for ck in AI_CASE_ORDER:
                r = load_ai_result(ck, filter_tag, cond_mode)
                if r is None:
                    continue
                rows.append({
                    'case': ck,
                    'case_label': AI_CASE_LABELS[ck],
                    'filter': filter_tag,
                    'cond_mode': cond_mode,
                    'AI': f"{r.get('AI', float('nan')):.4f}",
                    'null_mean': f"{r.get('null_mean', float('nan')):.4f}",
                    'null_std': f"{r.get('null_std', float('nan')):.4f}",
                    'null_ci_lo': f"{r.get('null_ci_lo', float('nan')):.4f}",
                    'null_ci_hi': f"{r.get('null_ci_hi', float('nan')):.4f}",
                    'p_value': f"{r.get('p_value', float('nan')):.4f}",
                    'n_neurons': r.get('n_neurons', 0),
                    'n_sessions': r.get('n_sessions', 0),
                    'K': r.get('K', 0),
                })
    if rows:
        csv_path = out_dir / "pt300_alignment_index_summary.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  [saved] {csv_path.name}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse as _ap
    global _MONKEY_FILTER

    parser = _ap.ArgumentParser(
        description="Alignment summary — cos_comparison figures")
    parser.add_argument("--pt_min", type=int, default=300,
                        help="PT threshold in ms (default 300)")
    parser.add_argument("--monkey", choices=["M", "S", "both"],
                        default="both",
                        help="Monkey filter (default: both → runs M and S)")
    parser.add_argument("--versions", nargs="+",
                        default=["original", "tight", "tight2"],
                        help="Axis versions to summarize")
    cli_args = parser.parse_args()

    # Build version tag prefixes for the given PT threshold
    pt_tag = f"pt{cli_args.pt_min}"
    for vk in VERSIONS:
        if vk == "original":
            VERSIONS[vk]["tag_prefix"] = f"{pt_tag}_"
        elif vk == "tight":
            VERSIONS[vk]["tag_prefix"] = f"{pt_tag}_tight_"
        elif vk == "tight2":
            VERSIONS[vk]["tag_prefix"] = f"{pt_tag}_tight2_"

    monkey_list = ["M", "S"] if cli_args.monkey == "both" else [cli_args.monkey]

    for monkey in monkey_list:
        _MONKEY_FILTER = monkey

        base_out = (PROJECT / "out"
                    / f"axis_alignment_{pt_tag}_summary"
                    / f"monkey_{monkey}")
        cos_dir = base_out / "cosine"
        cos_dir.mkdir(parents=True, exist_ok=True)

        print("=" * 80)
        print(f"PT>{cli_args.pt_min} ALIGNMENT SUMMARY — Monkey {monkey}")
        print("=" * 80)

        # Print summary table
        for vk in cli_args.versions:
            ver = VERSIONS[vk]
            print(f"\n{'━' * 70}")
            print(f"  {vk.upper()} (PT>{cli_args.pt_min}, Monkey {monkey})")
            print(f"{'━' * 70}")
            for filter_tag in ['alltrials']:
                for null_method in ['cov', 'shuffle']:
                    null_lbl = "Cov" if null_method == "cov" else "Shuffle"
                    print(f"  {filter_tag} / {null_lbl}:")
                    for ck in ver['case_order']:
                        results = load_case_results(
                            vk, ck, filter_tag, null_method,
                            monkey_filter=_MONKEY_FILTER)
                        if not results:
                            print(f"    {ver['cases'][ck]['label'].replace(chr(10),' ')}: No data")
                            continue
                        a = np.mean([r["a_obs"] for r in results])
                        n_m = np.mean([r["null_mean"] for r in results])
                        d = a - n_m
                        n_sig = sum(1 for r in results
                                    if r.get("p_align", 1.0) < 0.05)
                        tag = "ALIGNED" if d > 0 else "orthog"
                        print(f"    "
                              f"{ver['cases'][ck]['label'].replace(chr(10),' ')}: "
                              f"|cos|={a:.3f} null={n_m:.3f} Δ={d:+.3f} "
                              f"({tag}) sig={n_sig}/{len(results)}")

        # Generate cos_comparison figures
        print("\n--- GENERATING FIGURES ---")
        for vk in cli_args.versions:
            for filter_tag in ['correctonly', 'alltrials']:
                for null_method in ['cov', 'shuffle']:
                    plot_cos_comparison(vk, filter_tag, null_method, cos_dir)
                # Rich-condition covariance null
                plot_cos_comparison(vk, filter_tag, 'cov', cos_dir,
                                   rich_cond=True)

        # Window comparison (only for original version if available)
        if 'original' in cli_args.versions:
            print("\n--- WINDOW COMPARISON FIGURES ---")
            window_dir = cos_dir / "window_comparison"
            window_dir.mkdir(parents=True, exist_ok=True)
            for filter_tag in ['alltrials', 'correctonly']:
                for vk in cli_args.versions:
                    ver = VERSIONS[vk]
                    for ck in ver['case_order']:
                        if ver['cases'][ck]['type'] == 'cross':
                            plot_window_timeline(vk, ck, filter_tag,
                                                 window_dir)
                for ck in ['case_vi', 'case_vii', 'case_iv', 'case_v']:
                    plot_cross_version_windows(ck, filter_tag, window_dir)
                plot_window_summary_strip(filter_tag, window_dir)

        # CSV
        print("\n--- CSV ---")
        generate_csv(cos_dir)

        # Alignment Index (pooled) — if results are available
        print("\n--- ALIGNMENT INDEX (AI) ---")
        print_ai_summary()
        plot_ai_summary_comparison(cos_dir)
        generate_ai_csv(cos_dir)

        print(f"\n[done] Monkey {monkey} figures in: {cos_dir}")

    # Reset
    _MONKEY_FILTER = None


if __name__ == "__main__":
    main()
