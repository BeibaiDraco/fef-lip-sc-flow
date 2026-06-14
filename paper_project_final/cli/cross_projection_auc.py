#!/usr/bin/env python3
"""
Cross-Projection AUC Over Time — Orthogonality Test

For each time bin, projects every trial onto sC and sS, then computes 4 AUCs:
  1. C from sC  (same-axis, should be high)
  2. S from sS  (same-axis, should be high)
  3. S from sC  (cross-axis, ~0.5 if orthogonal)
  4. C from sS  (cross-axis, ~0.5 if orthogonal)

Produces one figure per monkey (mean +/- SEM across sessions).

Uses sS_raw (not sS_inv) to test natural geometry.

MODES (same CLI interface as cross_projection_plot.py):
  --mode same  : Both axes from same cache (cases i, ii, iii)
  --mode cross : C axis from stim cache, S axis from sacc cache (cases iv-vii)

USAGE:
  python cli/cross_projection_auc.py --mode same --monkey M \\
    --sid_list sid_list.txt --out_root out \\
    --axes_tag axes_peakbin_saccCS-sacc-horizontal-20mssw-pt300 \\
    --orientation horizontal --win_C -0.30 0.00 --win_S -0.30 0.00 \\
    --pt_min_ms 300 --tag pt300_case_i_correctonly
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paperflow.axes import auc_binary_scores
from paperflow.norm import sliding_window_cache_data

# Reuse utilities from cross_projection_plot
from cli.cross_projection_plot import (
    load_npz,
    get_monkey,
    get_fef_area,
    unit_vec,
    trial_mask,
    qc_check,
    get_cache_sigma,
)


AUC_KEYS = ["C_from_sC", "S_from_sS", "S_from_sC", "C_from_sS"]


# =============================================================================
# Per-session AUC computation
# =============================================================================

def compute_cross_auc(
    Z: np.ndarray,          # (N_trials, B, U)
    time_s: np.ndarray,     # (B,)
    sC: np.ndarray,         # (U,)
    sS: np.ndarray,         # (U,)
    C_labels: np.ndarray,   # (N_trials,)
    S_labels: np.ndarray,   # (N_trials,)
) -> Optional[Dict[str, np.ndarray]]:
    """
    Compute 4 AUC curves over time for one session.

    Returns dict with keys in AUC_KEYS, each shape (B,), or None if
    insufficient data.
    """
    valid = np.isfinite(C_labels) & np.isfinite(S_labels)
    if valid.sum() < 10:
        return None

    Z_v = Z[valid]
    C_v = C_labels[valid]
    S_v = S_labels[valid]
    B = len(time_s)
    sC = unit_vec(sC)
    sS = unit_vec(sS)

    auc = {k: np.full(B, np.nan) for k in AUC_KEYS}
    for t in range(B):
        Xt = Z_v[:, t, :]          # (N_valid, U)
        proj_sC = Xt @ sC          # (N_valid,)
        proj_sS = Xt @ sS          # (N_valid,)

        auc["C_from_sC"][t] = auc_binary_scores(proj_sC, C_v)
        auc["S_from_sS"][t] = auc_binary_scores(proj_sS, S_v)
        auc["S_from_sC"][t] = auc_binary_scores(proj_sC, S_v)   # cross
        auc["C_from_sS"][t] = auc_binary_scores(proj_sS, C_v)   # cross

    return auc


# =============================================================================
# Session collection: same-alignment
# =============================================================================

def collect_same_auc(
    out_root: Path,
    sids: List[str],
    axes_tag: str,
    orientation: str,
    pt_min_ms: float,
    sliding_window_bins: int,
    sliding_step_bins: int,
    qc_threshold_C: float = 0.65,
    qc_threshold_S: float = 0.65,
) -> List[Dict]:
    """Load sessions and compute per-session AUC curves (same-alignment)."""
    results = []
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

        sC = axes_data.get("sC", np.array([])).ravel()
        sS_raw = axes_data.get("sS_raw", np.array([])).ravel()
        if sC.size == 0 or sS_raw.size == 0:
            continue

        keep = trial_mask(cache, orientation, pt_min_ms)
        N_all = cache["Z"].shape[0]
        Z = cache["Z"][keep].astype(float)
        time_s = cache["time"].astype(float)
        C_labels = cache.get("lab_C", np.full(N_all, np.nan))[keep].astype(float)
        S_labels = cache.get("lab_S", np.full(N_all, np.nan))[keep].astype(float)

        auc = compute_cross_auc(Z, time_s, sC, sS_raw, C_labels, S_labels)
        if auc is None:
            print(f"  [skip] {sid}: insufficient data")
            continue

        print(f"  [ok] {sid}: {keep.sum()} trials, {Z.shape[2]} units")
        results.append({"sid": sid, "time_s": time_s, "auc": auc})

    return results


# =============================================================================
# Session collection: cross-alignment
# =============================================================================

def collect_cross_auc(
    out_root: Path,
    sids: List[str],
    axes_tag_C: str, align_C: str, orientation_C: str,
    axes_tag_S: str, align_S: str, orientation_S: str,
    pt_min_ms: float,
    qc_threshold_C: float = 0.65,
    qc_threshold_S: float = 0.65,
    data_cache: str = "S",
) -> List[Dict]:
    """Load sessions and compute per-session AUC curves (cross-alignment)."""
    results = []
    for sid in sids:
        area = get_fef_area(sid)

        cache_path_C = out_root / align_C / sid / "caches" / f"area_{area}.npz"
        cache_path_S = out_root / align_S / sid / "caches" / f"area_{area}.npz"
        axes_path_C = out_root / align_C / sid / "axes" / axes_tag_C / f"axes_{area}.npz"
        axes_path_S = out_root / align_S / sid / "axes" / axes_tag_S / f"axes_{area}.npz"

        if not all(p.exists() for p in [cache_path_C, cache_path_S,
                                         axes_path_C, axes_path_S]):
            continue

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

        meta_C = axes_C_data.get("meta", {})
        meta_S = axes_S_data.get("meta", {})
        if isinstance(meta_C, str):
            meta_C = json.loads(meta_C)
        if isinstance(meta_S, str):
            meta_S = json.loads(meta_S)

        sigma_C = get_cache_sigma(cache_C, meta_C)
        sigma_S = get_cache_sigma(cache_S, meta_S)

        if data_cache == "S":
            sC_proj = unit_vec(sC_Z * (sigma_S / sigma_C))
            sS_proj = unit_vec(sS_Z)
            data_src = cache_S
            data_orientation = orientation_S
            native_bin = 5.0
        else:
            sC_proj = unit_vec(sC_Z)
            sS_proj = unit_vec(sS_Z * (sigma_C / sigma_S))
            data_src = cache_C
            data_orientation = orientation_C
            native_bin = 10.0 if align_C == "stim" else 5.0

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

        auc = compute_cross_auc(Z, time_s, sC_proj, sS_proj, C_labels, S_labels)
        if auc is None:
            print(f"  [skip] {sid}: insufficient data")
            continue

        src_lbl = "S-cache" if data_cache == "S" else "C-cache"
        print(f"  [ok] {sid}: {keep.sum()} trials ({src_lbl}), {Z.shape[2]} units")
        results.append({"sid": sid, "time_s": time_s, "auc": auc})

    return results


# =============================================================================
# Aggregation and plotting
# =============================================================================

def aggregate_auc(results: List[Dict]) -> Optional[Dict]:
    """Average per-session AUC curves with SEM."""
    if not results:
        return None

    time_s = results[0]["time_s"]
    B = len(time_s)

    # Only keep sessions with matching time length
    valid = [r for r in results if len(r["time_s"]) == B]
    if len(valid) < 1:
        return None

    agg = {"time_s": time_s, "n_sessions": len(valid)}
    for key in AUC_KEYS:
        mat = np.array([r["auc"][key] for r in valid])   # (J, B)
        agg[f"{key}_mean"] = np.nanmean(mat, axis=0)
        if len(valid) > 1:
            agg[f"{key}_sem"] = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(len(valid))
        else:
            agg[f"{key}_sem"] = np.zeros(B)
        agg[f"{key}_mat"] = mat

    return agg


CURVE_STYLE = {
    "C_from_sC": dict(color="#2266CC", ls="-",  lw=2.0, label="C from sC (same)"),
    "S_from_sS": dict(color="#CC3333", ls="-",  lw=2.0, label="S from sS (same)"),
    "S_from_sC": dict(color="#CC3333", ls="--", lw=1.8, label="S from sC (cross)"),
    "C_from_sS": dict(color="#2266CC", ls="--", lw=1.8, label="C from sS (cross)"),
}


def make_cross_auc_figure(
    agg: Dict,
    monkey: str = "",
    case_label: str = "",
    save_base: Optional[Path] = None,
):
    """Generate the cross-projection AUC figure."""
    time_ms = agg["time_s"] * 1000.0
    n_sess = agg["n_sessions"]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for key in AUC_KEYS:
        mean = agg[f"{key}_mean"]
        sem = agg[f"{key}_sem"]
        style = CURVE_STYLE[key]
        ax.plot(time_ms, mean, **style, zorder=3)
        ax.fill_between(time_ms, mean - sem, mean + sem,
                        color=style["color"], alpha=0.12)

    ax.axhline(0.5, color="gray", lw=1.0, ls=":", zorder=1, label="chance")
    ax.axvline(0.0, color="k", lw=0.8, ls="--", alpha=0.5, zorder=1)

    ax.set_xlabel("Time (ms)", fontsize=12)
    ax.set_ylabel("AUC", fontsize=12)
    ax.set_ylim(0.3, 1.05)
    ax.set_title(
        f"Cross-Projection AUC — Monkey {monkey} "
        f"(n={n_sess} sessions)\n{case_label}",
        fontsize=11,
    )
    ax.legend(fontsize=8, loc="best", framealpha=0.9)
    ax.tick_params(labelsize=10)
    fig.tight_layout()

    if save_base:
        save_base.parent.mkdir(parents=True, exist_ok=True)
        for ext in [".png", ".pdf"]:
            fig.savefig(save_base.with_suffix(ext), dpi=300, bbox_inches="tight")
        print(f"  [saved] {save_base.stem} (.png, .pdf)")

    plt.close(fig)


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Cross-projection AUC over time (orthogonality test).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--sid_list", required=True)
    parser.add_argument("--monkey", required=True, choices=["M", "S"])
    parser.add_argument("--mode", choices=["same", "cross"], required=True)
    parser.add_argument("--out_root", default="out")

    # Same-alignment
    parser.add_argument("--axes_tag")
    parser.add_argument("--orientation", default="horizontal")

    # Cross-alignment
    parser.add_argument("--align_C", default="stim", choices=["stim", "sacc"])
    parser.add_argument("--axes_tag_C")
    parser.add_argument("--orientation_C", default="horizontal")
    parser.add_argument("--align_S", default="sacc", choices=["stim", "sacc"])
    parser.add_argument("--axes_tag_S")
    parser.add_argument("--orientation_S", default="horizontal")
    parser.add_argument("--data_cache", default="S", choices=["S", "C"])

    # Windows (unused for AUC but kept for sbatch compatibility)
    parser.add_argument("--win_C", nargs=2, type=float, default=[-0.20, -0.10])
    parser.add_argument("--win_S", nargs=2, type=float, default=[-0.10, 0.00])

    # Common
    parser.add_argument("--pt_min_ms", type=float, default=200.0)
    parser.add_argument("--qc_threshold_C", type=float, default=0.65)
    parser.add_argument("--qc_threshold_S", type=float, default=0.65)
    parser.add_argument("--sliding_window_ms", type=float, default=20.0)
    parser.add_argument("--sliding_step_ms", type=float, default=10.0)

    parser.add_argument("--tag", default="cross_auc")

    args = parser.parse_args()
    out_root = Path(args.out_root)

    # Load session list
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

    # Output directory: out/tdr/{pt_prefix}/{tag}/
    pt_prefix = args.tag.split("_case_")[0] if "_case_" in args.tag else args.tag
    save_dir = out_root / "tdr" / pt_prefix / args.tag
    save_dir.mkdir(parents=True, exist_ok=True)

    # Sliding window params
    native_bin_ms = 5.0
    sw_bins = int(args.sliding_window_ms / native_bin_ms)
    sw_step = int(args.sliding_step_ms / native_bin_ms)

    print("=" * 70)
    print("CROSS-PROJECTION AUC (orthogonality test)")
    print("=" * 70)
    print(f"[info] Mode: {args.mode}, Monkey: {args.monkey}")
    print(f"[info] Sessions: {len(sids)}")
    print(f"[info] Tag: {args.tag}")

    # Collect per-session AUC curves
    if args.mode == "same":
        if not args.axes_tag:
            raise SystemExit("--axes_tag required for same mode")
        results = collect_same_auc(
            out_root, sids, args.axes_tag, args.orientation,
            args.pt_min_ms, sw_bins, sw_step,
            qc_threshold_C=args.qc_threshold_C,
            qc_threshold_S=args.qc_threshold_S,
        )
    else:
        if not args.axes_tag_C or not args.axes_tag_S:
            raise SystemExit("--axes_tag_C and --axes_tag_S required for cross mode")
        results = collect_cross_auc(
            out_root, sids,
            args.axes_tag_C, args.align_C, args.orientation_C,
            args.axes_tag_S, args.align_S, args.orientation_S,
            args.pt_min_ms,
            qc_threshold_C=args.qc_threshold_C,
            qc_threshold_S=args.qc_threshold_S,
            data_cache=args.data_cache,
        )

    print(f"\n[info] Collected {len(results)} sessions")

    if not results:
        print("[skip] No valid sessions — no figure generated")
        return

    # Aggregate
    agg = aggregate_auc(results)
    if agg is None:
        print("[skip] Aggregation failed")
        return

    # Plot
    save_base = save_dir / f"cross_auc_monkey_{args.monkey}"
    make_cross_auc_figure(
        agg, monkey=args.monkey, case_label=args.tag,
        save_base=save_base,
    )

    # Save data as NPZ
    npz_path = save_base.with_suffix(".npz")
    npz_data = {
        "time_s": agg["time_s"],
        "n_sessions": np.array([agg["n_sessions"]]),
        "monkey": np.array([args.monkey]),
        "tag": np.array([args.tag]),
        "pt_min_ms": np.array([args.pt_min_ms]),
    }
    for key in AUC_KEYS:
        npz_data[f"{key}_mean"] = agg[f"{key}_mean"]
        npz_data[f"{key}_sem"] = agg[f"{key}_sem"]
        npz_data[f"{key}_mat"] = agg[f"{key}_mat"]
    np.savez_compressed(npz_path, **npz_data)
    print(f"  [saved] {npz_path}")

    # Summary JSON
    json_path = save_base.with_suffix(".json")
    json_data = {
        "monkey": args.monkey,
        "tag": args.tag,
        "mode": args.mode,
        "n_sessions": int(agg["n_sessions"]),
        "pt_min_ms": args.pt_min_ms,
        "sids": [r["sid"] for r in results],
    }
    for key in AUC_KEYS:
        m = agg[f"{key}_mean"]
        json_data[f"{key}_peak"] = float(np.nanmax(m))
        json_data[f"{key}_mean_overall"] = float(np.nanmean(m))
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"  [saved] {json_path}")

    # Copy to summary directory
    summary_dir = (out_root / f"axis_alignment_{pt_prefix}_summary"
                   / f"monkey_{args.monkey}" / "cross_auc")
    summary_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    for ext in [".png", ".pdf"]:
        src = save_base.with_suffix(ext)
        if src.exists():
            shutil.copy2(src, summary_dir / src.name)
    print(f"  [copied to] {summary_dir}")

    print(f"\n{'=' * 70}")
    print(f"[done] Cross-projection AUC: {save_base}")
    print("=" * 70)


if __name__ == "__main__":
    main()
