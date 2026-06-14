#!/usr/bin/env python3
"""
Axis stability analysis (split-half) for trained decoding axes.

Goal
----
Quantify how stable the learned C and S axes are to trial resampling, and how
stable their mutual alignment |cos(theta)| is.

This is intentionally lightweight for cluster usage:
  - Uses selected windows from the stored axes metadata when available
  - Uses fixed regularization (stored in metadata) when available
  - Uses repeated random split-halves (default: 50 reps)

Outputs
-------
Writes a per-session JSON file named:
  stability_{sid}.json
into either:
  out_root/sacc/alignment/{tag}/              (same-alignment cases)
or
  out_root/cross_alignment/{tag}/             (cross cases)

The caller controls the output directory via --results_dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from paperflow.norm import sliding_window_cache_data

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def load_npz(p: Path) -> Dict:
    d = np.load(p, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    if "meta" in out and not isinstance(out["meta"], dict):
        try:
            out["meta"] = json.loads(out["meta"].item())
        except Exception:
            pass
    return out


def get_monkey(sid: str) -> str:
    if sid.startswith("2020"):
        return "M"
    if sid.startswith("2023"):
        return "S"
    return "Unknown"


def get_fef_area(sid: str) -> str:
    return "MFEF" if get_monkey(sid) == "M" else "SFEF"


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0:
        return np.zeros_like(v)
    return v / n


def window_mask(time_s: np.ndarray, win: Tuple[float, float]) -> np.ndarray:
    return (time_s >= win[0]) & (time_s <= win[1])


def avg_over_window(Z: np.ndarray, time_s: np.ndarray, win: Tuple[float, float]) -> np.ndarray:
    m = window_mask(time_s, win)
    if not np.any(m):
        return np.zeros((Z.shape[0], Z.shape[2]), dtype=np.float64)
    return Z[:, m, :].mean(axis=1).astype(np.float64)


def trial_mask(cache: Dict, orientation: str, pt_min_ms: Optional[float]) -> np.ndarray:
    N = cache["Z"].shape[0]
    keep = np.ones(N, dtype=bool)

    # Correct trials only when label is available
    keep &= cache.get("lab_is_correct", np.ones(N, dtype=bool)).astype(bool)

    if orientation != "pooled" and "lab_orientation" in cache:
        keep &= (cache["lab_orientation"].astype(str) == orientation)

    if pt_min_ms is not None and "lab_PT_ms" in cache:
        PT = cache["lab_PT_ms"].astype(float)
        keep &= np.isfinite(PT) & (PT >= float(pt_min_ms))

    return keep


def get_cache_sigma(cache: Dict, axes_meta: Dict) -> np.ndarray:
    """Per-unit sigma used for z-scoring in this cache (best-effort)."""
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
    else:
        Z = cache["Z"]
        Zf = Z.reshape(-1, Z.shape[-1]).astype(np.float64)
        sd = np.nanstd(Zf, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-10)] = 1.0
    return sd


def convert_axis_to_raw(axis_Z: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return axis_Z / sigma


def convert_axis_to_standardized(axis_raw: np.ndarray, sigma_ref: np.ndarray) -> np.ndarray:
    return unit_vec(axis_raw * sigma_ref)


def compute_balancing_weights_for_S(yS_pm1: np.ndarray, yC_pm1: np.ndarray) -> np.ndarray:
    ok = np.isfinite(yS_pm1) & np.isfinite(yC_pm1)
    yS = yS_pm1[ok]
    yC = yC_pm1[ok]
    w = np.ones(ok.sum(), dtype=float)
    for sign_s in (0, 1):
        for sign_c in (0, 1):
            m = ((yS > 0) == bool(sign_s)) & ((yC > 0) == bool(sign_c))
            cnt = m.sum()
            if cnt > 0:
                w[m] = 1.0 / cnt
    w_full = np.zeros(len(yS_pm1), dtype=float)
    w_full[ok] = w
    return w_full


def fit_binary_fixed_param(
    X: np.ndarray,
    y_pm1: np.ndarray,
    method: str,
    fixed_param: Optional[float],
    sample_weight: Optional[np.ndarray] = None,
    lda_shrinkage: str = "auto",
) -> np.ndarray:
    ok = np.isfinite(y_pm1)
    Xk = X[ok]
    yk = y_pm1[ok]
    y01 = (yk > 0).astype(int)
    if Xk.shape[0] < 20 or np.unique(y01).size < 2:
        return np.zeros(X.shape[1], dtype=np.float64)

    sw = None if sample_weight is None else sample_weight[ok]

    if method == "logreg":
        Cval = 1.0 if fixed_param is None or not np.isfinite(fixed_param) else float(fixed_param)
        clf = LogisticRegression(
            penalty="l2",
            C=Cval,
            solver="liblinear",
            class_weight="balanced",
            max_iter=2000,
        )
        clf.fit(Xk, y01, sample_weight=sw)
        return clf.coef_.ravel().astype(np.float64)
    if method == "svm":
        Cval = 1.0 if fixed_param is None or not np.isfinite(fixed_param) else float(fixed_param)
        n_samples, n_features = Xk.shape
        dual = (n_samples < n_features)
        clf = LinearSVC(C=Cval, class_weight="balanced", max_iter=5000, dual=dual)
        clf.fit(Xk, y01, sample_weight=sw)
        return clf.coef_.ravel().astype(np.float64)
    if method == "lda":
        shrink = lda_shrinkage if lda_shrinkage != "none" else None
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrink)
        clf.fit(Xk, y01, sample_weight=sw)
        return clf.coef_.ravel().astype(np.float64)
    raise ValueError(f"Unknown method: {method!r}")


def stratified_split_half(y_pm1: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return two index arrays with approximate class balance."""
    ok = np.isfinite(y_pm1)
    idx = np.where(ok)[0]
    y = (y_pm1[ok] > 0).astype(int)
    idx0 = idx[y == 0]
    idx1 = idx[y == 1]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    h0 = len(idx0) // 2
    h1 = len(idx1) // 2
    a = np.concatenate([idx0[:h0], idx1[:h1]])
    b = np.concatenate([idx0[h0:], idx1[h1:]])
    rng.shuffle(a)
    rng.shuffle(b)
    return a, b


def _get_axes_meta(d: Dict) -> Dict:
    meta = d.get("meta", {})
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    return meta if isinstance(meta, dict) else {}


def _get_selected_win(meta: Dict, key: str, fallback: Tuple[float, float]) -> Tuple[float, float]:
    v = meta.get(key)
    if v is None:
        return fallback
    try:
        return (float(v[0]), float(v[1]))
    except Exception:
        return fallback


def _get_fixed_param(meta: Dict, key: str) -> Optional[float]:
    v = meta.get(key)
    if v is None:
        return None
    try:
        v = float(v)
    except Exception:
        return None
    return v if np.isfinite(v) else None


def _apply_sliding_window(cache: Dict, align: str, sliding_window_ms: float, sliding_step_ms: float) -> Dict:
    if sliding_window_ms <= 0 or sliding_step_ms <= 0:
        return cache
    native_bin_ms = 10.0 if align == "stim" else 5.0
    sw_bins = int(sliding_window_ms / native_bin_ms)
    sw_step = int(sliding_step_ms / native_bin_ms)
    if sw_bins <= 0 or sw_step <= 0:
        return cache
    cache_sw, _ = sliding_window_cache_data(cache, sw_bins, sw_step)
    return cache_sw


def compute_stability_same_cache(
    Z: np.ndarray,
    time_s: np.ndarray,
    yC: np.ndarray,
    yS: np.ndarray,
    winC: Tuple[float, float],
    winS: Tuple[float, float],
    fixedC: Optional[float],
    fixedS: Optional[float],
    clf_binary: str,
    lda_shrinkage: str,
    n_reps: int,
    seed: int,
) -> Dict:
    rng = np.random.default_rng(seed)
    Xc = avg_over_window(Z, time_s, winC)
    Xs = avg_over_window(Z, time_s, winS)
    wS_balance = compute_balancing_weights_for_S(yS, yC)

    stabC = []
    stabS = []
    align_half = []

    # Full-data axes (for reference)
    sC_full = unit_vec(fit_binary_fixed_param(Xc, yC, clf_binary, fixedC, None, lda_shrinkage))
    sS_full = unit_vec(fit_binary_fixed_param(Xs, yS, clf_binary, fixedS, wS_balance, lda_shrinkage))
    a_full = float(abs(np.dot(sC_full, sS_full)))

    for _ in range(n_reps):
        i1, i2 = stratified_split_half(yC, rng)
        sC_1 = unit_vec(fit_binary_fixed_param(Xc[i1], yC[i1], clf_binary, fixedC, None, lda_shrinkage))
        sC_2 = unit_vec(fit_binary_fixed_param(Xc[i2], yC[i2], clf_binary, fixedC, None, lda_shrinkage))
        stabC.append(float(abs(np.dot(sC_1, sC_2))))

        j1, j2 = stratified_split_half(yS, rng)
        wS_bal_1 = compute_balancing_weights_for_S(yS[j1], yC[j1])
        wS_bal_2 = compute_balancing_weights_for_S(yS[j2], yC[j2])
        sS_1 = unit_vec(fit_binary_fixed_param(Xs[j1], yS[j1], clf_binary, fixedS, wS_bal_1, lda_shrinkage))
        sS_2 = unit_vec(fit_binary_fixed_param(Xs[j2], yS[j2], clf_binary, fixedS, wS_bal_2, lda_shrinkage))
        stabS.append(float(abs(np.dot(sS_1, sS_2))))

        # Alignment within each half (use matched halves by index intersection)
        # Use half 1 indices for both tasks where possible
        k = np.intersect1d(i1, j1, assume_unique=False)
        if k.size >= 40:
            sC_h = unit_vec(fit_binary_fixed_param(Xc[k], yC[k], clf_binary, fixedC, None, lda_shrinkage))
            wS_bal_h = compute_balancing_weights_for_S(yS[k], yC[k])
            sS_h = unit_vec(fit_binary_fixed_param(Xs[k], yS[k], clf_binary, fixedS, wS_bal_h, lda_shrinkage))
            align_half.append(float(abs(np.dot(sC_h, sS_h))))
        else:
            align_half.append(np.nan)

    align_half = np.asarray(align_half, dtype=float)
    return {
        "a_refit_full": a_full,
        "stabC_split_half_mean": float(np.nanmean(stabC)),
        "stabC_split_half_std": float(np.nanstd(stabC)),
        "stabS_split_half_mean": float(np.nanmean(stabS)),
        "stabS_split_half_std": float(np.nanstd(stabS)),
        "align_split_half_mean": float(np.nanmean(align_half)),
        "align_split_half_std": float(np.nanstd(align_half)),
        "n_reps": int(n_reps),
        "seed": int(seed),
    }


def compute_stability_cross(
    Z_C: np.ndarray,
    time_C: np.ndarray,
    yC_C: np.ndarray,
    Z_S: np.ndarray,
    time_S: np.ndarray,
    yS_S: np.ndarray,
    yC_S: np.ndarray,
    winC: Tuple[float, float],
    winS: Tuple[float, float],
    fixedC: Optional[float],
    fixedS: Optional[float],
    sigma_C: np.ndarray,
    sigma_S: np.ndarray,
    clf_binary: str,
    lda_shrinkage: str,
    n_reps: int,
    seed: int,
) -> Dict:
    """
    Cross stability:
      - C axis refit on C-cache trials
      - S axis refit on S-cache trials
      - Compare in a common standardized space (sigma_ref from combined trial features)
    """
    rng = np.random.default_rng(seed)

    Xc = avg_over_window(Z_C, time_C, winC)
    Xs = avg_over_window(Z_S, time_S, winS)
    sigma_ref = np.std(np.vstack([Xc, Xs]), axis=0, ddof=1)
    sigma_ref[~np.isfinite(sigma_ref) | (sigma_ref < 1e-8)] = 1.0

    # Full-data axes (refit) in standardized space
    wC = fit_binary_fixed_param(Xc, yC_C, clf_binary, fixedC, None, lda_shrinkage)
    sC_std = convert_axis_to_standardized(convert_axis_to_raw(unit_vec(wC), sigma_C), sigma_ref)

    wS_bal = compute_balancing_weights_for_S(yS_S, yC_S)
    wS = fit_binary_fixed_param(Xs, yS_S, clf_binary, fixedS, wS_bal, lda_shrinkage)
    sS_std = convert_axis_to_standardized(convert_axis_to_raw(unit_vec(wS), sigma_S), sigma_ref)

    a_full = float(abs(np.dot(sC_std, sS_std)))

    stabC = []
    stabS = []
    align_half = []

    for _ in range(n_reps):
        i1, i2 = stratified_split_half(yC_C, rng)
        wC_1 = fit_binary_fixed_param(Xc[i1], yC_C[i1], clf_binary, fixedC, None, lda_shrinkage)
        wC_2 = fit_binary_fixed_param(Xc[i2], yC_C[i2], clf_binary, fixedC, None, lda_shrinkage)
        sC_1 = convert_axis_to_standardized(convert_axis_to_raw(unit_vec(wC_1), sigma_C), sigma_ref)
        sC_2 = convert_axis_to_standardized(convert_axis_to_raw(unit_vec(wC_2), sigma_C), sigma_ref)
        stabC.append(float(abs(np.dot(sC_1, sC_2))))

        j1, j2 = stratified_split_half(yS_S, rng)
        wS_bal_1 = compute_balancing_weights_for_S(yS_S[j1], yC_S[j1])
        wS_bal_2 = compute_balancing_weights_for_S(yS_S[j2], yC_S[j2])
        wS_1 = fit_binary_fixed_param(Xs[j1], yS_S[j1], clf_binary, fixedS, wS_bal_1, lda_shrinkage)
        wS_2 = fit_binary_fixed_param(Xs[j2], yS_S[j2], clf_binary, fixedS, wS_bal_2, lda_shrinkage)
        sS_1 = convert_axis_to_standardized(convert_axis_to_raw(unit_vec(wS_1), sigma_S), sigma_ref)
        sS_2 = convert_axis_to_standardized(convert_axis_to_raw(unit_vec(wS_2), sigma_S), sigma_ref)
        stabS.append(float(abs(np.dot(sS_1, sS_2))))

        align_half.append(float(abs(np.dot(sC_1, sS_1))))

    return {
        "a_refit_full": a_full,
        "stabC_split_half_mean": float(np.nanmean(stabC)),
        "stabC_split_half_std": float(np.nanstd(stabC)),
        "stabS_split_half_mean": float(np.nanmean(stabS)),
        "stabS_split_half_std": float(np.nanstd(stabS)),
        "align_split_half_mean": float(np.nanmean(align_half)),
        "align_split_half_std": float(np.nanstd(align_half)),
        "n_reps": int(n_reps),
        "seed": int(seed),
    }


def main():
    ap = argparse.ArgumentParser(description="Axis stability (split-half) analysis")
    ap.add_argument("--sid", required=True)
    ap.add_argument("--out_root", default="out", help="Output root directory (out or out_nofilter)")
    ap.add_argument("--mode", default="same", choices=["same", "cross"], help="same: one cache has both C and S; cross: separate C and S caches")

    # Same-cache mode args
    ap.add_argument("--align", default="sacc", choices=["stim", "sacc"], help="Cache alignment (same mode)")
    ap.add_argument("--axes_tag", default=None, help="Axes tag directory name (same mode; required if --mode same)")
    ap.add_argument("--orientation", default="pooled", help="Orientation filter (same mode)")

    # Cross mode args
    ap.add_argument("--align_C", default="stim", choices=["stim", "sacc"])
    ap.add_argument("--axes_tag_C", default=None)
    ap.add_argument("--orientation_C", default="pooled")
    ap.add_argument("--align_S", default="sacc", choices=["stim", "sacc"])
    ap.add_argument("--axes_tag_S", default=None)
    ap.add_argument("--orientation_S", default="pooled")
    ap.add_argument("--pt_min_ms", type=float, default=200.0)
    ap.add_argument("--sliding_window_ms", type=float, default=20.0)
    ap.add_argument("--sliding_step_ms", type=float, default=10.0)
    ap.add_argument("--n_reps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clf_binary", default="logreg", choices=["logreg", "svm", "lda"])
    ap.add_argument("--lda_shrinkage", default="auto")
    ap.add_argument("--results_dir", required=True, help="Directory to write stability_{sid}.json")

    args = ap.parse_args()
    out_root = Path(args.out_root)
    sid = args.sid
    area = get_fef_area(sid)

    if args.mode == "same":
        cache_path = out_root / args.align / sid / "caches" / f"area_{area}.npz"
        axes_path = out_root / args.align / sid / "axes" / args.axes_tag / f"axes_{area}.npz"
        if not cache_path.exists() or not axes_path.exists():
            raise SystemExit(f"Missing cache or axes: {cache_path} / {axes_path}")

        cache = load_npz(cache_path)
        axes = load_npz(axes_path)
        meta = _get_axes_meta(axes)

        cache = _apply_sliding_window(cache, args.align, args.sliding_window_ms, args.sliding_step_ms)
        keep = trial_mask(cache, args.orientation, args.pt_min_ms)
        Z = cache["Z"][keep].astype(np.float64)
        time_s = cache["time"].astype(float)
        yC = cache.get("lab_C", np.full(cache["Z"].shape[0], np.nan))[keep].astype(float)
        yS = cache.get("lab_S", np.full(cache["Z"].shape[0], np.nan))[keep].astype(float)
        if np.isfinite(yC).sum() < 40 or np.isfinite(yS).sum() < 40:
            raise SystemExit(f"Not enough valid trials for stability: C={np.isfinite(yC).sum()}, S={np.isfinite(yS).sum()}")

        winC = _get_selected_win(meta, "winC_selected", fallback=(-0.20, 0.00))
        winS = _get_selected_win(meta, "winS_selected", fallback=(-0.20, 0.00))
        fixedC = _get_fixed_param(meta, "sC_C")
        fixedS = _get_fixed_param(meta, "sS_C")

        res = compute_stability_same_cache(
            Z=Z,
            time_s=time_s,
            yC=yC,
            yS=yS,
            winC=winC,
            winS=winS,
            fixedC=fixedC,
            fixedS=fixedS,
            clf_binary=args.clf_binary,
            lda_shrinkage=args.lda_shrinkage,
            n_reps=args.n_reps,
            seed=args.seed,
        )

        payload = {
            "sid": sid,
            "area": area,
            "monkey": get_monkey(sid),
            "analysis": "axis_stability_split_half",
            "mode": "same",
            "align": args.align,
            "axes_tag": args.axes_tag,
            "orientation": args.orientation,
            "pt_min_ms": float(args.pt_min_ms),
            "sliding_window_ms": float(args.sliding_window_ms),
            "sliding_step_ms": float(args.sliding_step_ms),
            "clf_binary": args.clf_binary,
            "lda_shrinkage": args.lda_shrinkage,
            "winC_selected": list(winC),
            "winS_selected": list(winS),
            "fixed_param_C": (None if fixedC is None else float(fixedC)),
            "fixed_param_S": (None if fixedS is None else float(fixedS)),
            "n_trials": int(Z.shape[0]),
            **res,
        }
    else:
        if args.axes_tag_C is None or args.axes_tag_S is None:
            raise SystemExit("cross mode requires --axes_tag_C and --axes_tag_S")

        cache_path_C = out_root / args.align_C / sid / "caches" / f"area_{area}.npz"
        cache_path_S = out_root / args.align_S / sid / "caches" / f"area_{area}.npz"
        axes_path_C = out_root / args.align_C / sid / "axes" / args.axes_tag_C / f"axes_{area}.npz"
        axes_path_S = out_root / args.align_S / sid / "axes" / args.axes_tag_S / f"axes_{area}.npz"
        if not (cache_path_C.exists() and cache_path_S.exists() and axes_path_C.exists() and axes_path_S.exists()):
            raise SystemExit("Missing cache/axes for cross mode.")

        cache_C = load_npz(cache_path_C)
        cache_S = load_npz(cache_path_S)
        axes_C = load_npz(axes_path_C)
        axes_S = load_npz(axes_path_S)
        meta_C = _get_axes_meta(axes_C)
        meta_S = _get_axes_meta(axes_S)

        cache_C = _apply_sliding_window(cache_C, args.align_C, args.sliding_window_ms, args.sliding_step_ms)
        cache_S = _apply_sliding_window(cache_S, args.align_S, args.sliding_window_ms, args.sliding_step_ms)

        keep_C = trial_mask(cache_C, args.orientation_C, args.pt_min_ms)
        keep_S = trial_mask(cache_S, args.orientation_S, args.pt_min_ms)
        Z_C = cache_C["Z"][keep_C].astype(np.float64)
        Z_S = cache_S["Z"][keep_S].astype(np.float64)
        time_C = cache_C["time"].astype(float)
        time_S = cache_S["time"].astype(float)
        yC_C = cache_C.get("lab_C", np.full(cache_C["Z"].shape[0], np.nan))[keep_C].astype(float)
        yS_S = cache_S.get("lab_S", np.full(cache_S["Z"].shape[0], np.nan))[keep_S].astype(float)
        yC_S = cache_S.get("lab_C", np.full(cache_S["Z"].shape[0], np.nan))[keep_S].astype(float)

        if np.isfinite(yC_C).sum() < 40 or np.isfinite(yS_S).sum() < 40:
            raise SystemExit("Not enough valid trials for cross stability.")

        winC = _get_selected_win(meta_C, "winC_selected", fallback=(0.05, 0.25) if args.align_C == "stim" else (-0.20, 0.00))
        winS = _get_selected_win(meta_S, "winS_selected", fallback=(-0.20, 0.00) if args.align_S == "sacc" else (0.05, 0.25))
        fixedC = _get_fixed_param(meta_C, "sC_C")
        fixedS = _get_fixed_param(meta_S, "sS_C")

        sigma_C = get_cache_sigma(cache_C, meta_C)
        sigma_S = get_cache_sigma(cache_S, meta_S)

        res = compute_stability_cross(
            Z_C=Z_C,
            time_C=time_C,
            yC_C=yC_C,
            Z_S=Z_S,
            time_S=time_S,
            yS_S=yS_S,
            yC_S=yC_S,
            winC=winC,
            winS=winS,
            fixedC=fixedC,
            fixedS=fixedS,
            sigma_C=sigma_C,
            sigma_S=sigma_S,
            clf_binary=args.clf_binary,
            lda_shrinkage=args.lda_shrinkage,
            n_reps=args.n_reps,
            seed=args.seed,
        )

        payload = {
            "sid": sid,
            "area": area,
            "monkey": get_monkey(sid),
            "analysis": "axis_stability_split_half",
            "mode": "cross",
            "align_C": args.align_C,
            "axes_tag_C": args.axes_tag_C,
            "orientation_C": args.orientation_C,
            "align_S": args.align_S,
            "axes_tag_S": args.axes_tag_S,
            "orientation_S": args.orientation_S,
            "pt_min_ms": float(args.pt_min_ms),
            "sliding_window_ms": float(args.sliding_window_ms),
            "sliding_step_ms": float(args.sliding_step_ms),
            "clf_binary": args.clf_binary,
            "lda_shrinkage": args.lda_shrinkage,
            "winC_selected": list(winC),
            "winS_selected": list(winS),
            "fixed_param_C": (None if fixedC is None else float(fixedC)),
            "fixed_param_S": (None if fixedS is None else float(fixedS)),
            "n_trials_C": int(Z_C.shape[0]),
            "n_trials_S": int(Z_S.shape[0]),
            **res,
        }

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"stability_{sid}.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()

