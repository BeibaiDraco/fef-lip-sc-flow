#!/usr/bin/env python3
"""
Behavioral Accuracy Analysis: C×S Interaction by Orientation

Tests the prediction that aligned neural geometry (Monkey S vertical)
produces a C×S interaction in accuracy, while orthogonal geometry
(Monkey S horizontal, Monkey M both) does not.

Reads raw trial data from RCT_02/{sid}/trials.parquet and computes:
  1. Overall accuracy by monkey × orientation
  2. 4-cell accuracy table (C×S) by monkey × orientation
  3. T-effect (T = C×S target configuration) per session
  4. C×S interaction decomposition (main effects vs interaction)
  5. Paired tests: interaction differs between orientations

Figures produced:
  - accuracy_by_orientation.png      : bar chart of overall accuracy
  - interaction_CxS_monkey_{M|S}.png : 4-cell interaction plot per monkey
  - T_effect_per_session.png         : per-session T-effect dot plots
  - summary table in JSON + printed

USAGE:
  python cli/behavioral_accuracy.py \\
    --data_root RCT_02 --sid_list sid_list.txt \\
    --out_dir out/behavioral --pt_min_ms 280
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# =========================================================================
# Helpers
# =========================================================================

def get_monkey(sid: str) -> str:
    return "M" if sid.startswith("2020") else "S"


def read_trials(data_root: str, sid: str) -> Optional[pd.DataFrame]:
    """Read trials.parquet (or .csv) for a session."""
    p = os.path.join(data_root, sid, "trials.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    p = os.path.join(data_root, sid, "trials.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    return None


def load_session_trials(
    data_root: str,
    sids: List[str],
    pt_min_ms: Optional[float] = None,
) -> pd.DataFrame:
    """Load and concatenate trial data across sessions."""
    rows = []
    for sid in sids:
        df = read_trials(data_root, sid)
        if df is None:
            print(f"  [skip] {sid}: no trials file")
            continue

        if "category" not in df.columns or "saccade_location_sign" not in df.columns:
            print(f"  [skip] {sid}: missing category or saccade_location_sign")
            continue

        # Correctness
        if "is_correct" in df.columns:
            df["correct"] = df["is_correct"].fillna(False).astype(bool)
        elif "trial_error" in df.columns:
            df["correct"] = (df["trial_error"].fillna(-1) == 0)
        else:
            print(f"  [skip] {sid}: no correctness column")
            continue

        # Orientation
        if "targets_vert" in df.columns:
            df["orientation"] = np.where(
                df["targets_vert"].fillna(0) == 1, "vertical", "horizontal"
            )
        else:
            df["orientation"] = "unknown"

        # Require valid saccade event, C, S
        mask = (
            df["category"].notna()
            & df["saccade_location_sign"].notna()
        )
        if "Align_to_sacc_on" in df.columns:
            mask &= df["Align_to_sacc_on"].notna()
        df = df[mask].copy()

        # PT filter
        if pt_min_ms is not None and "PT_ms" in df.columns:
            pt = df["PT_ms"].astype(float)
            df = df[pt.notna() & (pt >= pt_min_ms)].copy()

        C = np.sign(df["category"].values.astype(float))
        S = np.sign(df["saccade_location_sign"].values.astype(float))

        for i, (_, row) in enumerate(df.iterrows()):
            c = C[i]
            s = S[i]
            if not np.isfinite(c) or not np.isfinite(s):
                continue
            pt_val = float(row["PT_ms"]) if "PT_ms" in df.columns and pd.notna(row.get("PT_ms")) else np.nan
            rows.append({
                "monkey": get_monkey(sid),
                "sid": sid,
                "C": int(c),
                "S": int(s),
                "T": int(c * s),
                "orientation": row["orientation"],
                "correct": bool(row["correct"]),
                "PT_ms": pt_val,
            })

        n_trials = sum(1 for r in rows if r["sid"] == sid)
        print(f"  [ok] {sid}: {n_trials} trials")

    return pd.DataFrame(rows)


# =========================================================================
# Statistics
# =========================================================================

def compute_accuracy_table(df: pd.DataFrame) -> Dict:
    """Compute full accuracy breakdown."""
    results = {}
    for monkey in sorted(df["monkey"].unique()):
        results[monkey] = {}
        mdf = df[df["monkey"] == monkey]
        for ori in ["horizontal", "vertical"]:
            sub = mdf[mdf["orientation"] == ori]
            n = len(sub)
            nc = int(sub["correct"].sum())
            acc = nc / n if n > 0 else float("nan")

            cells = {}
            for c in [-1, 1]:
                for s in [-1, 1]:
                    cell = sub[(sub["C"] == c) & (sub["S"] == s)]
                    cn = len(cell)
                    cc = int(cell["correct"].sum())
                    ca = cc / cn if cn > 0 else float("nan")
                    cells[(c, s)] = {"acc": ca, "n_correct": cc, "n_total": cn}

            # Main effects & interaction
            acc_pp = cells[(1, 1)]["acc"]
            acc_pm = cells[(1, -1)]["acc"]
            acc_mp = cells[(-1, 1)]["acc"]
            acc_mm = cells[(-1, -1)]["acc"]
            main_C = ((acc_pp + acc_pm) / 2) - ((acc_mp + acc_mm) / 2)
            main_S = ((acc_pp + acc_mp) / 2) - ((acc_pm + acc_mm) / 2)
            interaction = (acc_pp - acc_pm) - (acc_mp - acc_mm)

            # T-effect (pooled)
            acc_Tp = sub[sub["T"] == 1]["correct"].mean() if (sub["T"] == 1).any() else float("nan")
            acc_Tm = sub[sub["T"] == -1]["correct"].mean() if (sub["T"] == -1).any() else float("nan")
            delta_T = acc_Tp - acc_Tm

            ct = pd.crosstab(sub["T"], sub["correct"])
            if ct.shape == (2, 2):
                chi2, chi2_p, _, _ = stats.chi2_contingency(ct)
            else:
                chi2, chi2_p = float("nan"), float("nan")

            results[monkey][ori] = {
                "n_total": n,
                "n_correct": nc,
                "accuracy": acc,
                "cells": {f"C{c:+d}_S{s:+d}": cells[(c, s)] for c in [-1, 1] for s in [-1, 1]},
                "main_C": main_C,
                "main_S": main_S,
                "interaction_CxS": interaction,
                "T_effect_delta": delta_T,
                "T_effect_chi2": chi2,
                "T_effect_p": chi2_p,
            }

    return results


def per_session_T_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-session T-effect and C×S interaction."""
    rows = []
    for monkey in sorted(df["monkey"].unique()):
        mdf = df[df["monkey"] == monkey]
        for sid in sorted(mdf["sid"].unique()):
            for ori in ["horizontal", "vertical"]:
                sub = mdf[(mdf["sid"] == sid) & (mdf["orientation"] == ori)]
                if len(sub) < 20:
                    continue
                sub_Tp = sub[sub["T"] == 1]
                sub_Tm = sub[sub["T"] == -1]
                if len(sub_Tp) < 5 or len(sub_Tm) < 5:
                    continue

                acc_Tp = sub_Tp["correct"].mean()
                acc_Tm = sub_Tm["correct"].mean()
                delta_T = acc_Tp - acc_Tm

                # Fisher exact
                a = int(sub_Tp["correct"].sum())
                b = len(sub_Tp) - a
                c = int(sub_Tm["correct"].sum())
                d = len(sub_Tm) - c
                _, fisher_p = stats.fisher_exact([[a, b], [c, d]])

                # C×S interaction
                accs = {}
                skip = False
                for cv in [-1, 1]:
                    for sv in [-1, 1]:
                        cell = sub[(sub["C"] == cv) & (sub["S"] == sv)]
                        if len(cell) < 3:
                            skip = True
                            break
                        accs[(cv, sv)] = cell["correct"].mean()
                    if skip:
                        break
                if skip:
                    interaction = float("nan")
                else:
                    interaction = (accs[(1, 1)] - accs[(1, -1)]) - (accs[(-1, 1)] - accs[(-1, -1)])

                rows.append({
                    "monkey": monkey,
                    "sid": sid,
                    "orientation": ori,
                    "n_total": len(sub),
                    "acc_Tp1": acc_Tp,
                    "acc_Tm1": acc_Tm,
                    "delta_T": delta_T,
                    "fisher_p": fisher_p,
                    "interaction_CxS": interaction,
                })

    return pd.DataFrame(rows)


def paired_interaction_tests(sess_df: pd.DataFrame) -> Dict:
    """Paired tests: does T-effect / interaction differ by orientation?"""
    results = {}
    for monkey in sorted(sess_df["monkey"].unique()):
        mdf = sess_df[sess_df["monkey"] == monkey]
        sids = sorted(mdf["sid"].unique())

        pairs_T = []
        pairs_inter = []
        for sid in sids:
            h = mdf[(mdf["sid"] == sid) & (mdf["orientation"] == "horizontal")]
            v = mdf[(mdf["sid"] == sid) & (mdf["orientation"] == "vertical")]
            if len(h) == 0 or len(v) == 0:
                continue
            pairs_T.append({
                "sid": sid,
                "delta_T_hori": h.iloc[0]["delta_T"],
                "delta_T_vert": v.iloc[0]["delta_T"],
            })
            if np.isfinite(h.iloc[0]["interaction_CxS"]) and np.isfinite(v.iloc[0]["interaction_CxS"]):
                pairs_inter.append({
                    "sid": sid,
                    "inter_hori": h.iloc[0]["interaction_CxS"],
                    "inter_vert": v.iloc[0]["interaction_CxS"],
                })

        res = {"n_paired_sessions": len(pairs_T)}
        if len(pairs_T) > 1:
            pdf = pd.DataFrame(pairs_T)
            t_stat, t_p = stats.ttest_rel(pdf["delta_T_hori"], pdf["delta_T_vert"])
            res["delta_T_hori_mean"] = float(pdf["delta_T_hori"].mean())
            res["delta_T_vert_mean"] = float(pdf["delta_T_vert"].mean())
            res["delta_T_paired_t"] = float(t_stat)
            res["delta_T_paired_p"] = float(t_p)

        if len(pairs_inter) > 1:
            idf = pd.DataFrame(pairs_inter)
            t_stat, t_p = stats.ttest_rel(idf["inter_hori"], idf["inter_vert"])
            res["inter_hori_mean"] = float(idf["inter_hori"].mean())
            res["inter_vert_mean"] = float(idf["inter_vert"].mean())
            res["inter_paired_t"] = float(t_stat)
            res["inter_paired_p"] = float(t_p)

            # Per-orientation one-sample t-tests
            for label, col in [("hori", "inter_hori"), ("vert", "inter_vert")]:
                vals = idf[col].values
                t_s, t_p = stats.ttest_1samp(vals, 0)
                n_pos = int((vals > 0).sum())
                n_neg = int((vals < 0).sum())
                res[f"inter_{label}_t"] = float(t_s)
                res[f"inter_{label}_p"] = float(t_p)
                res[f"inter_{label}_npos"] = n_pos
                res[f"inter_{label}_nneg"] = n_neg

        results[monkey] = res
    return results


# =========================================================================
# Sliding-window PT analysis (bias-corrected)
# =========================================================================

def _agresti_coull(k: float, n: int, z: float = 1.96):
    """Agresti-Coull adjusted proportion, CI half-width, and variance."""
    n_adj = n + z ** 2
    p_adj = (k + z ** 2 / 2.0) / n_adj
    var = p_adj * (1.0 - p_adj) / n_adj
    ci = z * np.sqrt(var)
    return p_adj, ci, var


def compute_sliding_window_behavioral(
    df: pd.DataFrame,
    monkey: str,
    orientation: str,
    window_ms: float = 50.0,
    step_ms: float = 1.0,
    pt_range: Tuple[float, float] = (0.0, 400.0),
    min_trials: int = 20,
    bias_pt_max: float = 100.0,
) -> Tuple[pd.DataFrame, float]:
    """
    Sliding-window behavioral analysis with bootstrap bias correction.

    For each window position, computes:
      - Raw accuracy, P(report Red), P(saccade +1) with Agresti-Coull CIs
      - Bias-corrected accuracy: corrected = empirical - simulated + 0.5
        where simulated uses the animal's category bias at low PT.

    Returns (results_df, p_red_bias).
    """
    mdf = df[(df["monkey"] == monkey) & (df["orientation"] == orientation)].copy()
    mdf = mdf[mdf["PT_ms"].notna()].copy()
    if mdf.empty:
        return pd.DataFrame(), 0.5

    mdf["chosen_cat"] = np.where(mdf["correct"], mdf["C"], -mdf["C"]).astype(int)
    mdf["chosen_side"] = np.where(mdf["correct"], mdf["S"], -mdf["S"]).astype(int)

    # Category bias from low-PT trials
    low_pt = mdf[mdf["PT_ms"] < bias_pt_max]
    p_red_bias = (low_pt["chosen_cat"] == 1).mean() if len(low_pt) > 10 else 0.5

    pt_vals = mdf["PT_ms"].values
    correct_vals = mdf["correct"].values.astype(float)
    c_vals = mdf["C"].values
    chosen_cat_vals = mdf["chosen_cat"].values
    chosen_side_vals = mdf["chosen_side"].values

    half_w = window_ms / 2.0
    centers = np.arange(pt_range[0] + half_w, pt_range[1] - half_w + step_ms, step_ms)

    rows = []
    rng = np.random.default_rng(42)
    for center in centers:
        mask = (pt_vals >= center - half_w) & (pt_vals < center + half_w)
        idx = np.where(mask)[0]
        n = len(idx)
        if n < min_trials:
            continue

        n_correct = correct_vals[idx].sum()
        n_red = (chosen_cat_vals[idx] == 1).sum()
        n_sacc_p1 = (chosen_side_vals[idx] == 1).sum()

        acc, acc_ci, _ = _agresti_coull(n_correct, n)
        p_red, p_red_ci, _ = _agresti_coull(n_red, n)
        p_sacc, p_sacc_ci, _ = _agresti_coull(n_sacc_p1, n)

        # --- Bootstrap bias correction for accuracy ---
        idx_red = idx[c_vals[idx] == 1]
        idx_green = idx[c_vals[idx] == -1]
        n_min_cat = min(len(idx_red), len(idx_green))

        corrected_acc = np.nan
        corrected_ci = np.nan
        n_balanced = 0

        if n_min_cat >= 5:
            # Subsample to balance categories
            if len(idx_red) > n_min_cat:
                idx_red = rng.choice(idx_red, n_min_cat, replace=False)
            if len(idx_green) > n_min_cat:
                idx_green = rng.choice(idx_green, n_min_cat, replace=False)
            idx_bal = np.concatenate([idx_red, idx_green])
            n_balanced = len(idx_bal)

            # Empirical accuracy on balanced sample
            emp_k = correct_vals[idx_bal].sum()
            emp_acc, _, emp_var = _agresti_coull(emp_k, n_balanced)

            # Simulated accuracy: monkey guesses Red with p_red_bias
            # P(correct | Red trial) = p_red_bias
            # P(correct | Green trial) = 1 - p_red_bias
            sim_k = len(idx_red) * p_red_bias + len(idx_green) * (1.0 - p_red_bias)
            sim_acc, _, sim_var = _agresti_coull(sim_k, n_balanced)

            corrected_acc = emp_acc - sim_acc + 0.5
            corrected_ci = 1.96 * np.sqrt(emp_var + sim_var)

        rows.append({
            "center": float(center),
            "n_trials": n,
            "n_balanced": n_balanced,
            "accuracy": float(acc),
            "accuracy_ci": float(acc_ci),
            "p_red": float(p_red),
            "p_red_ci": float(p_red_ci),
            "p_sacc_p1": float(p_sacc),
            "p_sacc_ci": float(p_sacc_ci),
            "corrected_acc": float(corrected_acc),
            "corrected_ci": float(corrected_ci),
        })

    return pd.DataFrame(rows), float(p_red_bias)


def fig_sliding_window_behavioral(
    df: pd.DataFrame,
    monkey: str,
    save_path: Path,
    window_ms: float = 50.0,
    step_ms: float = 1.0,
    pt_range: Tuple[float, float] = (0.0, 400.0),
):
    """
    Sliding-window behavioral figure with bias-corrected accuracy.

    Three curves per panel:
      - Corrected accuracy (green, with CI shading)
      - P(report Red) (blue)
      - P(saccade +1) (red)
    Background: trial count.  Two panels: horizontal, vertical.
    """
    n_total = len(df[(df["monkey"] == monkey) & df["PT_ms"].notna()])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax_idx, ori in enumerate(["horizontal", "vertical"]):
        ax = axes[ax_idx]
        sdf, p_red_bias = compute_sliding_window_behavioral(
            df, monkey, ori, window_ms=window_ms, step_ms=step_ms, pt_range=pt_range)

        if sdf.empty:
            ax.set_title(f"{ori.capitalize()} (no data)")
            continue

        x = sdf["center"].values

        # Trial count bars on twin axis
        ax_n = ax.twinx()
        ax_n.fill_between(x, 0, sdf["n_trials"].values, color="gray", alpha=0.10, zorder=1)
        ax_n.set_ylabel("Trial count", fontsize=8, color="gray")
        ax_n.tick_params(axis="y", labelsize=7, colors="gray")

        # Corrected accuracy + CI
        y_corr = sdf["corrected_acc"].values
        ci_corr = sdf["corrected_ci"].values
        valid = np.isfinite(y_corr)
        ax.fill_between(x[valid], (y_corr - ci_corr)[valid], (y_corr + ci_corr)[valid],
                         color="#228B22", alpha=0.15, zorder=2)
        ax.plot(x[valid], y_corr[valid], color="#228B22", lw=2.0,
                label="Accuracy (bias-corrected)", zorder=4)

        # P(report Red) + CI
        ax.fill_between(x, sdf["p_red"].values - sdf["p_red_ci"].values,
                         sdf["p_red"].values + sdf["p_red_ci"].values,
                         color="#2266CC", alpha=0.10, zorder=2)
        ax.plot(x, sdf["p_red"].values, color="#2266CC", lw=1.5,
                label="P(report Red)", zorder=3)

        # P(saccade +1) + CI
        ax.fill_between(x, sdf["p_sacc_p1"].values - sdf["p_sacc_ci"].values,
                         sdf["p_sacc_p1"].values + sdf["p_sacc_ci"].values,
                         color="#CC3333", alpha=0.10, zorder=2)
        ax.plot(x, sdf["p_sacc_p1"].values, color="#CC3333", lw=1.5,
                label="P(saccade +1)", zorder=3)

        ax.axhline(0.5, color="gray", ls=":", lw=1.0, zorder=1)
        ax.set_xlabel("Processing time (ms)", fontsize=10)
        n_ori = len(df[(df["monkey"] == monkey) & (df["orientation"] == ori) & df["PT_ms"].notna()])
        ax.set_title(f"{ori.capitalize()}  (n={n_ori:,})", fontsize=11)
        ax.tick_params(labelsize=9)
        ax.set_zorder(ax_n.get_zorder() + 1)
        ax.patch.set_visible(False)

        if ax_idx == 0:
            ax.legend(fontsize=8, loc="lower right", framealpha=0.9)

    axes[0].set_ylabel("Probability", fontsize=11)
    axes[0].set_ylim(0.0, 1.0)
    fig.suptitle(
        f"Monkey {monkey}: Sliding-Window Behavioral Analysis  "
        f"(N={n_total:,}, {window_ms:.0f}ms window, {step_ms:.0f}ms step)",
        fontsize=11, y=1.02)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =========================================================================
# PT-binned analysis
# =========================================================================

def compute_pt_binned_accuracy(
    df: pd.DataFrame,
    pt_bins: np.ndarray,
    min_trials_per_cell: int = 20,
) -> pd.DataFrame:
    """
    For each monkey, orientation, PT bin, and (C, S) cell, compute accuracy.

    Returns DataFrame with columns:
        monkey, orientation, pt_center, C, S, accuracy, n_trials, sem
    """
    bin_centers = (pt_bins[:-1] + pt_bins[1:]) / 2.0
    df = df.copy()
    df["pt_bin_idx"] = np.digitize(df["PT_ms"].values, pt_bins) - 1
    # Only keep trials inside the bin range
    df = df[(df["pt_bin_idx"] >= 0) & (df["pt_bin_idx"] < len(bin_centers))].copy()

    rows = []
    for monkey in sorted(df["monkey"].unique()):
        mdf = df[df["monkey"] == monkey]
        for ori in ["horizontal", "vertical"]:
            odf = mdf[mdf["orientation"] == ori]
            for bi, pc in enumerate(bin_centers):
                bdf = odf[odf["pt_bin_idx"] == bi]
                for c in [-1, 1]:
                    for s in [-1, 1]:
                        cell = bdf[(bdf["C"] == c) & (bdf["S"] == s)]
                        n = len(cell)
                        if n < min_trials_per_cell:
                            continue
                        acc = cell["correct"].mean()
                        sem = np.sqrt(acc * (1 - acc) / n)
                        rows.append({
                            "monkey": monkey,
                            "orientation": ori,
                            "pt_center": float(pc),
                            "C": c,
                            "S": s,
                            "accuracy": float(acc),
                            "n_trials": n,
                            "sem": float(sem),
                        })

    return pd.DataFrame(rows)


def compute_pt_binned_choice_prob(
    df: pd.DataFrame,
    pt_bins: np.ndarray,
    min_trials_per_cell: int = 20,
) -> pd.DataFrame:
    """
    Design-balanced choice probability over PT bins.

    For each PT bin, compute the probability of each of the 4 response types:
      Report Red & saccade +1, Report Red & saccade -1,
      Report Green & saccade +1, Report Green & saccade -1.

    Each (C,S) stimulus cell is weighted equally (1/4) so trial-count
    imbalance in the design is removed.  Under no bias with 50% accuracy,
    each response type = 0.25.

    Returns DataFrame with columns:
        monkey, orientation, pt_center, chosen_cat, chosen_side, prob
    """
    bin_centers = (pt_bins[:-1] + pt_bins[1:]) / 2.0
    df = df.copy()
    df["pt_bin_idx"] = np.digitize(df["PT_ms"].values, pt_bins) - 1
    df = df[(df["pt_bin_idx"] >= 0) & (df["pt_bin_idx"] < len(bin_centers))].copy()

    rows = []
    for monkey in sorted(df["monkey"].unique()):
        mdf = df[df["monkey"] == monkey]
        for ori in ["horizontal", "vertical"]:
            odf = mdf[mdf["orientation"] == ori]
            for bi, pc in enumerate(bin_centers):
                bdf = odf[odf["pt_bin_idx"] == bi]

                # Compute per-cell accuracy
                accs = {}
                skip = False
                for c in [-1, 1]:
                    for s in [-1, 1]:
                        cell = bdf[(bdf["C"] == c) & (bdf["S"] == s)]
                        if len(cell) < min_trials_per_cell:
                            skip = True
                            break
                        accs[(c, s)] = cell["correct"].mean()
                    if skip:
                        break
                if skip:
                    continue

                # Design-balanced response probabilities:
                # On trial (C, S): correct -> response is (C, S);
                #                  error   -> response is (-C, -S).
                # P(response = (r, d)) = (1/4) * sum_{(C,S)} indicator
                # where indicator = acc(C,S)  if (r,d)==(C,S)
                #                 = 1-acc(C,S) if (r,d)==(-C,-S)
                #                 = 0 otherwise
                for r_cat in [-1, 1]:
                    for r_side in [-1, 1]:
                        prob = 0.0
                        for c in [-1, 1]:
                            for s in [-1, 1]:
                                if (r_cat, r_side) == (c, s):
                                    prob += accs[(c, s)]
                                elif (r_cat, r_side) == (-c, -s):
                                    prob += 1.0 - accs[(c, s)]
                        prob /= 4.0

                        cat_label = "Red" if r_cat == 1 else "Green"
                        side_label = "+1" if r_side == 1 else "-1"
                        rows.append({
                            "monkey": monkey,
                            "orientation": ori,
                            "pt_center": float(pc),
                            "chosen_cat": r_cat,
                            "chosen_side": r_side,
                            "chosen_label": f"{cat_label}, S={side_label}",
                            "prob": float(prob),
                        })

    return pd.DataFrame(rows)


# =========================================================================
# Figures
# =========================================================================

def fig_overall_accuracy(acc_table: Dict, save_path: Path):
    """Bar chart: overall accuracy by monkey × orientation."""
    fig, ax = plt.subplots(figsize=(5, 4))

    monkeys = sorted(acc_table.keys())
    x_labels = []
    accs = []
    ses = []
    colors = []
    cmap = {"M": ("#2266CC", "#88AADD"), "S": ("#CC3333", "#DD8888")}

    for m in monkeys:
        for ori in ["horizontal", "vertical"]:
            d = acc_table[m][ori]
            x_labels.append(f"{m}\n{ori[:4]}")
            a = d["accuracy"]
            accs.append(a)
            se = np.sqrt(a * (1 - a) / d["n_total"])
            ses.append(se)
            colors.append(cmap[m][0] if ori == "horizontal" else cmap[m][1])

    x = np.arange(len(accs))
    bars = ax.bar(x, accs, yerr=ses, capsize=4, color=colors, edgecolor="k", lw=0.5)

    for i, (a, n) in enumerate(zip(accs, [acc_table[m][o]["n_total"]
                                           for m in monkeys for o in ["horizontal", "vertical"]])):
        ax.text(i, a + ses[i] + 0.01, f"{a:.1%}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_ylim(0.6, 1.0)
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_title("Accuracy by Monkey × Orientation", fontsize=11)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_interaction_CxS(acc_table: Dict, monkey: str, save_path: Path):
    """2-panel interaction plot: horizontal vs vertical, 4 C×S cells."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True)

    for ax_idx, ori in enumerate(["horizontal", "vertical"]):
        ax = axes[ax_idx]
        d = acc_table[monkey][ori]
        cells = d["cells"]

        # Group by C, plot S on x-axis
        for c_sign, color, marker in [(-1, "#CC3333", "o"), (1, "#2266CC", "s")]:
            c_label = f"C={c_sign:+d}"
            accs_line = []
            ses_line = []
            for s_sign in [-1, 1]:
                key = f"C{c_sign:+d}_S{s_sign:+d}"
                cell = cells[key]
                a = cell["acc"]
                n = cell["n_total"]
                se = np.sqrt(a * (1 - a) / n) if n > 0 else 0
                accs_line.append(a)
                ses_line.append(se)

            ax.errorbar(
                [-1, 1], accs_line, yerr=ses_line,
                marker=marker, color=color, lw=2, capsize=5,
                label=c_label, markersize=8,
            )

        ax.set_xticks([-1, 1])
        ax.set_xticklabels(["S = −1", "S = +1"], fontsize=10)
        ax.set_xlabel("Saccade direction (S)", fontsize=10)
        ax.axhline(0.5, color="gray", ls=":", lw=0.8)

        inter = d["interaction_CxS"]
        p_T = d["T_effect_p"]
        stars = "***" if p_T < 0.001 else ("**" if p_T < 0.01 else ("*" if p_T < 0.05 else "n.s."))
        ax.set_title(
            f"{ori.capitalize()}\nC×S = {inter:+.3f}  T-eff p = {p_T:.1e} ({stars})",
            fontsize=10,
        )
        ax.legend(fontsize=9, loc="lower left")

    axes[0].set_ylabel("Accuracy", fontsize=11)
    axes[0].set_ylim(0.55, 1.02)
    fig.suptitle(f"Monkey {monkey}: C × S Interaction by Orientation", fontsize=12, y=1.02)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_T_effect_per_session(sess_df: pd.DataFrame, save_path: Path):
    """Dot plot: per-session T-effect by monkey × orientation."""
    monkeys = sorted(sess_df["monkey"].unique())
    fig, axes = plt.subplots(1, len(monkeys), figsize=(5 * len(monkeys), 5), sharey=True)
    if len(monkeys) == 1:
        axes = [axes]

    for ax, monkey in zip(axes, monkeys):
        mdf = sess_df[sess_df["monkey"] == monkey]
        colors = {"horizontal": "#2266CC", "vertical": "#CC3333"}

        for i, ori in enumerate(["horizontal", "vertical"]):
            odf = mdf[mdf["orientation"] == ori]
            if odf.empty:
                continue
            deltas = odf["delta_T"].values
            jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(deltas))
            ax.scatter(
                i + jitter, deltas,
                c=colors[ori], alpha=0.6, s=40, edgecolors="k", lw=0.3,
                label=ori if monkey == monkeys[0] else None,
                zorder=3,
            )
            # Mean + CI
            m = np.mean(deltas)
            se = np.std(deltas, ddof=1) / np.sqrt(len(deltas))
            ax.errorbar(
                i + 0.3, m, yerr=1.96 * se,
                fmt="D", color="k", markersize=8, capsize=6, lw=2, zorder=4,
            )
            # One-sample t-test
            t_stat, t_p = stats.ttest_1samp(deltas, 0)
            stars = "***" if t_p < 0.001 else ("**" if t_p < 0.01 else ("*" if t_p < 0.05 else "n.s."))
            ax.text(i + 0.3, m + 1.96 * se + 0.01, stars, ha="center", fontsize=10, fontweight="bold")

        ax.axhline(0, color="gray", ls="--", lw=1, zorder=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Horizontal", "Vertical"], fontsize=10)
        ax.set_title(f"Monkey {monkey}", fontsize=12)

    axes[0].set_ylabel("T-effect  (acc$_{T=+1}$ − acc$_{T=-1}$)", fontsize=11)
    fig.suptitle("Per-Session T-Effect (= C×S) by Orientation", fontsize=12, y=1.01)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_interaction_per_session(sess_df: pd.DataFrame, save_path: Path):
    """Dot plot: per-session C×S interaction magnitude by monkey × orientation."""
    monkeys = sorted(sess_df["monkey"].unique())
    fig, axes = plt.subplots(1, len(monkeys), figsize=(5 * len(monkeys), 5), sharey=True)
    if len(monkeys) == 1:
        axes = [axes]

    for ax, monkey in zip(axes, monkeys):
        mdf = sess_df[sess_df["monkey"] == monkey]
        colors = {"horizontal": "#2266CC", "vertical": "#CC3333"}

        for i, ori in enumerate(["horizontal", "vertical"]):
            odf = mdf[mdf["orientation"] == ori]
            if odf.empty:
                continue
            vals = odf["interaction_CxS"].dropna().values
            if len(vals) == 0:
                continue
            jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(vals))
            ax.scatter(
                i + jitter, vals,
                c=colors[ori], alpha=0.6, s=40, edgecolors="k", lw=0.3,
                zorder=3,
            )
            m = np.mean(vals)
            se = np.std(vals, ddof=1) / np.sqrt(len(vals))
            ax.errorbar(
                i + 0.3, m, yerr=1.96 * se,
                fmt="D", color="k", markersize=8, capsize=6, lw=2, zorder=4,
            )
            t_stat, t_p = stats.ttest_1samp(vals, 0)
            stars = "***" if t_p < 0.001 else ("**" if t_p < 0.01 else ("*" if t_p < 0.05 else "n.s."))
            offset = 1.96 * se + 0.01 if m >= 0 else -(1.96 * se + 0.01)
            ax.text(i + 0.3, m + offset + np.sign(m) * 0.005, stars,
                    ha="center", fontsize=10, fontweight="bold")

        ax.axhline(0, color="gray", ls="--", lw=1, zorder=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Horizontal", "Vertical"], fontsize=10)
        ax.set_title(f"Monkey {monkey}", fontsize=12)

    axes[0].set_ylabel("C×S Interaction\n(acc$_{++}$ − acc$_{+-}$) − (acc$_{-+}$ − acc$_{--}$)", fontsize=10)
    fig.suptitle("Per-Session C×S Interaction by Orientation", fontsize=12, y=1.01)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_accuracy_vs_pt(pt_acc_df: pd.DataFrame, monkey: str, save_path: Path):
    """Plot 4-cell accuracy as trajectories over PT bins (2 panels: horiz/vert)."""
    mdf = pt_acc_df[pt_acc_df["monkey"] == monkey]
    if mdf.empty:
        return

    CELL_STYLE = {
        (1,  1): dict(color="#2266CC", ls="-",  lw=2.0, label="C=+1, S=+1 (T=+1)"),
        (1, -1): dict(color="#2266CC", ls="--", lw=1.8, label="C=+1, S=−1 (T=−1)"),
        (-1, 1): dict(color="#CC3333", ls="-",  lw=2.0, label="C=−1, S=+1 (T=−1)"),
        (-1,-1): dict(color="#CC3333", ls="--", lw=1.8, label="C=−1, S=−1 (T=+1)"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax_idx, ori in enumerate(["horizontal", "vertical"]):
        ax = axes[ax_idx]
        odf = mdf[mdf["orientation"] == ori]
        if odf.empty:
            ax.set_title(f"{ori.capitalize()} (no data)")
            continue

        for (c, s), style in CELL_STYLE.items():
            cell = odf[(odf["C"] == c) & (odf["S"] == s)].sort_values("pt_center")
            if cell.empty:
                continue
            x = cell["pt_center"].values
            y = cell["accuracy"].values
            sem = cell["sem"].values
            ax.plot(x, y, **style, zorder=3)
            ax.fill_between(x, y - sem, y + sem, color=style["color"], alpha=0.10)

        # Trial count on twin axis
        ax_n = ax.twinx()
        # Aggregate trial count per bin (sum across cells)
        bin_n = odf.groupby("pt_center")["n_trials"].sum().sort_index()
        ax_n.bar(bin_n.index, bin_n.values, width=(bin_n.index[1] - bin_n.index[0]) * 0.8
                 if len(bin_n) > 1 else 10,
                 color="gray", alpha=0.12, zorder=1)
        ax_n.set_ylabel("Total trials", fontsize=8, color="gray")
        ax_n.tick_params(axis="y", labelsize=7, colors="gray")

        ax.axhline(0.5, color="gray", ls=":", lw=0.8, zorder=1)
        ax.set_xlabel("Processing time (ms)", fontsize=10)
        ax.set_title(f"{ori.capitalize()}", fontsize=11)
        ax.tick_params(labelsize=9)
        if ax_idx == 0:
            ax.legend(fontsize=7, loc="lower left", framealpha=0.9)

    axes[0].set_ylabel("Accuracy", fontsize=11)
    axes[0].set_ylim(0.45, 1.02)
    fig.suptitle(f"Monkey {monkey}: CxS Accuracy vs Processing Time", fontsize=12, y=1.02)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_choice_prob_vs_pt(pt_cp_df: pd.DataFrame, monkey: str, save_path: Path):
    """Plot design-balanced choice probabilities over PT bins (2 panels)."""
    mdf = pt_cp_df[pt_cp_df["monkey"] == monkey]
    if mdf.empty:
        return

    RESP_STYLE = {
        (1,  1): dict(color="#2266CC", ls="-",  lw=2.0, label="Red, saccade +1"),
        (1, -1): dict(color="#2266CC", ls="--", lw=1.8, label="Red, saccade −1"),
        (-1, 1): dict(color="#CC3333", ls="-",  lw=2.0, label="Green, saccade +1"),
        (-1,-1): dict(color="#CC3333", ls="--", lw=1.8, label="Green, saccade −1"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax_idx, ori in enumerate(["horizontal", "vertical"]):
        ax = axes[ax_idx]
        odf = mdf[mdf["orientation"] == ori]
        if odf.empty:
            ax.set_title(f"{ori.capitalize()} (no data)")
            continue

        for (r_cat, r_side), style in RESP_STYLE.items():
            cell = odf[(odf["chosen_cat"] == r_cat) & (odf["chosen_side"] == r_side)].sort_values("pt_center")
            if cell.empty:
                continue
            x = cell["pt_center"].values
            y = cell["prob"].values
            ax.plot(x, y, **style, zorder=3)

        ax.axhline(0.25, color="gray", ls=":", lw=0.8, zorder=1, label="no bias" if ax_idx == 0 else None)
        ax.set_xlabel("Processing time (ms)", fontsize=10)
        ax.set_title(f"{ori.capitalize()}", fontsize=11)
        ax.tick_params(labelsize=9)
        if ax_idx == 0:
            ax.legend(fontsize=7, loc="best", framealpha=0.9)

    axes[0].set_ylabel("Choice probability", fontsize=11)
    axes[0].set_ylim(0.0, 0.55)
    fig.suptitle(f"Monkey {monkey}: Response Distribution vs Processing Time\n(design-balanced, no-bias baseline = 0.25)",
                 fontsize=11, y=1.04)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_marginal_bias_vs_pt(
    df: pd.DataFrame,
    pt_bins: np.ndarray,
    monkey: str,
    save_path: Path,
    min_trials: int = 20,
):
    """
    Raw marginal bias curves over PT bins:
      1. P(report Red / choose C=+1)  — category bias
      2. P(saccade to +1 side)        — motor bias

    These are the monkey's raw behavioral choices (not design-balanced),
    since PT itself is a behavioral variable.
    Background bars show trial count per bin.
    Two panels: horizontal, vertical.
    """
    bin_centers = (pt_bins[:-1] + pt_bins[1:]) / 2.0
    bin_width = pt_bins[1] - pt_bins[0]
    mdf = df[df["monkey"] == monkey].copy()
    mdf = mdf[mdf["PT_ms"].notna()].copy()
    mdf["pt_bin_idx"] = np.digitize(mdf["PT_ms"].values, pt_bins) - 1
    mdf = mdf[(mdf["pt_bin_idx"] >= 0) & (mdf["pt_bin_idx"] < len(bin_centers))]

    if mdf.empty:
        return

    mdf["chosen_cat"] = np.where(mdf["correct"], mdf["C"], -mdf["C"])
    mdf["chosen_side"] = np.where(mdf["correct"], mdf["S"], -mdf["S"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax_idx, ori in enumerate(["horizontal", "vertical"]):
        ax = axes[ax_idx]
        odf = mdf[mdf["orientation"] == ori]
        if odf.empty:
            ax.set_title(f"{ori.capitalize()} (no data)")
            continue

        # Trial count bars (background, on twin axis behind)
        ax_n = ax.twinx()
        total_per_bin = odf.groupby("pt_bin_idx").size()
        hist_x = [bin_centers[i] for i in total_per_bin.index]
        hist_y = total_per_bin.values
        ax_n.bar(hist_x, hist_y, width=bin_width * 0.85,
                 color="gray", alpha=0.15, zorder=1)
        ax_n.set_ylabel("Trial count", fontsize=8, color="gray")
        ax_n.tick_params(axis="y", labelsize=7, colors="gray")

        xs, p_red, p_saccP1, p_correct = [], [], [], []
        for bi, pc in enumerate(bin_centers):
            bdf = odf[odf["pt_bin_idx"] == bi]
            if len(bdf) < min_trials:
                continue
            xs.append(pc)
            p_red.append((bdf["chosen_cat"] == 1).mean())
            p_saccP1.append((bdf["chosen_side"] == 1).mean())
            p_correct.append(bdf["correct"].mean())

        if xs:
            ax.plot(xs, p_red, color="#2266CC", lw=2.5, marker="o", ms=4,
                    label="P(report Red)", zorder=3)
            ax.plot(xs, p_saccP1, color="#CC3333", lw=2.5, marker="s", ms=4,
                    label="P(saccade +1)", zorder=3)
            ax.plot(xs, p_correct, color="#228B22", lw=2.5, marker="^", ms=4,
                    label="P(correct)", zorder=3)

        ax.axhline(0.5, color="gray", ls=":", lw=1.0, zorder=2)
        ax.set_xlabel("Processing time (ms)", fontsize=10)
        ax.set_title(f"{ori.capitalize()}", fontsize=11)
        ax.tick_params(labelsize=9)
        ax.set_zorder(ax_n.get_zorder() + 1)
        ax.patch.set_visible(False)
        if ax_idx == 0:
            ax.legend(fontsize=9, loc="best", framealpha=0.9)

    axes[0].set_ylabel("Probability", fontsize=11)
    axes[0].set_ylim(0.0, 1.0)
    n_total = len(mdf)
    fig.suptitle(f"Monkey {monkey}: Category & Motor Bias vs Processing Time  (N={n_total:,} trials)",
                 fontsize=11, y=1.02)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_trial_distribution_vs_pt(
    df: pd.DataFrame,
    pt_bins: np.ndarray,
    monkey: str,
    save_path: Path,
):
    """
    Trial-type distribution over PT bins.

    Background: gray histogram of total trial count per PT bin.
    Foreground: proportion of each CxS cell within each bin (4 lines).
    Under balanced design, each proportion = 0.25.
    """
    bin_centers = (pt_bins[:-1] + pt_bins[1:]) / 2.0
    bin_width = pt_bins[1] - pt_bins[0]
    mdf = df[df["monkey"] == monkey].copy()
    mdf = mdf[mdf["PT_ms"].notna()].copy()
    mdf["pt_bin_idx"] = np.digitize(mdf["PT_ms"].values, pt_bins) - 1
    mdf = mdf[(mdf["pt_bin_idx"] >= 0) & (mdf["pt_bin_idx"] < len(bin_centers))]

    if mdf.empty:
        return

    CELL_STYLE = {
        (1,  1): dict(color="#2266CC", ls="-",  lw=2.0, label="C=+1, S=+1 (T=+1)"),
        (1, -1): dict(color="#2266CC", ls="--", lw=1.8, label="C=+1, S=−1 (T=−1)"),
        (-1, 1): dict(color="#CC3333", ls="-",  lw=2.0, label="C=−1, S=+1 (T=−1)"),
        (-1,-1): dict(color="#CC3333", ls="--", lw=1.8, label="C=−1, S=−1 (T=+1)"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    for ax_idx, ori in enumerate(["horizontal", "vertical"]):
        ax = axes[ax_idx]
        odf = mdf[mdf["orientation"] == ori]
        if odf.empty:
            ax.set_title(f"{ori.capitalize()} (no data)")
            continue

        # Total count per bin (background histogram)
        total_per_bin = odf.groupby("pt_bin_idx").size()
        hist_x = [bin_centers[i] for i in total_per_bin.index]
        hist_y = total_per_bin.values
        ax.bar(hist_x, hist_y, width=bin_width * 0.85, color="gray", alpha=0.25, zorder=1)
        ax.set_ylabel("Trial count", fontsize=10, color="gray")
        ax.tick_params(axis="y", labelcolor="gray")

        # Proportion of each CxS cell per bin (foreground lines, twin axis)
        ax_p = ax.twinx()
        for (c, s), style in CELL_STYLE.items():
            props = []
            xs = []
            for bi in range(len(bin_centers)):
                bdf = odf[odf["pt_bin_idx"] == bi]
                n_total = len(bdf)
                if n_total < 20:
                    continue
                n_cell = len(bdf[(bdf["C"] == c) & (bdf["S"] == s)])
                props.append(n_cell / n_total)
                xs.append(bin_centers[bi])
            if xs:
                ax_p.plot(xs, props, **style, zorder=3)

        ax_p.axhline(0.25, color="gray", ls=":", lw=0.8, zorder=2)
        ax_p.set_ylabel("Proportion of trials", fontsize=10)
        ax_p.set_ylim(0.0, 0.65)

        ax.set_xlabel("Processing time (ms)", fontsize=10)
        ax.set_title(f"{ori.capitalize()}", fontsize=11)
        ax.tick_params(labelsize=9)
        if ax_idx == 0:
            ax_p.legend(fontsize=7, loc="upper right", framealpha=0.9)

    fig.suptitle(f"Monkey {monkey}: Trial-Type Distribution vs Processing Time\n(balanced design = 0.25 each)",
                 fontsize=11, y=1.04)
    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_four_cell_grid(acc_table: Dict, save_path: Path):
    """All-in-one heatmap: 4 panels (2 monkeys × 2 orientations), each 2×2."""
    monkeys = sorted(acc_table.keys())
    fig, axes = plt.subplots(
        len(monkeys), 2, figsize=(8, 4 * len(monkeys)),
        sharex=True, sharey=True,
    )
    if len(monkeys) == 1:
        axes = axes[np.newaxis, :]

    for row, monkey in enumerate(monkeys):
        for col, ori in enumerate(["horizontal", "vertical"]):
            ax = axes[row, col]
            d = acc_table[monkey][ori]
            cells = d["cells"]

            mat = np.array([
                [cells["C-1_S-1"]["acc"], cells["C-1_S+1"]["acc"]],
                [cells["C+1_S-1"]["acc"], cells["C+1_S+1"]["acc"]],
            ])
            n_mat = np.array([
                [cells["C-1_S-1"]["n_total"], cells["C-1_S+1"]["n_total"]],
                [cells["C+1_S-1"]["n_total"], cells["C+1_S+1"]["n_total"]],
            ])

            im = ax.imshow(mat, cmap="RdYlGn", vmin=0.6, vmax=1.0, aspect="auto")
            for ii in range(2):
                for jj in range(2):
                    c_sign = -1 + 2 * ii
                    s_sign = -1 + 2 * jj
                    t_sign = c_sign * s_sign
                    ax.text(jj, ii,
                            f"{mat[ii, jj]:.1%}\n(n={n_mat[ii, jj]})\nT={t_sign:+d}",
                            ha="center", va="center", fontsize=8,
                            fontweight="bold" if mat[ii, jj] < 0.75 else "normal")

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["S = −1", "S = +1"], fontsize=9)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["C = −1", "C = +1"], fontsize=9)

            inter = d["interaction_CxS"]
            p_T = d["T_effect_p"]
            stars = "***" if p_T < 0.001 else ("**" if p_T < 0.01 else ("*" if p_T < 0.05 else "n.s."))
            ax.set_title(
                f"Monkey {monkey} — {ori.capitalize()}\n"
                f"C×S = {inter:+.3f}, T-eff p={p_T:.1e} ({stars})",
                fontsize=9,
            )

    fig.tight_layout()

    for ext in [".png", ".pdf"]:
        fig.savefig(save_path.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Behavioral accuracy by C×S × orientation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data_root", required=True, help="Path to RCT_02 data")
    parser.add_argument("--sid_list", required=True, help="Session list (one SID per line)")
    parser.add_argument("--out_dir", default="out/behavioral", help="Output directory")
    parser.add_argument("--pt_min_ms", type=float, default=None,
                        help="Minimum PT in ms (None = no filter)")
    parser.add_argument("--tag", default="", help="Tag appended to output subdir")
    parser.add_argument("--pt_bin_ms", type=float, default=20.0,
                        help="PT bin width in ms for trajectory plots (default: 20)")
    parser.add_argument("--pt_range", nargs=2, type=float, default=[0, 500],
                        help="PT range [min max] in ms for trajectory plots (default: 0 500)")
    parser.add_argument("--sw_window_ms", type=float, default=50.0,
                        help="Sliding window width in ms (default: 50)")
    parser.add_argument("--sw_step_ms", type=float, default=1.0,
                        help="Sliding window step in ms (default: 1)")
    parser.add_argument("--sw_range", nargs=2, type=float, default=[0, 400],
                        help="PT range for sliding window [min max] ms (default: 0 400)")

    args = parser.parse_args()
    data_root = args.data_root
    out_dir = Path(args.out_dir)
    if args.tag:
        out_dir = out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load session list
    sid_path = Path(args.sid_list)
    if not sid_path.exists():
        raise SystemExit(f"Session list not found: {sid_path}")
    all_sids = []
    with open(sid_path) as f:
        for line in f:
            sid = line.strip()
            if sid and not sid.startswith("#"):
                all_sids.append(sid)

    print("=" * 70)
    print("BEHAVIORAL ACCURACY ANALYSIS")
    print("=" * 70)
    print(f"[info] Session list: {sid_path} ({len(all_sids)} sessions)")
    print(f"[info] PT filter: {args.pt_min_ms}")
    print(f"[info] Output: {out_dir}")

    # Load trial data
    print(f"\n--- Loading trial data ---")
    df = load_session_trials(data_root, all_sids, pt_min_ms=args.pt_min_ms)
    if df.empty:
        raise SystemExit("No trial data loaded")

    for m in sorted(df["monkey"].unique()):
        mdf = df[df["monkey"] == m]
        sids = sorted(mdf["sid"].unique())
        print(f"  Monkey {m}: {len(sids)} sessions, {len(mdf)} trials")
        print(f"    Sessions: {sids}")

    # Compute accuracy table
    print(f"\n--- Computing accuracy tables ---")
    acc_table = compute_accuracy_table(df)

    # Print summary
    for monkey in sorted(acc_table.keys()):
        for ori in ["horizontal", "vertical"]:
            d = acc_table[monkey][ori]
            print(f"\n  Monkey {monkey} {ori}:")
            print(f"    Overall: {d['accuracy']:.4f} ({d['n_correct']}/{d['n_total']})")
            print(f"    Main C: {d['main_C']:+.4f}, Main S: {d['main_S']:+.4f}")
            print(f"    C×S interaction: {d['interaction_CxS']:+.4f}")
            print(f"    T-effect: Δ={d['T_effect_delta']:+.4f}, χ²={d['T_effect_chi2']:.2f}, p={d['T_effect_p']:.4e}")

    # Per-session analysis
    print(f"\n--- Per-session T-effect analysis ---")
    sess_df = per_session_T_effect(df)

    for monkey in sorted(sess_df["monkey"].unique()):
        for ori in ["horizontal", "vertical"]:
            odf = sess_df[(sess_df["monkey"] == monkey) & (sess_df["orientation"] == ori)]
            if odf.empty:
                continue
            deltas = odf["delta_T"].values
            t_stat, t_p = stats.ttest_1samp(deltas, 0)
            n_pos = int((deltas > 0).sum())
            n_neg = int((deltas < 0).sum())
            print(f"  Monkey {monkey} {ori} ({len(deltas)} sessions):")
            print(f"    Mean Δ_T = {np.mean(deltas):+.4f} ± {np.std(deltas, ddof=1)/np.sqrt(len(deltas)):.4f}")
            print(f"    t({len(deltas)-1}) = {t_stat:.3f}, p = {t_p:.4e}")
            print(f"    Sign: {n_pos}+, {n_neg}-")

    # Paired interaction test
    print(f"\n--- Paired interaction tests ---")
    paired = paired_interaction_tests(sess_df)
    for monkey, res in paired.items():
        print(f"\n  Monkey {monkey} ({res['n_paired_sessions']} paired sessions):")
        if "inter_hori_mean" in res:
            print(f"    Interaction hori: {res['inter_hori_mean']:+.4f} (t={res['inter_hori_t']:.3f}, p={res['inter_hori_p']:.4e}, {res['inter_hori_npos']}+/{res['inter_hori_nneg']}-)")
            print(f"    Interaction vert: {res['inter_vert_mean']:+.4f} (t={res['inter_vert_t']:.3f}, p={res['inter_vert_p']:.4e}, {res['inter_vert_npos']}+/{res['inter_vert_nneg']}-)")
            print(f"    Paired diff (H-V): t={res['inter_paired_t']:.3f}, p={res['inter_paired_p']:.4e}")

    # Save JSON summary
    summary = {
        "sessions": {m: sorted(df[df["monkey"] == m]["sid"].unique().tolist())
                     for m in sorted(df["monkey"].unique())},
        "pt_min_ms": args.pt_min_ms,
        "n_trials": {m: int((df["monkey"] == m).sum()) for m in sorted(df["monkey"].unique())},
        "accuracy_table": {},
        "paired_tests": {},
    }
    for monkey in acc_table:
        summary["accuracy_table"][monkey] = {}
        for ori in acc_table[monkey]:
            d = acc_table[monkey][ori].copy()
            summary["accuracy_table"][monkey][ori] = {
                k: (float(v) if isinstance(v, (np.floating, float)) else v)
                for k, v in d.items()
            }
    for monkey in paired:
        summary["paired_tests"][monkey] = {
            k: (float(v) if isinstance(v, (np.floating, float)) else v)
            for k, v in paired[monkey].items()
        }

    json_path = out_dir / "behavioral_accuracy.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  [saved] {json_path}")

    # Save per-session table
    sess_csv = out_dir / "per_session_T_effect.csv"
    sess_df.to_csv(sess_csv, index=False)
    print(f"  [saved] {sess_csv}")

    # Generate figures
    print(f"\n--- Generating figures ---")

    fig_overall_accuracy(acc_table, out_dir / "accuracy_by_orientation")
    print(f"  [saved] accuracy_by_orientation (.png, .pdf)")

    for monkey in sorted(acc_table.keys()):
        fig_interaction_CxS(acc_table, monkey, out_dir / f"interaction_CxS_monkey_{monkey}")
        print(f"  [saved] interaction_CxS_monkey_{monkey} (.png, .pdf)")

    fig_T_effect_per_session(sess_df, out_dir / "T_effect_per_session")
    print(f"  [saved] T_effect_per_session (.png, .pdf)")

    fig_interaction_per_session(sess_df, out_dir / "interaction_per_session")
    print(f"  [saved] interaction_per_session (.png, .pdf)")

    fig_four_cell_grid(acc_table, out_dir / "four_cell_heatmap")
    print(f"  [saved] four_cell_heatmap (.png, .pdf)")

    # --- PT-binned trajectory figures ---
    if "PT_ms" in df.columns and df["PT_ms"].notna().any():
        print(f"\n--- PT-binned trajectory analysis ---")
        pt_bins = np.arange(args.pt_range[0], args.pt_range[1] + args.pt_bin_ms, args.pt_bin_ms)
        print(f"  PT bins: {args.pt_range[0]:.0f}–{args.pt_range[1]:.0f} ms, width={args.pt_bin_ms:.0f} ms "
              f"({len(pt_bins)-1} bins)")

        pt_acc = compute_pt_binned_accuracy(df, pt_bins)
        pt_cp = compute_pt_binned_choice_prob(df, pt_bins)

        if not pt_acc.empty:
            for monkey in sorted(df["monkey"].unique()):
                fig_accuracy_vs_pt(pt_acc, monkey, out_dir / f"accuracy_vs_pt_monkey_{monkey}")
                print(f"  [saved] accuracy_vs_pt_monkey_{monkey} (.png, .pdf)")

            pt_acc.to_csv(out_dir / "pt_binned_accuracy.csv", index=False)
            print(f"  [saved] pt_binned_accuracy.csv")
        else:
            print(f"  [skip] PT-binned accuracy: no bins with sufficient trials")

        if not pt_cp.empty:
            for monkey in sorted(df["monkey"].unique()):
                fig_choice_prob_vs_pt(pt_cp, monkey, out_dir / f"choice_prob_vs_pt_monkey_{monkey}")
                print(f"  [saved] choice_prob_vs_pt_monkey_{monkey} (.png, .pdf)")

            pt_cp.to_csv(out_dir / "pt_binned_choice_prob.csv", index=False)
            print(f"  [saved] pt_binned_choice_prob.csv")
        else:
            print(f"  [skip] PT-binned choice prob: no bins with sufficient trials")

        # Marginal bias figure (P(report Red) and P(saccade +1))
        for monkey in sorted(df["monkey"].unique()):
            fig_marginal_bias_vs_pt(df, pt_bins, monkey,
                                    out_dir / f"marginal_bias_vs_pt_monkey_{monkey}")
            print(f"  [saved] marginal_bias_vs_pt_monkey_{monkey} (.png, .pdf)")

        # Trial-type distribution figure + CSV
        for monkey in sorted(df["monkey"].unique()):
            fig_trial_distribution_vs_pt(df, pt_bins, monkey,
                                         out_dir / f"trial_distribution_vs_pt_monkey_{monkey}")
            print(f"  [saved] trial_distribution_vs_pt_monkey_{monkey} (.png, .pdf)")

        # Save trial distribution CSV
        bin_centers = (pt_bins[:-1] + pt_bins[1:]) / 2.0
        dist_rows = []
        tdf = df[df["PT_ms"].notna()].copy()
        tdf["pt_bin_idx"] = np.digitize(tdf["PT_ms"].values, pt_bins) - 1
        tdf = tdf[(tdf["pt_bin_idx"] >= 0) & (tdf["pt_bin_idx"] < len(bin_centers))]
        for monkey in sorted(tdf["monkey"].unique()):
            mdf = tdf[tdf["monkey"] == monkey]
            for ori in ["horizontal", "vertical"]:
                odf = mdf[mdf["orientation"] == ori]
                for bi, pc in enumerate(bin_centers):
                    bdf = odf[odf["pt_bin_idx"] == bi]
                    n_total = len(bdf)
                    if n_total == 0:
                        continue
                    for c in [-1, 1]:
                        for s in [-1, 1]:
                            n_cell = len(bdf[(bdf["C"] == c) & (bdf["S"] == s)])
                            dist_rows.append({
                                "monkey": monkey, "orientation": ori,
                                "pt_center": float(pc), "C": c, "S": s,
                                "n_trials": n_cell, "n_total_bin": n_total,
                                "proportion": n_cell / n_total,
                            })
        dist_df = pd.DataFrame(dist_rows)
        if not dist_df.empty:
            dist_df.to_csv(out_dir / "pt_trial_distribution.csv", index=False)
            print(f"  [saved] pt_trial_distribution.csv")
    else:
        print(f"\n  [skip] PT-binned trajectory: no PT_ms data available")

    # --- Sliding-window bias-corrected analysis ---
    if "PT_ms" in df.columns and df["PT_ms"].notna().any():
        print(f"\n--- Sliding-window behavioral analysis ---")
        print(f"  Window: {args.sw_window_ms:.0f}ms, step: {args.sw_step_ms:.0f}ms, "
              f"range: {args.sw_range[0]:.0f}–{args.sw_range[1]:.0f}ms")

        for monkey in sorted(df["monkey"].unique()):
            fig_sliding_window_behavioral(
                df, monkey, out_dir / f"sliding_window_monkey_{monkey}",
                window_ms=args.sw_window_ms, step_ms=args.sw_step_ms,
                pt_range=tuple(args.sw_range))
            print(f"  [saved] sliding_window_monkey_{monkey} (.png, .pdf)")

            # Save sliding-window data as CSV
            for ori in ["horizontal", "vertical"]:
                sdf, p_bias = compute_sliding_window_behavioral(
                    df, monkey, ori, window_ms=args.sw_window_ms,
                    step_ms=args.sw_step_ms, pt_range=tuple(args.sw_range))
                if not sdf.empty:
                    sdf.insert(0, "monkey", monkey)
                    sdf.insert(1, "orientation", ori)
                    csv_name = f"sliding_window_monkey_{monkey}_{ori}.csv"
                    sdf.to_csv(out_dir / csv_name, index=False)
                    print(f"  [saved] {csv_name} (p_red_bias={p_bias:.3f})")

    print(f"\n{'='*70}")
    print(f"[done] Behavioral accuracy analysis → {out_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
