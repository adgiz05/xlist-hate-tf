#!/usr/bin/env python3
"""
Train-free feature selection for xList variables (q1..q10).

Uses 95th percentile (instead of maximum) to reduce selection bias from multiple comparisons.
Plots multiple percentile curves (max, p95, p90, p75, p50) to show robustness and bias of selection.

Outputs (in --output_path directory):
    - top3/
    - global/
    - small_llms/
    - mid_llms/
    - big_llms/
    - combined/

Each subfolder contains:
  - feature_selection_heatmap_marginal_nmi.png/.pdf
  - feature_selection_heatmap_marginal_nmi.csv
  - feature_selection_curves_combined.png/.pdf (all datasets' percentile curves in one figure)
  - feature_selection_curves_combined.csv
  - feature_selection_marginal_gain_combined.png/.pdf (all datasets' deltas in one figure)
  - feature_selection_marginal_gain_combined.csv

  Per-dataset outputs in --output_path/<dataset>/:
  - feature_selection_curve_ood_nmi_{dataset}.png/.pdf (percentile curves: max, p95, p90, p75, p50)
  - feature_selection_curve_ood_nmi_{dataset}.csv (all percentiles + n_combinations)
  - feature_selection_curve_marginal_gain_{dataset}.png/.pdf (based on p95)
  - feature_selection_curve_marginal_gain_{dataset}.csv

  - feature_selection_selected_masks_by_k.csv   (train-selected representative mask + test scores per k)
  - feature_selection_top3_subsets_by_k.csv     (top3 train-selected subsets per k + test scores)

Combined figures use 3+2 centered layout (3 datasets top row, 2 datasets centered bottom row).
All figures are publication-ready (300 dpi, PDF + PNG, clean styling).
No model is trained. Only information-theoretic quantities are computed.
"""
import os
import sys
import argparse
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from typing import Dict, List, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import FIGURES_ROOT, ARTIFACTS_ROOT

# Configure matplotlib for publication-quality figures
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
mpl.rcParams['font.size'] = 9
mpl.rcParams['axes.labelsize'] = 10
mpl.rcParams['axes.titlesize'] = 11
mpl.rcParams['xtick.labelsize'] = 9
mpl.rcParams['ytick.labelsize'] = 9
mpl.rcParams['legend.fontsize'] = 9
mpl.rcParams['figure.titlesize'] = 11
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['grid.linewidth'] = 0.5
mpl.rcParams['lines.linewidth'] = 1.5
mpl.rcParams['patch.linewidth'] = 0.8
mpl.rcParams['xtick.major.width'] = 0.8
mpl.rcParams['ytick.major.width'] = 0.8
mpl.rcParams['xtick.major.size'] = 3.5
mpl.rcParams['ytick.major.size'] = 3.5
mpl.rcParams['pdf.fonttype'] = 42  # TrueType fonts
mpl.rcParams['ps.fonttype'] = 42


# -----------------------------
# Configuration (project-specific defaults)
# -----------------------------
DATASETS_ROOT = os.path.join(ARTIFACTS_ROOT, "checklist")
VERSION = "v2"
SELECTION_SPLIT = "train"      # split used to compute NMI for mask selection (train datasets only)
EVAL_SPLIT = "test"         # split used for all evaluation and reporting

DATASETS = ["hatexplain", "measuring_hate_speech", "stormfront", "ethos", "hatecheck"]
TRAIN_DATASETS = ["hatexplain", "measuring_hate_speech", "stormfront"]  # have train/val/test splits
OOD_ONLY_DATASETS = ["ethos", "hatecheck"]                              # test split only; always OOD

# Short names for publication-ready figures
DATASET_LABELS = {
    "hatexplain": "HateX",
    "measuring_hate_speech": "MHS",
    "stormfront": "Storm",
    "ethos": "ETHOS",
    "hatecheck": "HateCheck"
}

FULL_DATASET_LABELS = {
    "hatexplain": "HateXplain",
    "measuring_hate_speech": "Measuring Hate Speech",
    "stormfront": "Stormfront",
    "ethos": "ETHOS",
    "hatecheck": "HateCheck",
}

MODELS = [
    "llama3-1b", "llama3-3b", "gemma3-4b", "mistral-7b",
    "llama3-8b", "gemma3-12b", "mistral-24b", "gemma3-27b"
]

QUESTION_COLS = [f"q{i}" for i in range(1, 11)]
N_BITS = 10
TOPK_MODELS = 3
ALPHA = 1.0

MODEL_GROUPS = {
    "top3": {
        "models": MODELS,
        "aggregation": "topk",
        "topk": TOPK_MODELS,
    },
    "global": {
        "models": MODELS,
        "aggregation": "mean",
    },
    "small_llms": {
        "models": ["llama3-1b", "llama3-3b", "gemma3-4b"],
        "aggregation": "mean",
    },
    "mid_llms": {
        "models": ["mistral-7b", "llama3-8b", "gemma3-12b"],
        "aggregation": "mean",
    },
    "big_llms": {
        "models": ["mistral-24b", "gemma3-27b"],
        "aggregation": "mean",
    },
}

# Percentile for robust feature selection (avoid max overfitting)
SELECTION_PERCENTILE = 95  # Primary percentile reported (top 5%)

# Multiple percentiles to plot for variability assessment
# Max shows selection bias, lower percentiles show robustness
PLOT_PERCENTILES = [100, 95, 90, 75, 50]  # Max (biased), top 5%, 10%, 25%, median

# Minimum number of combinations to show IQR band (avoid unstable estimates)
MIN_COMBINATIONS_FOR_IQR = 100  # Only show IQR when C(10, k) >= 100 (k ∈ [3, 7])

COMPARISON_GROUPS = ["small_llms", "mid_llms", "big_llms"]


# -----------------------------
# I/O helpers
# -----------------------------
def load_answers(version: str, model: str, dataset: str, split: str, root: str) -> pd.DataFrame:
    """Load answers CSV (answers_fixed.csv preferred)."""
    tag = f"version={version}_model={model}"
    split_dir = os.path.join(root, tag, dataset, split)
    fixed = os.path.join(split_dir, "answers_fixed.csv")
    raw = os.path.join(split_dir, "answers.csv")
    path = fixed if os.path.exists(fixed) else raw
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _to_binary_series_allow_nan(s: pd.Series) -> pd.Series:
    """Parse a series into {0.0, 1.0} with NaN for unknown/unparseable values."""
    if pd.api.types.is_numeric_dtype(s):
        x = pd.to_numeric(s, errors="coerce")
        return x.apply(lambda v: np.nan if pd.isna(v) else (1.0 if float(v) > 0.5 else 0.0))

    t = s.astype(str).str.strip().str.lower()
    na_tokens = {"na", "n/a", "nan", "none", "", "null"}
    pos_tokens = {"1", "yes", "y", "true", "si", "sí"}
    neg_tokens = {"0", "no", "n", "false"}

    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[t.isin(pos_tokens)] = 1.0
    out[t.isin(neg_tokens)] = 0.0
    out[t.isin(na_tokens)] = np.nan
    return out


def normalize_questions_and_label(
    df: pd.DataFrame,
    question_cols: List[str],
    label_col: str = "label",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (Q_bin, y_bin) with NaNs dropped."""
    for c in question_cols:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = _to_binary_series_allow_nan(df[c])

    if label_col not in df.columns:
        raise ValueError(f"Missing label column '{label_col}'")

    df[label_col] = _to_binary_series_allow_nan(df[label_col])

    used = question_cols + [label_col]
    valid = ~df[used].isna().any(axis=1)
    if valid.sum() == 0:
        return np.zeros((0, len(question_cols)), dtype=np.uint8), np.zeros((0,), dtype=np.uint8)

    Q = df.loc[valid, question_cols].astype(int).to_numpy(dtype=np.uint8)
    y = df.loc[valid, label_col].astype(int).to_numpy(dtype=np.uint8)
    return Q, y


# -----------------------------
# Information theory
# -----------------------------
def entropy_from_counts(counts: np.ndarray) -> float:
    """Compute entropy H(Z) from counts with natural log."""
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def nmi_from_joint_counts(joint: np.ndarray) -> float:
    """
    Compute NMI(X;Y) = I(X;Y) / H(Y) from joint counts (with smoothing already applied).
    joint: shape (n_states, 2)
    """
    total = joint.sum()
    if total <= 0:
        return 0.0

    pxy = joint / total
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)

    denom = px @ py
    mask = (pxy > 0) & (denom > 0)
    mi = float((pxy[mask] * np.log(pxy[mask] / denom[mask])).sum())

    hy = entropy_from_counts(joint.sum(axis=0))
    if hy <= 1e-12:
        return 0.0
    return float(mi / hy)


def build_state_maps(n_bits: int) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Precompute mapping from full 10-bit state (0..1023) to subset state for each mask.
    maps[mask] -> array length 2^n_bits mapping full_state -> subset_state.
    """
    full_states = 1 << n_bits
    maps: List[np.ndarray] = [None] * (1 << n_bits)
    bitcounts = np.zeros((1 << n_bits,), dtype=np.uint8)

    for mask in range(1 << n_bits):
        bitcounts[mask] = mask.bit_count()

    maps[0] = np.zeros((full_states,), dtype=np.uint16)

    for mask in range(1, 1 << n_bits):
        m = np.zeros((full_states,), dtype=np.uint16)
        selected_bits = [b for b in range(n_bits) if (mask >> b) & 1]
        for s in range(full_states):
            out = 0
            for j, b in enumerate(selected_bits):
                out |= ((s >> b) & 1) << j
            m[s] = out
        maps[mask] = m

    return maps, bitcounts


def counts_fullstate(Q: np.ndarray, y: np.ndarray, n_bits: int) -> np.ndarray:
    """Build counts over full 10-bit state and y. Shape: (2^n_bits, 2)."""
    powers = (1 << np.arange(n_bits, dtype=np.uint16))
    full_state = (Q.astype(np.uint16) * powers).sum(axis=1)  # in [0..1023]
    idx = full_state.astype(np.int32) * 2 + y.astype(np.int32)
    bc = np.bincount(idx, minlength=(1 << n_bits) * 2).reshape((1 << n_bits), 2).astype(np.float64)
    return bc


def nmi_all_masks_from_full_counts(
    full_counts: np.ndarray,
    maps: List[np.ndarray],
    bitcounts: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Compute NMI for every subset mask (0..1023) using weighted aggregation from full-state counts.
    Returns array shape (2^n_bits,), mask 0 is NaN.
    """
    n_bits = int(np.log2(full_counts.shape[0]))
    out = np.full((1 << n_bits,), np.nan, dtype=np.float64)
    out[0] = np.nan

    c0 = full_counts[:, 0]
    c1 = full_counts[:, 1]

    for mask in range(1, 1 << n_bits):
        k = int(bitcounts[mask])
        n_states = 1 << k
        mapping = maps[mask]

        agg0 = np.bincount(mapping, weights=c0, minlength=n_states)
        agg1 = np.bincount(mapping, weights=c1, minlength=n_states)

        # Keep total pseudocount roughly constant across k
        joint = np.stack([agg0, agg1], axis=1) + alpha / n_states
        out[mask] = nmi_from_joint_counts(joint)

    return out


# -----------------------------
# Aggregation and selection
# -----------------------------
def topk_mean_ignore_nan(values: np.ndarray, k: int) -> float:
    """Mean of top-k values ignoring NaNs."""
    v = values[~np.isnan(values)]
    if v.size == 0:
        return np.nan
    v.sort()
    kk = min(k, v.size)
    return float(v[-kk:].mean())


def aggregate_topk_by_dataset(nmi_by_dataset: Dict[str, np.ndarray], topk: int) -> Dict[str, np.ndarray]:
    """
    nmi_by_dataset[dataset] = matrix shape (n_models, 2^n_bits)
    returns agg[dataset] = vector shape (2^n_bits,), topk-mean across models per mask
    """
    agg: Dict[str, np.ndarray] = {}
    for ds, mat in nmi_by_dataset.items():
        vec = np.full((mat.shape[1],), np.nan, dtype=np.float64)
        for mask in range(mat.shape[1]):
            vec[mask] = topk_mean_ignore_nan(mat[:, mask], topk)
        agg[ds] = vec
    return agg


def aggregate_mean_by_dataset(nmi_by_dataset: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    nmi_by_dataset[dataset] = matrix shape (n_models, 2^n_bits)
    returns agg[dataset] = vector shape (2^n_bits,), mean across models per mask
    """
    agg: Dict[str, np.ndarray] = {}
    for ds, mat in nmi_by_dataset.items():
        valid_counts = np.sum(~np.isnan(mat), axis=0)
        sums = np.nansum(mat, axis=0)
        vec = np.divide(sums, valid_counts, out=np.full(mat.shape[1], np.nan, dtype=np.float64), where=valid_counts > 0)
        agg[ds] = vec
    return agg


def masks_of_size(n_bits: int, k: int) -> List[int]:
    """All subset masks with exactly k bits set."""
    masks = []
    for comb in itertools.combinations(range(n_bits), k):
        m = 0
        for b in comb:
            m |= 1 << b
        masks.append(m)
    return masks


def mask_to_questions(mask: int) -> str:
    """Human-readable list of questions in a mask."""
    qs = [f"q{i+1}" for i in range(N_BITS) if (mask >> i) & 1]
    return "{" + ",".join(qs) + "}"


# -----------------------------
# Plotting
# -----------------------------
def save_heatmap(df: pd.DataFrame, out_png: str, title: str) -> None:
    """Save publication-quality heatmap."""
    # Use better aspect ratio for scientific publications
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    # Use colorblind-friendly colormap
    im = ax.imshow(df.to_numpy(), aspect="auto", cmap="viridis",
                   interpolation="nearest")

    # Remove title (should be in figure caption)
    # ax.set_title(title, pad=12)

    # Configure x-axis (shorter labels = less rotation needed)
    ax.set_xticks(np.arange(df.shape[1]))
    ax.set_xticklabels(df.columns.tolist(), rotation=0, ha="center")
    ax.set_xlabel("Dataset", fontweight="normal")

    # Configure y-axis
    ax.set_yticks(np.arange(df.shape[0]))
    ax.set_yticklabels(df.index.tolist())
    ax.set_ylabel("Question", fontweight="normal")

    # Add colorbar with better formatting
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("NMI", rotation=270, labelpad=15)
    cbar.ax.tick_params(labelsize=8)

    # Annotate cells with values (if not too many cells)
    if df.shape[0] * df.shape[1] <= 60:
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                val = df.iloc[i, j]
                if not np.isnan(val):
                    # Choose text color based on background
                    text_color = "white" if val < df.to_numpy().max() * 0.6 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                           color=text_color, fontsize=7, fontweight="normal")

    # Clean up spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.replace('.png', '.pdf'), bbox_inches="tight")
    plt.close(fig)


def save_curve_line_multi_percentile(
    xs: List[int],
    percentile_curves: Dict[int, List[float]],
    out_png: str,
    title: str,
    y_label: str,
) -> None:
    """
    Save publication-quality line plot with multiple percentile curves.

    Args:
        xs: x-axis values (k)
        percentile_curves: dict mapping percentile (e.g., 95, 90, 75, 50) to y-values
        out_png: output filename
        title: plot title (unused, for caption)
        y_label: y-axis label
    """
    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    # Color scheme: darker blue for higher percentiles
    colors = {
        100: "#001F3F",  # Very dark blue (maximum - shows selection bias)
        95: "#0B3D91",   # Dark blue (top 5%)
        90: "#2E86AB",   # Medium-dark blue (top 10%)
        75: "#5FA8D3",   # Medium-light blue (top 25%)
        50: "#A2D2FF",   # Light blue (median)
    }

    # Line widths: emphasize primary percentile, de-emphasize max
    linewidths = {
        100: 1.5,  # Thinner for max (discouraged)
        95: 2.5,   # Thickest for primary
        90: 2.0,
        75: 1.75,
        50: 1.5,
    }

    # Line styles: dashed for max to indicate it's biased
    linestyles = {
        100: "--",  # Dashed for max (biased estimator)
        95: "-",
        90: "-",
        75: "-",
        50: "-",
    }

    # Sort percentiles descending for proper layering
    sorted_percentiles = sorted(percentile_curves.keys(), reverse=True)

    # Plot each percentile curve
    for p in sorted_percentiles:
        ys = percentile_curves[p]
        color = colors.get(p, "#2E86AB")
        lw = linewidths.get(p, 2.0)
        ls = linestyles.get(p, "-")
        label = f"p{p}" if p < 100 else "max"

        ax.plot(xs, ys, marker="o", linestyle=ls, color=color,
                markersize=4, markerfacecolor="white", markeredgewidth=1.2,
                markeredgecolor=color, linewidth=lw, zorder=3, label=label,
                alpha=0.9)

    # Configure axes
    ax.set_xlabel("Number of questions ($k$)", fontweight="normal")
    ax.set_ylabel(y_label, fontweight="normal")
    ax.set_xticks(xs)

    # Subtle grid
    ax.grid(True, alpha=0.25, linewidth=0.5, linestyle="-", color="gray", zorder=1)
    ax.set_axisbelow(True)

    # Set y-axis limits with some padding
    y_all = []
    for ys in percentile_curves.values():
        y_all.extend([y for y in ys if not np.isnan(y)])

    if y_all:
        y_min, y_max = min(y_all), max(y_all)
        y_range = y_max - y_min
        if y_range > 0:
            ax.set_ylim(y_min - 0.05 * y_range, y_max + 0.05 * y_range)

    # Add legend
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)

    # Clean spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.replace('.png', '.pdf'), bbox_inches="tight")
    plt.close(fig)


def save_marginal_gain_bar(curve_k: List[int], curve_vals: List[float], out_png: str, out_csv: str, title: str) -> None:
    """
    Save publication-quality bar chart for Δ curve: Δ(k) = val(k) - val(k-1), for k=2..N.
    """
    deltas = []
    for i in range(1, len(curve_vals)):
        a = curve_vals[i - 1]
        b = curve_vals[i]
        if np.isnan(a) or np.isnan(b):
            deltas.append(np.nan)
        else:
            deltas.append(b - a)

    delta_k = curve_k[1:]
    df = pd.DataFrame({"k": delta_k, "delta_ood_nmi": deltas})
    df.to_csv(out_csv, index=False)

    # Replace NaNs with 0.0 just for plotting, but keep NaNs in CSV
    plot_vals = [0.0 if np.isnan(v) else float(v) for v in deltas]

    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    # Color bars by sign: positive (gain) vs negative (loss)
    colors = ["#06A77D" if v >= 0 else "#D00000" for v in plot_vals]

    ax.bar(delta_k, plot_vals, color=colors, edgecolor="black",
           linewidth=0.5, alpha=0.85, zorder=3)
    ax.axhline(0, color="black", linewidth=1.2, zorder=2)

    # Remove title (should be in figure caption)
    # ax.set_title(title, pad=12)

    # Configure axes
    ax.set_xlabel("Number of questions ($k$)", fontweight="normal")
    ax.set_ylabel("$\Delta$NMI$(k)$", fontweight="normal")
    ax.set_xticks(delta_k)

    # Subtle grid on y-axis only
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.5, linestyle="-",
            color="gray", zorder=1)
    ax.set_axisbelow(True)

    # Clean spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.replace('.png', '.pdf'), bbox_inches="tight")
    plt.close(fig)


def save_curve_line_multi_percentile_combined(
    datasets: List[str],
    curve_k: List[int],
    curves_by_dataset: Dict[str, Dict[int, List[float]]],
    out_png: str,
    out_csv: str,
    dataset_labels: Dict[str, str],
) -> None:
    """
    Save combined figure with all datasets' multi-percentile curves.
    Layout: 3 in top row, 2 centered in bottom row (5 datasets total).
    """
    # Save combined CSV with all datasets and percentiles
    all_rows = []
    for ds in datasets:
        percentile_curves = curves_by_dataset[ds]
        for k_idx, k in enumerate(curve_k):
            row = {"dataset": ds, "k": k}
            for p in sorted(PLOT_PERCENTILES, reverse=True):
                row[f"ood_nmi_p{p}"] = percentile_curves[p][k_idx]
            all_rows.append(row)

    df_combined = pd.DataFrame(all_rows)
    df_combined.to_csv(out_csv, index=False)

    # Create figure with custom layout: 3 top, 2 bottom centered
    from matplotlib.gridspec import GridSpec
    with mpl.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 8,
    }):
        fig = plt.figure(figsize=(13.2, 7.0), facecolor="#ffffff")
        gs = GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.32)

        axes = []
        for i in range(3):
            axes.append(fig.add_subplot(gs[0, i * 2:(i * 2) + 2]))
        for i in range(2):
            axes.append(fig.add_subplot(gs[1, (i * 2) + 1:(i * 2) + 3]))

        # Warm palette (distinct from the blue model-size comparison figure).
        # Use percentile bands to show a continuous spread from p50 -> max.
        band_specs = [
            (100, 95, "#7F2704", 0.20),
            (95, 90, "#E66101", 0.24),
            (90, 75, "#F4A259", 0.30),
            (75, 50, "#FEE8C8", 0.38),
        ]
        line_colors = {
            "max": "#5A1E02",
            "p95": "#B63D00",
            "p50": "#F28E2B",
        }

        sorted_percentiles = sorted(PLOT_PERCENTILES, reverse=True)
        legend_handles = []

        # Use one common y-scale across the whole figure so every panel is
        # directly comparable, regardless of which row it appears in.
        global_vals = []
        for ds in datasets:
            ds_curves = curves_by_dataset[ds]
            for ys in ds_curves.values():
                global_vals.extend([y for y in ys if not np.isnan(y)])

        if global_vals:
            y_min = min(global_vals)
            y_max = max(global_vals)
            y_range = y_max - y_min
            pad = 0.05 * y_range if y_range > 0 else 0.01
            shared_y_limits = (y_min - pad, y_max + pad)
        else:
            shared_y_limits = (-0.01, 0.01)

        for idx, ds in enumerate(datasets):
            ax = axes[idx]
            ax.set_facecolor("#F8FAFC")
            percentile_curves = curves_by_dataset[ds]

            x_vals = np.array(curve_k, dtype=float)

            # Continuous percentile fan (max -> p50)
            for upper_p, lower_p, color, alpha in band_specs:
                y_upper = np.array(percentile_curves[upper_p], dtype=float)
                y_lower = np.array(percentile_curves[lower_p], dtype=float)
                ax.fill_between(
                    x_vals,
                    y_lower,
                    y_upper,
                    color=color,
                    alpha=alpha,
                    linewidth=0,
                    zorder=2,
                )

            # Keep only key guide lines so it does not look like the other lineplot figure.
            max_line = ax.plot(
                x_vals,
                percentile_curves[100],
                color=line_colors["max"],
                linestyle="--",
                linewidth=1.0,
                zorder=4,
                label="max",
            )[0]
            p50_line = ax.plot(
                x_vals,
                percentile_curves[50],
                color=line_colors["p50"],
                linestyle=":",
                linewidth=1.0,
                zorder=4,
                label="p50",
            )[0]

            if idx == 0:
                legend_handles.extend([
                    mpl.patches.Patch(facecolor="#FEE8C8", alpha=0.38, edgecolor="none", label="p75-p50"),
                    mpl.patches.Patch(facecolor="#F4A259", alpha=0.30, edgecolor="none", label="p90-p75"),
                    mpl.patches.Patch(facecolor="#E66101", alpha=0.24, edgecolor="none", label="p95-p90"),
                    mpl.patches.Patch(facecolor="#7F2704", alpha=0.20, edgecolor="none", label="max-p95"),
                    max_line,
                    p50_line,
                ])

            ax.set_title(dataset_labels.get(ds, ds), fontweight="normal", pad=8)
            ax.set_xlabel("$k$")
            ax.set_ylabel("NMI")
            ax.set_xticks(curve_k)
            ax.tick_params(axis="both", which="major", length=4.2, width=0.9, labelsize=10)

            # Show Y-axis label/ticks only on first subplot of each row.
            if idx not in (0, 3):
                ax.set_ylabel("")
                ax.tick_params(axis="y", which="both", left=False, labelleft=False)
            else:
                ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))

            # Subtle layered grid.
            ax.grid(True, axis="y", alpha=0.28, linewidth=0.65, linestyle="-", color="#7A8194", zorder=1)
            ax.grid(True, axis="x", alpha=0.12, linewidth=0.5, linestyle=":", color="#7A8194", zorder=1)
            ax.set_axisbelow(True)

            ax.set_ylim(*shared_y_limits)

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color("#9AA0AE")
            ax.spines['bottom'].set_color("#9AA0AE")
            ax.spines['left'].set_linewidth(0.8)
            ax.spines['bottom'].set_linewidth(0.8)

        fig.legend(
            handles=legend_handles,
            labels=["p75-p50", "p90-p75", "p95-p90", "max-p95", "max", "p50"],
            loc="lower right",
            ncol=1,
            frameon=False,
            bbox_to_anchor=(0.985, 0.02),
            handlelength=2.4,
            columnspacing=1.2,
            fontsize=12,
        )

        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_png.replace('.png', '.pdf'), bbox_inches="tight")
        fig.savefig(out_png.replace('.png', '.svg'), bbox_inches="tight")
        plt.close(fig)


def save_marginal_gain_combined(
    datasets: List[str],
    curve_k: List[int],
    curves_by_dataset: Dict[str, List[float]],
    out_png: str,
    out_csv: str,
    dataset_labels: Dict[str, str],
) -> None:
    """
    Save combined figure with all datasets' marginal gain bars.
    Layout: 3 in top row, 2 centered in bottom row (5 datasets total).
    """
    # Calculate deltas for all datasets
    all_deltas = {}
    all_rows = []

    for ds in datasets:
        vals = curves_by_dataset[ds]
        deltas = []
        for i in range(1, len(vals)):
            a = vals[i - 1]
            b = vals[i]
            if np.isnan(a) or np.isnan(b):
                deltas.append(np.nan)
            else:
                deltas.append(b - a)
        all_deltas[ds] = deltas

        # Save to combined CSV
        delta_k = curve_k[1:]
        for k_idx, k in enumerate(delta_k):
            all_rows.append({
                "dataset": ds,
                "k": k,
                "delta_ood_nmi_p95": deltas[k_idx]
            })

    # Save combined CSV
    df_combined = pd.DataFrame(all_rows)
    df_combined.to_csv(out_csv, index=False)

    # Create figure with custom layout: 3 top, 2 bottom centered
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(13, 6))
    gs = GridSpec(2, 6, figure=fig, hspace=0.4, wspace=0.3)

    # Top row: 3 datasets (positions 0-1, 2-3, 4-5)
    axes = []
    for i in range(3):
        ax = fig.add_subplot(gs[0, i*2:(i*2)+2])
        axes.append(ax)

    # Bottom row: 2 datasets centered (positions 1-2, 3-4)
    for i in range(2):
        ax = fig.add_subplot(gs[1, (i*2)+1:(i*2)+3])
        axes.append(ax)

    delta_k = curve_k[1:]

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        deltas = all_deltas[ds]
        plot_vals = [0.0 if np.isnan(v) else float(v) for v in deltas]

        # Color bars by sign
        colors = ["#06A77D" if v >= 0 else "#D00000" for v in plot_vals]

        ax.bar(delta_k, plot_vals, color=colors, edgecolor="black",
               linewidth=0.5, alpha=0.85, zorder=3)
        ax.axhline(0, color="black", linewidth=1.2, zorder=2)

        # Title with short label
        ax.set_title(dataset_labels.get(ds, ds), fontsize=10, fontweight="normal", pad=8)

        # Configure axes
        ax.set_xlabel("$k$", fontsize=9)
        ax.set_ylabel("$\Delta$NMI$(k)$", fontsize=9)
        ax.set_xticks(delta_k)
        ax.tick_params(labelsize=8)

        # Subtle grid
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5, linestyle="-",
                color="gray", zorder=1)
        ax.set_axisbelow(True)

        # Clean spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.replace('.png', '.pdf'), bbox_inches="tight")
    plt.close(fig)


def save_marginal_gain_group_comparison(
    datasets: List[str],
    curve_k: List[int],
    group_curves_by_dataset: Dict[str, Dict[str, List[float]]],
    out_png: str,
    out_csv: str,
    dataset_labels: Dict[str, str],
) -> None:
    """
    Save one combined figure comparing marginal gains across groups (small/mid/big).

    The figure uses one subplot per dataset and overlays 3 lines (one per group).
    Also saves a long-format CSV with deltas per dataset/k/group.
    """
    delta_k = curve_k[1:]

    # Build long-format CSV and delta cache
    all_rows = []
    all_deltas: Dict[str, Dict[str, List[float]]] = {}
    for group_name, curves_by_dataset in group_curves_by_dataset.items():
        all_deltas[group_name] = {}
        for ds in datasets:
            vals = curves_by_dataset[ds]
            deltas = []
            for i in range(1, len(vals)):
                a = vals[i - 1]
                b = vals[i]
                if np.isnan(a) or np.isnan(b):
                    deltas.append(np.nan)
                else:
                    deltas.append(float(b - a))
            all_deltas[group_name][ds] = deltas

            for i, k in enumerate(delta_k):
                all_rows.append({
                    "dataset": ds,
                    "k": k,
                    "group": group_name,
                    "delta_ood_nmi_p95": deltas[i],
                })

    pd.DataFrame(all_rows).to_csv(out_csv, index=False)

    # Plot layout: 3 top + 2 bottom centered
    from matplotlib.gridspec import GridSpec
    with mpl.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 11,
    }):
        fig = plt.figure(figsize=(13.2, 7.0), facecolor="#ffffff")
        gs = GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.32)

        axes = []
        for i in range(3):
            axes.append(fig.add_subplot(gs[0, i * 2:(i * 2) + 2]))
        for i in range(2):
            axes.append(fig.add_subplot(gs[1, (i * 2) + 1:(i * 2) + 3]))

        # Distinct, colorblind-friendly, conference-style palette
        group_styles = {
            "small_llms": {"label": "Small", "color": "#9ECAE1", "marker": "o", "linestyle": "-"},
            "mid_llms": {"label": "Mid", "color": "#3182BD", "marker": "s", "linestyle": "--"},
            "big_llms": {"label": "Big", "color": "#08519C", "marker": "^", "linestyle": "-."},
        }

        # Use a common y-scale across panels for direct visual comparability
        global_vals = []
        for group_name in COMPARISON_GROUPS:
            if group_name not in all_deltas:
                continue
            for ds in datasets:
                global_vals.extend([v for v in all_deltas[group_name][ds] if not np.isnan(v)])

        if global_vals:
            y_min = min(global_vals)
            y_max = max(global_vals)
            y_range = y_max - y_min
            y_pad = 0.08 * y_range if y_range > 0 else 0.01
            y_limits = (y_min - y_pad, y_max + y_pad)
        else:
            y_limits = (-0.01, 0.01)

        legend_handles = []

        for idx, ds in enumerate(datasets):
            ax = axes[idx]
            ax.set_facecolor("#F8FAFC")

            # Draw one line per group
            for group_name in COMPARISON_GROUPS:
                if group_name not in all_deltas:
                    continue
                style = group_styles[group_name]
                ys = all_deltas[group_name][ds]
                line = ax.plot(
                    delta_k,
                    ys,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    linewidth=2.3,
                    markersize=4.8,
                    markerfacecolor="white",
                    markeredgewidth=1.0,
                    markeredgecolor=style["color"],
                    label=style["label"],
                    zorder=3,
                )[0]
                if idx == 0:
                    legend_handles.append(line)

            ax.axhline(0.0, color="#2B2D42", linewidth=1.2, zorder=2)
            ax.set_title(dataset_labels.get(ds, ds), fontweight="normal", pad=8)
            ax.set_xlabel("$k$")
            ax.set_ylabel("$\\Delta$NMI$(k)$")
            ax.set_xticks(delta_k)
            ax.set_ylim(*y_limits)
            ax.tick_params(axis="both", which="major", length=4.2, width=0.9, labelsize=10)

            # Keep the same tick strategy across all panels when sharing scale.
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=6))
            ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))

            # Show Y-axis label/ticks only on the first subplot of each row.
            if idx not in (0, 3):
                ax.set_ylabel("")
                ax.tick_params(axis="y", which="both", left=False, labelleft=False)

            # Layered grid improves reading exact k-level differences
            ax.grid(True, axis="y", alpha=0.28, linewidth=0.65, linestyle="-", color="#7A8194", zorder=1)
            ax.grid(True, axis="x", alpha=0.12, linewidth=0.5, linestyle=":", color="#7A8194", zorder=1)
            ax.set_axisbelow(True)

            # Soft panel frame for better subplot separation
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color("#9AA0AE")
            ax.spines['bottom'].set_color("#9AA0AE")
            ax.spines['left'].set_linewidth(0.8)
            ax.spines['bottom'].set_linewidth(0.8)

        fig.legend(
            handles=legend_handles,
            labels=[h.get_label() for h in legend_handles],
            loc="lower right",
            ncol=1,
            frameon=False,
            bbox_to_anchor=(0.985, 0.02),
            handlelength=2.4,
            columnspacing=1.2,
            fontsize=12,
        )

        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_png.replace('.png', '.pdf'), bbox_inches="tight")
        fig.savefig(out_png.replace('.png', '.svg'), bbox_inches="tight")
        plt.close(fig)


def save_best_subsets_small_mid_big_table(
    group_table_paths: Dict[str, str],
    out_csv: str,
) -> None:
    """
    Build one long/vertical table with best train-selected subset (rank=1) per k
    for small/mid/big groups.

    Input CSVs are each group's `feature_selection_top3_subsets_by_k.csv`.
    """
    group_order = ["small_llms", "mid_llms", "big_llms"]
    display_name = {
        "small_llms": "small",
        "mid_llms": "mid",
        "big_llms": "big",
    }
    rows_by_group = []

    for group_name in group_order:
        path = group_table_paths[group_name]
        df = pd.read_csv(path)

        # Keep only best subset per k (rank=1)
        best = df[df["rank"] == 1].copy()
        best = best[[
            "k",
            "subset_mask",
            "subset_questions",
            "selection_score_mean_nmi_train",
            "mean_nmi_across_datasets_test",
            "std_nmi_across_datasets_test",
        ]].copy()
        best["group"] = display_name[group_name]
        rows_by_group.append(best)

    out = pd.concat(rows_by_group, axis=0, ignore_index=True)

    # Enforce row order requested by the user: for each k -> small, mid, big.
    group_rank = {"small": 0, "mid": 1, "big": 2}
    out["_group_rank"] = out["group"].map(group_rank)
    out = out.sort_values(["k", "_group_rank"]).drop(columns=["_group_rank"]).reset_index(drop=True)

    # Keep a compact, paper-friendly column order.
    out = out[[
        "k",
        "group",
        "subset_mask",
        "subset_questions",
        "selection_score_mean_nmi_train",
        "mean_nmi_across_datasets_test",
        "std_nmi_across_datasets_test",
    ]]

    out.to_csv(out_csv, index=False)


def save_selected_questions_matrix_3x1(
    group_table_paths: Dict[str, str],
    out_png: str,
    out_csv: str,
) -> None:
    """
    Create a 1x3 figure (small/mid/big) showing selected questions per k.

    x-axis: k (1..N_BITS)
    y-axis: q1..q10
    Marked cell: question is included in the selected subset (rank=1) for that k.
    """
    group_order = ["small_llms", "mid_llms", "big_llms"]
    group_titles = {
        "small_llms": "Small",
        "mid_llms": "Mid",
        "big_llms": "Big",
    }
    # Progression palette aligned with model size
    group_colors = {
        "small_llms": "#9ECAE1",
        "mid_llms": "#3182BD",
        "big_llms": "#08519C",
    }

    # Build binary matrices (rows=q1..q10, cols=k=1..10)
    matrices: Dict[str, np.ndarray] = {}
    csv_rows = []

    for group_name in group_order:
        df = pd.read_csv(group_table_paths[group_name])
        best = df[df["rank"] == 1].copy()

        mat = np.zeros((N_BITS, N_BITS), dtype=int)
        best_by_k = {int(row["k"]): int(row["subset_mask"]) for _, row in best.iterrows()}

        for k in range(1, N_BITS + 1):
            mask = best_by_k.get(k, 0)
            row = {
                "group": group_name.replace("_llms", ""),
                "k": k,
                "subset_mask": int(mask),
            }
            for qi in range(1, N_BITS + 1):
                included = 1 if ((mask >> (qi - 1)) & 1) else 0
                mat[qi - 1, k - 1] = included
                row[f"q{qi}"] = included
            csv_rows.append(row)

        matrices[group_name] = mat

    # Save matrix data for traceability
    pd.DataFrame(csv_rows).to_csv(out_csv, index=False)

    with mpl.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }):
        # Sized to fit comfortably in a double-column paper figure width.
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharex=True, sharey=True)

        for i, group_name in enumerate(group_order):
            ax = axes[i]
            mat = matrices[group_name]

            # Two-color map: white for 0, group color for 1
            cmap = mpl.colors.ListedColormap(["#FFFFFF", group_colors[group_name]])
            norm = mpl.colors.BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)
            ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

            # Titles/labels
            ax.set_title(group_titles[group_name], fontweight="normal", pad=8)
            ax.set_yticks(np.arange(N_BITS))
            ax.set_yticklabels([f"q{j}" for j in range(1, N_BITS + 1)])

            if i == 0:
                ax.set_ylabel("Questions")
            else:
                ax.tick_params(axis="y", which="both", left=False, labelleft=False)

            # Grid to emphasize cells
            ax.set_xticks(np.arange(-0.5, N_BITS, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, N_BITS, 1), minor=True)
            ax.grid(which="minor", color="#D0D4DC", linestyle="-", linewidth=0.6)
            ax.tick_params(which="minor", bottom=False, left=False)

            # Clean frame
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        for ax in axes:
            ax.set_xlabel("Number of questions ($k$)")
            ax.set_xticks(np.arange(N_BITS))
            ax.set_xticklabels([str(k) for k in range(1, N_BITS + 1)])

        plt.tight_layout()
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_png.replace('.png', '.pdf'), bbox_inches="tight")
        fig.savefig(out_png.replace('.png', '.svg'), bbox_inches="tight")
        plt.close(fig)


def save_marginal_nmi_triplet_matrix(
    group_heatmap_paths: Dict[str, str],
    datasets: List[str],
    out_png: str,
    out_csv: str,
) -> None:
    """
    Build one combined questions x datasets figure where each cell contains
    three mini-bars (Small/Mid/Big) with heights proportional to marginal NMI.
    """
    group_order = ["small_llms", "mid_llms", "big_llms"]
    group_display = {"small_llms": "Small", "mid_llms": "Mid", "big_llms": "Big"}
    group_colors = {
        "small_llms": "#9ECAE1",
        "mid_llms": "#3182BD",
        "big_llms": "#08519C",
    }

    question_labels = [f"q{i}" for i in range(1, N_BITS + 1)]

    # Load per-group marginal heatmaps and align rows/cols.
    mats: Dict[str, pd.DataFrame] = {}
    long_rows = []
    for group_name in group_order:
        df = pd.read_csv(group_heatmap_paths[group_name], sep=";", decimal=",", index_col=0)
        df = df.reindex(index=question_labels, columns=datasets)
        mats[group_name] = df

        for q in question_labels:
            for ds in datasets:
                long_rows.append({
                    "group": group_name.replace("_llms", ""),
                    "question": q,
                    "dataset": ds,
                    "nmi": float(df.loc[q, ds]) if pd.notna(df.loc[q, ds]) else np.nan,
                })

    pd.DataFrame(long_rows).to_csv(out_csv, index=False)

    # Normalize bar lengths by the observed maximum NMI in this figure so the
    # largest bars nearly reach lane borders and differences are easier to read.
    all_vals = np.concatenate([mats[g].to_numpy(dtype=float).ravel() for g in group_order])
    finite_vals = all_vals[np.isfinite(all_vals)]
    if finite_vals.size == 0:
        observed_min_nmi = 0.0
        observed_max_nmi = 1.0
    else:
        observed_min_nmi = float(np.min(finite_vals))
        observed_max_nmi = float(np.max(finite_vals))
        if observed_max_nmi <= 0:
            observed_max_nmi = 1.0

    dataset_tick_labels = ["MHS" if d == "measuring_hate_speech" else FULL_DATASET_LABELS[d] for d in datasets]

    with mpl.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 11,
    }):
        fig, ax = plt.subplots(1, 1, figsize=(7.2, 4))

        n_q = len(question_labels)
        n_d = len(datasets)
        ax.set_xlim(-0.5, n_d - 0.5)
        ax.set_ylim(n_q - 0.5, -0.5)

        # Draw cell backgrounds and triple mini-bars.
        for qi, q in enumerate(question_labels):
            for di, ds in enumerate(datasets):
                bg = mpl.patches.Rectangle(
                    (di - 0.5, qi - 0.5),
                    1.0,
                    1.0,
                    facecolor="#F8FAFC",
                    edgecolor="#D0D4DC",
                    linewidth=0.6,
                    zorder=1,
                )
                ax.add_patch(bg)

                # Three horizontal mini-bars in each cell, contiguous left->right:
                # Small | Mid | Big.
                for gi, group_name in enumerate(group_order):
                    val = mats[group_name].loc[q, ds]
                    val = 0.0 if pd.isna(val) else float(np.clip(val, 0.0, 1.0))
                    val = float(np.clip(val / observed_max_nmi, 0.0, 1.0))

                    # One vertical lane for all three groups; each group owns a horizontal segment.
                    # Segment order is fixed (Small, Mid, Big) to enable quick side-by-side comparison.
                    x_left = di - 0.5 + 0.02
                    y0 = qi - 0.5 + 0.06
                    lane_h = 0.88
                    seg_w = 0.30
                    seg_gap = 0.02
                    seg_x0 = x_left + gi * (seg_w + seg_gap)
                    w = seg_w * val  # NMI is in [0,1]

                    # Draw faint lane background so zero values remain visible.
                    lane = mpl.patches.Rectangle(
                        (seg_x0, y0),
                        seg_w,
                        lane_h,
                        facecolor="#EEF1F5",
                        edgecolor="none",
                        zorder=2,
                    )
                    ax.add_patch(lane)

                    bar = mpl.patches.Rectangle(
                        (seg_x0, y0),
                        w,
                        lane_h,
                        facecolor=group_colors[group_name],
                        edgecolor="none",
                        alpha=0.95,
                        zorder=3,
                    )
                    ax.add_patch(bar)

        ax.set_xticks(np.arange(n_d))
        ax.set_xticklabels(dataset_tick_labels, rotation=0, ha="center")
        ax.set_yticks(np.arange(n_q))
        ax.set_yticklabels(question_labels)
        ax.set_xlabel("Dataset")
        ax.set_ylabel("Questions")

        # Frame styling
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color("#9AA0AE")
        ax.spines['bottom'].set_color("#9AA0AE")
        ax.spines['left'].set_linewidth(0.8)
        ax.spines['bottom'].set_linewidth(0.8)

        legend_handles = [
            mpl.patches.Patch(facecolor=group_colors[g], edgecolor="none", label=group_display[g])
            for g in group_order
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            frameon=False,
            ncol=3,
            bbox_to_anchor=(0.995, 0.01),
            handlelength=1.0,
            borderaxespad=0.2,
            labelspacing=0.25,
            columnspacing=0.8,
        )

        # Compact span with raw NMI range for quick scale interpretation.
        ax.text(
            0.005,
            0.01,
            f"NMI range: [{observed_min_nmi:.3f}, {observed_max_nmi:.3f}]",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            color="#4A5568",
            bbox=dict(facecolor="white", edgecolor="#D0D4DC", boxstyle="round,pad=0.18", alpha=0.85),
        )

        plt.tight_layout()
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_png.replace('.png', '.pdf'), bbox_inches="tight")
        fig.savefig(out_png.replace('.png', '.svg'), bbox_inches="tight")
        plt.close(fig)


# -----------------------------
# Main
# -----------------------------
def _compute_nmi_matrices(
    models: List[str],
    datasets: List[str],
    split: str,
    maps: List[np.ndarray],
    bitcounts: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute per-model NMI vectors for all masks on a given split."""
    nmi_by_dataset: Dict[str, np.ndarray] = {
        ds: np.full((len(models), 1 << N_BITS), np.nan, dtype=np.float64) for ds in datasets
    }

    for mi, model in enumerate(models):
        for ds in datasets:
            try:
                df = load_answers(VERSION, model, ds, split, DATASETS_ROOT)
                Q, y = normalize_questions_and_label(df, QUESTION_COLS, label_col="label")
                if Q.shape[0] == 0:
                    continue
                full_counts = counts_fullstate(Q, y, N_BITS)
                nmi_by_dataset[ds][mi, :] = nmi_all_masks_from_full_counts(full_counts, maps, bitcounts, alpha=ALPHA)
            except FileNotFoundError:
                continue

    return nmi_by_dataset


def _aggregate_by_group(
    nmi_by_dataset: Dict[str, np.ndarray],
    aggregation: str,
    topk: int,
) -> Dict[str, np.ndarray]:
    if aggregation == "topk":
        return aggregate_topk_by_dataset(nmi_by_dataset, topk=topk)
    if aggregation == "mean":
        return aggregate_mean_by_dataset(nmi_by_dataset)
    raise ValueError(f"Unknown aggregation strategy: {aggregation}")


def run_group(output_path: str, group_name: str, group_cfg: Dict[str, object], maps: List[np.ndarray], bitcounts: np.ndarray) -> None:
    """Run full feature-selection pipeline for one model group and save all artifacts."""
    os.makedirs(output_path, exist_ok=True)

    models = group_cfg["models"]
    aggregation = str(group_cfg["aggregation"])
    topk = int(group_cfg.get("topk", TOPK_MODELS))
    topk = min(topk, len(models))

    # ---- Compute NMI on SELECTION split (val) for TRAIN_DATASETS only ----
    nmi_select_by_dataset = _compute_nmi_matrices(models=models, datasets=TRAIN_DATASETS, split=SELECTION_SPLIT, maps=maps, bitcounts=bitcounts)
    agg_select = _aggregate_by_group(nmi_select_by_dataset, aggregation=aggregation, topk=topk)

    # ---- Compute NMI on EVAL split (test) for ALL datasets ----
    nmi_eval_by_dataset = _compute_nmi_matrices(models=models, datasets=DATASETS, split=EVAL_SPLIT, maps=maps, bitcounts=bitcounts)
    agg_eval = _aggregate_by_group(nmi_eval_by_dataset, aggregation=aggregation, topk=topk)

    # -----------------------------
    # Figure 1: marginal NMI heatmap (test split)
    # -----------------------------
    heat = []
    for qi in range(1, N_BITS + 1):
        mask = 1 << (qi - 1)
        heat.append([agg_eval[ds][mask] for ds in DATASETS])

    heat_df = pd.DataFrame(heat, index=[f"q{i}" for i in range(1, N_BITS + 1)], columns=DATASETS)
    heat_csv = os.path.join(output_path, "feature_selection_heatmap_marginal_nmi.csv")
    heat_png = os.path.join(output_path, "feature_selection_heatmap_marginal_nmi.png")
    heat_df.to_csv(heat_csv, sep=";", decimal=",")

    # Create version with short labels for plotting
    heat_df_plot = heat_df.rename(columns=DATASET_LABELS)
    save_heatmap(heat_df_plot, heat_png, title="Marginal NMI per question and dataset (test)")

    # -----------------------------
    # OOD curves per heldout dataset + marginal gain per heldout dataset
    # -----------------------------
    masks_by_k = {k: masks_of_size(N_BITS, k) for k in range(1, N_BITS + 1)}
    curve_k = list(range(1, N_BITS + 1))

    # Select one representative subset per k using only train splits from
    # HateXplain, MHS, and Stormfront. Test NMI is only reported afterwards.
    selected_rows = []
    top3_rows = []

    for k in curve_k:
        scored_masks = []
        for mask in masks_by_k[k]:
            train_vals = np.array([agg_select[d][mask] for d in TRAIN_DATASETS], dtype=np.float64)
            if np.all(np.isnan(train_vals)):
                continue

            train_score = float(np.nanmean(train_vals))
            test_vals = np.array([agg_eval[d][mask] for d in DATASETS], dtype=np.float64)
            mean_test = float(np.nanmean(test_vals))
            std_test = float(np.nanstd(test_vals))
            scored_masks.append((train_score, mean_test, std_test, mask, test_vals))

        if not scored_masks:
            continue

        scored_masks.sort(key=lambda t: (t[0], t[1]), reverse=True)
        best_train_score, best_mean_test, best_std_test, best_mask, best_test_vals = scored_masks[0]
        selected_row = {
            "k": k,
            "selection_datasets": ",".join(TRAIN_DATASETS),
            "selection_split": SELECTION_SPLIT,
            "selected_mask_best_train": int(best_mask),
            "selected_questions_best_train": mask_to_questions(best_mask),
            "selection_score_mean_nmi_train": float(best_train_score),
            "mean_nmi_across_datasets_test": float(best_mean_test),
            "std_nmi_across_datasets_test": float(best_std_test),
            "n_valid_masks": len(scored_masks),
        }
        for ds, val in zip(DATASETS, best_test_vals):
            selected_row[f"nmi_test_{ds}"] = float(val) if not np.isnan(val) else np.nan
        selected_rows.append(selected_row)

        for rank, (train_score, mean_test, std_test, mask, test_vals) in enumerate(scored_masks[:3], start=1):
            row = {
                "k": k,
                "rank": rank,
                "subset_mask": int(mask),
                "subset_questions": mask_to_questions(mask),
                "selection_score_mean_nmi_train": float(train_score),
                "mean_nmi_across_datasets_test": float(mean_test),
                "std_nmi_across_datasets_test": float(std_test),
            }
            for ds, val in zip(DATASETS, test_vals):
                row[f"nmi_test_{ds}"] = float(val) if not np.isnan(val) else np.nan
            top3_rows.append(row)

    selected_df = pd.DataFrame(selected_rows)
    selected_csv = os.path.join(output_path, "feature_selection_selected_masks_by_k.csv")
    selected_df.to_csv(selected_csv, index=False)

    table_df = pd.DataFrame(top3_rows)
    table_csv = os.path.join(output_path, "feature_selection_top3_subsets_by_k.csv")
    table_df.to_csv(table_csv, index=False)

    # Store per-heldout curve values (with multiple percentiles)
    ood_curves_by_dataset: Dict[str, Dict[int, List[float]]] = {
        d: {p: [] for p in PLOT_PERCENTILES} for d in DATASETS
    }

    for k in curve_k:
        for heldout in DATASETS:
            selection_sets = [d for d in TRAIN_DATASETS if d != heldout]
            if not selection_sets:
                for p in PLOT_PERCENTILES:
                    ood_curves_by_dataset[heldout][p].append(np.nan)
                continue

            # Evaluate all masks and rank by the configured selection split.
            scored_masks = []
            for mask in masks_by_k[k]:
                train_score = np.nanmean([agg_select[d][mask] for d in selection_sets])
                if np.isnan(train_score):
                    continue
                test_score = agg_eval[heldout][mask]
                if np.isnan(test_score):
                    continue
                scored_masks.append((mask, train_score, test_score))

            if not scored_masks:
                for p in PLOT_PERCENTILES:
                    ood_curves_by_dataset[heldout][p].append(np.nan)
                continue

            # Sort by selection score (descending).
            scored_masks.sort(key=lambda x: x[1], reverse=True)

            # Extract test scores
            test_scores = np.array([x[2] for x in scored_masks])

            # Calculate all percentiles on test scores
            percentile_values = {}
            for p in PLOT_PERCENTILES:
                percentile_values[p] = float(np.percentile(test_scores, p))
                ood_curves_by_dataset[heldout][p].append(percentile_values[p])

    # Save per-dataset curves and per-dataset deltas (Figure 3)
    for heldout in DATASETS:
        # Get percentile curves for this dataset
        percentile_curves = ood_curves_by_dataset[heldout]

        # Create dataset-specific subdirectory
        dataset_path = os.path.join(output_path, heldout)
        os.makedirs(dataset_path, exist_ok=True)

        # Prepare CSV with all percentiles
        csv_data = {"k": curve_k}
        for p in sorted(PLOT_PERCENTILES, reverse=True):
            csv_data[f"ood_nmi_p{p}"] = percentile_curves[p]

        # Calculate number of combinations
        from math import comb
        csv_data["n_combinations"] = [comb(N_BITS, k) for k in curve_k]

        curve_df = pd.DataFrame(csv_data)
        curve_csv = os.path.join(dataset_path, f"feature_selection_curve_ood_nmi_{heldout}.csv")
        curve_png = os.path.join(dataset_path, f"feature_selection_curve_ood_nmi_{heldout}.png")
        curve_df.to_csv(curve_csv, index=False)

        # Plot with multi-percentile curves
        save_curve_line_multi_percentile(
            xs=curve_k,
            percentile_curves=percentile_curves,
            out_png=curve_png,
            title=f"OOD NMI vs #questions (held-out: {heldout})",
            y_label="NMI",
        )

        # Save marginal gain using p95 (primary percentile)
        delta_csv = os.path.join(dataset_path, f"feature_selection_curve_marginal_gain_{heldout}.csv")
        delta_png = os.path.join(dataset_path, f"feature_selection_curve_marginal_gain_{heldout}.png")
        save_marginal_gain_bar(
            curve_k=curve_k,
            curve_vals=percentile_curves[SELECTION_PERCENTILE],  # Use p95 for deltas
            out_png=delta_png,
            out_csv=delta_csv,
            title=f"Marginal gain ΔNMI(k) (held-out: {heldout})",
        )

    # -----------------------------
    # Combined marginal gain figure (all datasets in one)
    # -----------------------------
    combined_delta_png = os.path.join(output_path, "feature_selection_marginal_gain_combined.png")
    combined_delta_csv = os.path.join(output_path, "feature_selection_marginal_gain_combined.csv")

    # Extract p95 curves for all datasets
    ood_curve_p95_by_dataset = {d: ood_curves_by_dataset[d][SELECTION_PERCENTILE] for d in DATASETS}

    save_marginal_gain_combined(
        datasets=DATASETS,
        curve_k=curve_k,
        curves_by_dataset=ood_curve_p95_by_dataset,
        out_png=combined_delta_png,
        out_csv=combined_delta_csv,
        dataset_labels=DATASET_LABELS,
    )

    # -----------------------------
    # Combined line plots figure (all datasets in one)
    # -----------------------------
    combined_curves_png = os.path.join(output_path, "feature_selection_curves_combined.png")
    combined_curves_csv = os.path.join(output_path, "feature_selection_curves_combined.csv")

    save_curve_line_multi_percentile_combined(
        datasets=DATASETS,
        curve_k=curve_k,
        curves_by_dataset=ood_curves_by_dataset,
        out_png=combined_curves_png,
        out_csv=combined_curves_csv,
        dataset_labels=FULL_DATASET_LABELS,
    )

    print(f"✓ Done [{group_name}] using {len(models)} models ({aggregation}{f', topk={topk}' if aggregation == 'topk' else ''}).")
    print(f"  - Output dir: {output_path}")
    print(f"  - {heat_png}")
    print(f"  - {combined_curves_png}")
    print(f"  - {combined_delta_png}")
    print(f"  - {selected_csv}")
    print(f"  - {table_csv}")

    return ood_curve_p95_by_dataset


def main(output_path: str) -> None:
    os.makedirs(output_path, exist_ok=True)

    # Validate group model names early
    unknown_models = sorted({m for cfg in MODEL_GROUPS.values() for m in cfg["models"] if m not in MODELS})
    if unknown_models:
        raise ValueError(f"Unknown model names in MODEL_GROUPS: {unknown_models}")

    maps, bitcounts = build_state_maps(N_BITS)

    # Keep p95 curves from each group so we can build cross-group comparisons
    group_p95_curves: Dict[str, Dict[str, List[float]]] = {}
    group_output_dirs: Dict[str, str] = {}

    for group_name, group_cfg in MODEL_GROUPS.items():
        group_out = os.path.join(output_path, group_name)
        group_output_dirs[group_name] = group_out
        group_p95_curves[group_name] = run_group(
            output_path=group_out,
            group_name=group_name,
            group_cfg=group_cfg,
            maps=maps,
            bitcounts=bitcounts,
        )

    # Build cross-group marginal gain comparison for the three paper-facing groups
    missing_groups = [g for g in COMPARISON_GROUPS if g not in group_p95_curves]
    if missing_groups:
        raise ValueError(f"Missing required groups for comparison plot: {missing_groups}")

    combined_out = os.path.join(output_path, "combined")
    os.makedirs(combined_out, exist_ok=True)

    comparison_png = os.path.join(combined_out, "feature_selection_marginal_gain_small_mid_big.png")
    comparison_csv = os.path.join(combined_out, "feature_selection_marginal_gain_small_mid_big.csv")
    save_marginal_gain_group_comparison(
        datasets=DATASETS,
        curve_k=list(range(1, N_BITS + 1)),
        group_curves_by_dataset={g: group_p95_curves[g] for g in COMPARISON_GROUPS},
        out_png=comparison_png,
        out_csv=comparison_csv,
        dataset_labels=FULL_DATASET_LABELS,
    )

    # Best subset table per k: small vs mid vs big in one table.
    best_table_csv = os.path.join(combined_out, "feature_selection_best_subsets_small_mid_big_by_k.csv")
    comparison_table_paths = {
        g: os.path.join(group_output_dirs[g], "feature_selection_top3_subsets_by_k.csv")
        for g in COMPARISON_GROUPS
    }
    save_best_subsets_small_mid_big_table(
        group_table_paths=comparison_table_paths,
        out_csv=best_table_csv,
    )

    # 3x1 matrix figure: selected questions by k for small/mid/big.
    selected_matrix_png = os.path.join(combined_out, "feature_selection_selected_questions_small_mid_big_matrix.png")
    selected_matrix_csv = os.path.join(combined_out, "feature_selection_selected_questions_small_mid_big_matrix.csv")
    save_selected_questions_matrix_3x1(
        group_table_paths=comparison_table_paths,
        out_png=selected_matrix_png,
        out_csv=selected_matrix_csv,
    )

    # One combined marginal NMI matrix with triple mini-bars per cell (small/mid/big).
    marginal_triplet_png = os.path.join(combined_out, "feature_selection_marginal_nmi_small_mid_big_triplet_matrix.png")
    marginal_triplet_csv = os.path.join(combined_out, "feature_selection_marginal_nmi_small_mid_big_triplet_matrix.csv")
    save_marginal_nmi_triplet_matrix(
        group_heatmap_paths={
            g: os.path.join(group_output_dirs[g], "feature_selection_heatmap_marginal_nmi.csv")
            for g in COMPARISON_GROUPS
        },
        datasets=DATASETS,
        out_png=marginal_triplet_png,
        out_csv=marginal_triplet_csv,
    )

    print(f"\nCreated cross-group comparison in: {combined_out}")
    print(f"  - {comparison_png}")
    print(f"  - {comparison_csv}")
    print(f"  - {best_table_csv}")
    print(f"  - {selected_matrix_png}")
    print(f"  - {selected_matrix_csv}")
    print(f"  - {marginal_triplet_png}")
    print(f"  - {marginal_triplet_csv}")

    print("\nAll groups completed.")
    print(f"Created subfolders under: {output_path}")
    print(f"Groups: {', '.join(MODEL_GROUPS.keys())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train-free feature selection (LODO, train-free).")
    parser.add_argument(
        "--output_path",
        type=str,
        default=os.path.join(FIGURES_ROOT, "feature_selection_"),
        help="Directory to save output CSVs and PNGs",
    )
    args = parser.parse_args()
    main(args.output_path)
