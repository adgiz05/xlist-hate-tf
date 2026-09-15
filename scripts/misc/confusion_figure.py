#!/usr/bin/env python3
"""Confusion matrices per approach, as a figure for the error-rate appendix.

A reviewer asks for confusion matrices alongside the class-conditional error
rates. They are a figure rather than a table because the quantity of interest is
a pattern -- which of the four cells an approach concentrates its mistakes in --
and seven 2x2 grids read faster as small multiples than as twenty-eight numbers
in a row.

Cells are row-normalised, i.e. conditioned on the true class, so the rows are
``[TNR, FPR]`` and ``[FNR, TPR]`` and each sums to one. That is what makes the
panels comparable across benchmarks of different prevalence, and it matches how
the companion tables aggregate: the rate is computed per run and then averaged
over runs, so every (model, benchmark, training source) counts once rather than
in proportion to its size.

Encoding follows the magnitude case: a single hue, light to dark, which also
survives greyscale printing. Absolute counts are not shown because they would
be sums over runs of different sizes and would not be comparable between panels.

    uv run scripts/misc/confusion_figure.py
"""
import os
import sys
import argparse
import importlib.util

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.bootstrap import to_cells, cell_counts, TN, FP, FN, TP
from src.utils.paths import DEFAULT_SEED, RUNS_ROOT

_spec = importlib.util.spec_from_file_location(
    "_bootstrap_analysis", os.path.join(project_root, "scripts", "checklist",
                                        "bootstrap_analysis.py"))
BA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BA)

APPROACH_ORDER = [
    "Common-Core", "Legal-Narrow", "Platform-Broad", "Severity-Override",
    "xList-Hate", "Supervised", "Few-Shot CoT",
]
RULES = {"Common-Core", "Legal-Narrow", "Platform-Broad", "Severity-Override"}

# Sequential blue, steps 100 to 700: light means near zero and is allowed to
# recede toward the page.
BLUE_STEPS = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
              "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
              "#0d366b"]
INK = "#1a1a1a"
INK_MUTED = "#6b6b6b"
INK_ON_DARK = "#ffffff"


def _relative_luminance(rgb) -> float:
    """WCAG relative luminance from a 0-1 RGB triple."""
    channels = []
    for c in rgb[:3]:
        channels.append(c / 12.92 if c <= 0.03928
                        else ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(lum_a: float, lum_b: float) -> float:
    hi, lo = max(lum_a, lum_b), min(lum_a, lum_b)
    return (hi + 0.05) / (lo + 0.05)


def ink_for(value: float, cmap) -> str:
    """Whichever ink contrasts more against the cell it sits on.

    Computed rather than thresholded: the mid-blue steps are the case where a
    guessed cutoff picks the worse of the two, and the values in those cells are
    the ones a reader most needs to read.
    """
    bg = _relative_luminance(cmap(value))
    dark = _contrast(bg, _relative_luminance((0.102, 0.102, 0.102)))
    light = _contrast(bg, 1.0)
    return INK_ON_DARK if light >= dark else INK


def collect_rates(models, datasets, seed):
    """Mean row-normalised confusion matrix per approach.

    One matrix per run first, then averaged, so a large benchmark does not
    dominate. Returns ``{approach: (matrix, n_runs)}``.
    """
    acc = {a: [] for a in APPROACH_ORDER}
    for model in models:
        for dataset in datasets:
            runs = []
            try:
                preds, y = BA.load_rule_predictions(model, dataset)
                runs += [{"approach": a, "pred": p, "label": y}
                         for a, p in preds.items()]
            except FileNotFoundError:
                pass
            runs += [{"approach": r["approach"], "pred": r["pred"],
                      "label": r["label"]}
                     for r in BA.load_baseline_runs(model, dataset, seed)]
            for run in runs:
                if run["approach"] not in acc:
                    continue
                counts = cell_counts(to_cells(run["pred"], run["label"]))
                neg = counts[TN] + counts[FP]
                pos = counts[FN] + counts[TP]
                if neg == 0 or pos == 0:
                    continue
                acc[run["approach"]].append(
                    np.array([[counts[TN] / neg, counts[FP] / neg],
                              [counts[FN] / pos, counts[TP] / pos]]))
    return {a: (np.mean(v, axis=0), len(v)) for a, v in acc.items() if v}


def draw(rates, out_base: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE_STEPS)
    present = [a for a in APPROACH_ORDER if a in rates]

    fig, axes = plt.subplots(
        1, len(present), figsize=(1.62 * len(present) + 0.9, 2.35))
    if len(present) == 1:
        axes = [axes]

    for ax, approach in zip(axes, present):
        m, _ = rates[approach]
        ax.imshow(m, cmap=cmap, vmin=0.0, vmax=1.0)

        for i in range(2):
            for j in range(2):
                v = m[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=8.5, color=ink_for(v, cmap))

        title = approach.upper() if approach in RULES else approach
        ax.set_title(title, fontsize=8, color=INK, pad=6)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["not hate", "hate"], fontsize=7, color=INK_MUTED)
        ax.set_xlabel("predicted", fontsize=7.5, color=INK_MUTED, labelpad=2)
        # Row labels only on the leftmost panel: they are the same throughout
        # and repeating them seven times is noise.
        if ax is axes[0]:
            ax.set_yticklabels(["not hate", "hate"], fontsize=7,
                               color=INK_MUTED)
            ax.set_ylabel("true class", fontsize=7.5, color=INK_MUTED,
                          labelpad=2)
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # A hairline gap between cells, so the four fills read as four marks.
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.6)
        ax.tick_params(which="minor", length=0)

    fig.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [f"{out_base}.{e}" for e in ("pdf", "png")]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(BA.MODELS))
    parser.add_argument("--datasets", default=",".join(BA.DATASETS))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=os.path.join(
        FIGURES_ROOT, "confusion_matrices"))
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    rates = collect_rates(models, datasets, args.seed)
    if not rates:
        print("No runs found.")
        return

    print(f"{'approach':20}{'runs':>6}{'TNR':>7}{'FPR':>7}{'FNR':>7}{'TPR':>7}")
    for a in APPROACH_ORDER:
        if a not in rates:
            continue
        m, n = rates[a]
        print(f"{a:20}{n:>6}{m[0, 0]:>7.3f}{m[0, 1]:>7.3f}"
              f"{m[1, 0]:>7.3f}{m[1, 1]:>7.3f}")

    for path in draw(rates, args.out):
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
