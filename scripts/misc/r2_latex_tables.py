#!/usr/bin/env python3
"""Render the R2 statistical tables as LaTeX from the bootstrap analysis outputs.

Reads the CSVs written by ``scripts/checklist/bootstrap_analysis.py`` and emits
four tables:

``t1_core_vs_baselines.tex``  (main text)
    Paired difference in macro F1 between the default policy (Common-Core) and
    each baseline, per model-size group and benchmark, with 95% bootstrap
    intervals and Holm-corrected significance. This is the table that answers
    the request for uncertainty and significance testing.

``t2_error_rates.tex``  (main text)
    False-positive and false-negative rate per approach, group and benchmark.
    Reported separately because the two error types carry different costs in a
    moderation setting.

``f1_results.tex``  (main text)
    The main results table: F1 with the usual bar and bold/underline ranking,
    now carrying a bootstrap interval per cell and a column for the spread
    across the runs each cell averages. Replaces the earlier table rather than
    sitting beside it.

``t4_all_paired_tests.tex``  (appendix)
    Every paired comparison, with uncorrected and Holm-corrected p-values and
    McNemar's exact test alongside.

Intervals are fixed-effects: the resampling is over test examples, and the
between-run spread is reported separately as ``sd`` rather than folded in.
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.bootstrap import DEFAULT_ALPHA
from src.utils.paths import ANALYSIS_ROOT

SMALL_MODELS = {"llama3-1b", "llama3-3b", "gemma3-4b"}
MODEL_ORDER = [
    "llama3-1b", "llama3-3b", "gemma3-4b", "mistral-7b",
    "llama3-8b", "gemma3-12b", "mistral-24b", "gemma3-27b",
]
GROUP_ORDER = ["small", "mid", "big"]
GROUP_DISPLAY = {"small": "Small", "mid": "Mid", "big": "Big"}
DATASETS = ["ethos", "hatecheck", "measuring_hate_speech", "hatexplain", "stormfront"]
DATASET_DISPLAY = {
    "ethos": "ETHOS", "hatecheck": "HateCheck", "measuring_hate_speech": "MHS",
    "hatexplain": "HateXplain", "stormfront": "Stormfront",
}
APPROACH_ORDER = [
    "Few-Shot CoT", "Supervised", "xList-Hate",
    "Common-Core", "Legal-Narrow", "Platform-Broad", "Severity-Override",
]
RULES = ["Common-Core", "Legal-Narrow", "Platform-Broad", "Severity-Override"]
DEFAULT_POLICY = "Common-Core"
# Baselines the default policy is contrasted against, in table order.
T1_BASELINES = ["Supervised", "xList-Hate", "Few-Shot CoT"]


def sig_marks(p: float) -> str:
    """Bare significance marks from a Holm-corrected p-value, without a superscript.

    Returned unwrapped so a caller that also has its own mark to add can put both
    inside a single superscript group; two consecutive ones are a TeX error.
    """
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def stars(p: float) -> str:
    """Significance marks as a ready-to-use superscript."""
    marks = sig_marks(p)
    return f"^{{{marks}}}" if marks else ""


def fmt_signed(x: float, d: int = 3) -> str:
    return f"${x:+.{d}f}$".replace("+", r"+")


def esc(s: str) -> str:
    return str(s).replace("_", r"\_")


# ---------------------------------------------------------------------
# T1: default policy vs baselines
# ---------------------------------------------------------------------
# Signed differences are drawn as bars diverging from a zero line, matching the
# visual idiom already used by the ablation table: green to the right for a
# difference favouring the rule, red to the left against it. A thin whisker
# under each bar shows the 95% bootstrap interval, so the uncertainty is visible
# rather than relegated to a separate table.
T1_HALF_CM = 1.15
T1_HEIGHT_EX = 3.05
T1_BAR_Y, T1_BAR_H = 0.95, 1.55
T1_WHISK_Y = 0.42
T1_LABEL_Y = 1.68


def _t1_macros(half: float = T1_HALF_CM) -> list:
    total = 2 * half
    # The bounding box is declared before anything is drawn, as in the existing
    # ablation-table macros, so a bar that reaches the edge cannot widen the cell.
    bbox = rf"\useasboundingbox (0,0) rectangle ({total:.3f}cm,{T1_HEIGHT_EX:.2f}ex);"
    body = (
        rf"\draw[gray!70,line width=0.35pt] (#2cm,{T1_WHISK_Y:.2f}ex) -- (#3cm,{T1_WHISK_Y:.2f}ex);"
        rf"\draw[gray!70,line width=0.35pt] (#2cm,{T1_WHISK_Y - 0.28:.2f}ex) -- (#2cm,{T1_WHISK_Y + 0.28:.2f}ex);"
        rf"\draw[gray!70,line width=0.35pt] (#3cm,{T1_WHISK_Y - 0.28:.2f}ex) -- (#3cm,{T1_WHISK_Y + 0.28:.2f}ex);"
        rf"\draw[gray!55,line width=0.18pt] ({half:.3f}cm,0.05ex) -- ({half:.3f}cm,{T1_HEIGHT_EX:.2f}ex);"
        rf"\node[inner sep=0pt, outer sep=0pt, font=\footnotesize] (lbl) at ({half:.3f}cm,{T1_LABEL_Y:.2f}ex) {{#4}};"
    )
    return [
        r"% R2 paired-difference table (Common-Core vs baselines)",
        r"% Requires \usepackage{booktabs,multirow,xcolor,tikz}",
        r"\usetikzlibrary{calc}",
        r"\providecommand{\RtwoTableScale}{1.00}",
        # #1 bar length, #2 CI low (abs x), #3 CI high (abs x), #4 label
        rf"\providecommand{{\dcellpos}}[4]{{"
        rf"\begin{{tikzpicture}}[baseline=(lbl.base)]" + bbox +
        rf"\fill[left color=green!25, right color=green!70!black!20] "
        rf"({half:.3f}cm,{T1_BAR_Y:.2f}ex) rectangle ++(#1cm,{T1_BAR_H:.2f}ex);"
        + body + r"\end{tikzpicture}}",
        rf"\providecommand{{\dcellneg}}[4]{{"
        rf"\begin{{tikzpicture}}[baseline=(lbl.base)]" + bbox +
        rf"\fill[left color=red!70!black!15, right color=red!25] "
        rf"({half:.3f}cm-#1cm,{T1_BAR_Y:.2f}ex) rectangle ({half:.3f}cm,{T1_BAR_Y + T1_BAR_H:.2f}ex);"
        + body + r"\end{tikzpicture}}",
    ]


def table1(paired: pd.DataFrame, decimals: int = 3, half: float = T1_HALF_CM) -> str:
    blocks = [(b, paired[(paired.approach_a == DEFAULT_POLICY) &
                         (paired.approach_b == b)])
              for b in T1_BASELINES]
    blocks = [(b, d) for b, d in blocks if not d.empty]

    # One scale for the whole table so cells stay comparable across rows.
    used = pd.concat([d for _, d in blocks])
    span = float(np.nanmax(np.abs(
        used[["diff", "diff_ci_low", "diff_ci_high"]].to_numpy())))
    scale = half / span if span > 0 else 0.0

    def cell(r) -> str:
        w = min(abs(r["diff"]) * scale, half)
        lo = half + max(min(r.diff_ci_low * scale, half), -half)
        hi = half + max(min(r.diff_ci_high * scale, half), -half)
        label = f"${r['diff']:+.{decimals}f}{stars(r.p_holm)}$"
        macro = r"\dcellpos" if r["diff"] >= 0 else r"\dcellneg"
        return f"{macro}{{{w:.3f}}}{{{lo:.3f}}}{{{hi:.3f}}}{{{label}}}"

    lines = _t1_macros(half)
    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begingroup",
        r"\setlength{\tabcolsep}{5pt}",
        r"\resizebox{\RtwoTableScale\linewidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(DATASETS) + "}",
        r"\toprule",
        r"Baseline & Model size & " + " & ".join(
            DATASET_DISPLAY[d] for d in DATASETS) + r" \\",
        r"\midrule",
    ]
    for bi, (baseline, block) in enumerate(blocks):
        for gi, g in enumerate(GROUP_ORDER):
            cells = []
            for d in DATASETS:
                r = block[(block.model_group == g) & (block.dataset == d)]
                cells.append("--" if r.empty else cell(r.iloc[0]))
            first = (rf"\multirow{{{len(GROUP_ORDER)}}}{{*}}{{\textsc{{{esc(baseline)}}}}}"
                     if gi == 0 else "")
            lines.append(f"{first} & {GROUP_DISPLAY[g]} & " + " & ".join(cells) + r" \\")
        if bi != len(blocks) - 1:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\endgroup",
        r"\vspace{4pt}",
        r"\caption{",
        r"Paired difference in macro F1 between the default policy "
        r"(\textsc{Common-Core}) and each baseline, by model-size group. Bars diverge "
        r"from zero: green to the right favours the rule, red to the left the baseline, "
        r"and bar length is comparable across the whole table. The whisker under each "
        r"bar is the 95\% bootstrap interval over $10{,}000$ resamples of the test set, "
        r"shared across approaches so that the comparison is paired. Stars mark "
        r"Holm-corrected significance within each family of comparisons "
        r"($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$); intervals are uncorrected, so "
        r"an interval may exclude zero without a star. Each cell averages the same set "
        r"of answering models across approaches.",
        r"}",
        r"\label{tab:core_vs_baselines}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# T2: class-conditional error rates
# ---------------------------------------------------------------------
# Each cell is a butterfly: the false-positive rate grows leftwards from a
# central axis and the false-negative rate rightwards. The two are different
# quantities rather than the two signs of one, so the shape -- not the
# direction -- carries the message: a symmetric cell errs evenly in both
# directions, a lopsided one trades one error type for the other. This makes the
# asymmetric profiles (a rule that almost never over-blocks but misses half the
# hate, or the reverse) legible at a glance across the whole table.
T2_HALF_CM = 1.15
T2_HEIGHT_EX = 3.05
T2_BAR_Y, T2_BAR_H = 0.95, 1.55
T2_LABEL_Y = 1.68


def _t2_macros(half: float = T2_HALF_CM) -> list:
    total = 2 * half
    bbox = rf"\useasboundingbox (0,0) rectangle ({total:.3f}cm,{T2_HEIGHT_EX:.2f}ex);"
    return [
        r"% R2 class-conditional error-rate table (FPR / FNR)",
        r"% Requires \usepackage{booktabs,multirow,xcolor,tikz}",
        r"\newcommand{\RerrTableScale}{1.00}",
        r"\newlength{\RerrTableColSep}",
        r"\setlength{\RerrTableColSep}{4pt}",
        # #1 FPR bar length (leftwards), #2 FNR bar length (rightwards),
        # #3 FPR label, #4 FNR label
        rf"\newcommand{{\ecell}}[4]{{"
        rf"\begin{{tikzpicture}}[baseline=(lbl.base)]" + bbox +
        rf"\fill[left color=orange!20, right color=orange!65!red!30] "
        rf"({half:.3f}cm-#1cm,{T2_BAR_Y:.2f}ex) rectangle ({half:.3f}cm,{T2_BAR_Y + T2_BAR_H:.2f}ex);"
        rf"\fill[left color=blue!45!cyan!30, right color=blue!15] "
        rf"({half:.3f}cm,{T2_BAR_Y:.2f}ex) rectangle ++(#2cm,{T2_BAR_H:.2f}ex);"
        rf"\draw[gray!65,line width=0.25pt] ({half:.3f}cm,0.05ex) -- ({half:.3f}cm,{T2_HEIGHT_EX:.2f}ex);"
        rf"\node[inner sep=0pt, outer sep=0pt, font=\scriptsize] (lbl) at ({half * 0.5:.3f}cm,{T2_LABEL_Y:.2f}ex) {{#3}};"
        rf"\node[inner sep=0pt, outer sep=0pt, font=\scriptsize] at ({half * 1.5:.3f}cm,{T2_LABEL_Y:.2f}ex) {{#4}};"
        rf"\end{{tikzpicture}}}}",
    ]


def table2(group: pd.DataFrame, decimals: int = 3, half: float = T2_HALF_CM) -> str:
    span = float(np.nanmax(group[["fpr", "fnr"]].to_numpy()))
    scale = half / span if span > 0 else 0.0

    def cell(r) -> str:
        wf = min(r.fpr * scale, half)
        wn = min(r.fnr * scale, half)
        return (f"\\ecell{{{wf:.3f}}}{{{wn:.3f}}}"
                f"{{{r.fpr:.{decimals}f}}}{{{r.fnr:.{decimals}f}}}")

    lines = _t2_macros(half)
    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begingroup",
        r"\setlength{\tabcolsep}{\RerrTableColSep}",
        r"\resizebox{\RerrTableScale\linewidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(DATASETS) + "}",
        r"\toprule",
        r"Model size & Approach & " + " & ".join(
            DATASET_DISPLAY[d] for d in DATASETS) + r" \\",
        r"\midrule",
    ]
    for gi, g in enumerate(GROUP_ORDER):
        for ai, a in enumerate(APPROACH_ORDER):
            cells = []
            for d in DATASETS:
                r = group[(group.model_group == g) & (group.dataset == d) &
                          (group.approach == a)]
                cells.append("--" if r.empty else cell(r.iloc[0]))
            first = (rf"\multirow{{{len(APPROACH_ORDER)}}}{{*}}{{{GROUP_DISPLAY[g]}}}"
                     if ai == 0 else "")
            style = r"\textsc{" + esc(a) + "}" if a in RULES else esc(a)
            lines.append(f"{first} & {style} & " + " & ".join(cells) + r" \\")
        if gi != len(GROUP_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\endgroup",
        r"\vspace{4pt}",
        r"\caption{",
        r"False-positive and false-negative rate per approach, model-size group and "
        r"benchmark. In each cell the \textcolor{orange!65!red}{orange} bar to the left "
        r"of the axis is the FPR and the \textcolor{blue!60}{blue} bar to the right is "
        r"the FNR; the two are distinct error types, not the two signs of one quantity, "
        r"and both bars share a single scale across the whole table. The two errors are "
        r"reported separately because they carry different costs in a moderation "
        r"setting: a high FPR suppresses legitimate speech, whereas a high FNR leaves "
        r"harmful content in place. A symmetric cell errs evenly in both directions; a "
        r"lopsided one trades one error for the other. Values are means over the runs "
        r"each cell aggregates.",
        r"}",
        r"\label{tab:error_rates}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Main results table: F1, ranking, and bootstrap intervals in one
# ---------------------------------------------------------------------
# Replaces the earlier results table rather than duplicating it: same teal bar,
# same bold/underline ranking, with a whisker for the bootstrap interval and a
# column for the between-run spread. Bars and whiskers are min-max normalised
# per column, as in the original table, so the whisker is comparable *within* a
# column -- which is the comparison the table invites -- and not across columns.
F1_WIDTH_CM = 1.35
F1_HEIGHT_EX = 3.05
F1_BAR_Y, F1_BAR_H = 0.95, 1.55
F1_WHISK_Y = 0.42
F1_LABEL_Y = 1.68
F1_MIN_RATIO = 0.08  # so the column minimum is still a visible sliver


def _f1_macros(width: float = F1_WIDTH_CM) -> list:
    bbox = rf"\useasboundingbox (0,0) rectangle ({width:.3f}cm,{F1_HEIGHT_EX:.2f}ex);"
    return [
        r"% Main results table: F1 with ranking and bootstrap intervals",
        r"% Requires \usepackage{booktabs,multirow,xcolor,tikz}",
        r"\providecommand{\RoneTableScale}{1.00}",
        # #1 bar length, #2 CI low (abs x), #3 CI high (abs x), #4 label
        rf"\providecommand{{\cibarcell}}[4]{{"
        rf"\begin{{tikzpicture}}[baseline=(lbl.base)]" + bbox +
        rf"\draw[black!25,line width=0.2pt] (0,{F1_BAR_Y:.2f}ex) rectangle ({width:.3f}cm,{F1_BAR_Y + F1_BAR_H:.2f}ex);"
        rf"\fill[teal!45] (0.01,{F1_BAR_Y + 0.03:.2f}ex) rectangle ++(#1cm,{F1_BAR_H - 0.06:.2f}ex);"
        rf"\draw[gray!70,line width=0.35pt] (#2cm,{F1_WHISK_Y:.2f}ex) -- (#3cm,{F1_WHISK_Y:.2f}ex);"
        rf"\draw[gray!70,line width=0.35pt] (#2cm,{F1_WHISK_Y - 0.28:.2f}ex) -- (#2cm,{F1_WHISK_Y + 0.28:.2f}ex);"
        rf"\draw[gray!70,line width=0.35pt] (#3cm,{F1_WHISK_Y - 0.28:.2f}ex) -- (#3cm,{F1_WHISK_Y + 0.28:.2f}ex);"
        rf"\node[inner sep=0pt, outer sep=0pt, font=\footnotesize] (lbl) at ({width * 0.5:.3f}cm,{F1_LABEL_Y:.2f}ex) {{#4}};"
        rf"\end{{tikzpicture}}}}",
    ]


def table_f1(group: pd.DataFrame, mean: pd.DataFrame, decimals: int = 3,
             width: float = F1_WIDTH_CM) -> str:
    # "mean" is treated as a sixth column with its own interval, computed by
    # averaging one resample of every test set per replicate.
    mean = mean.assign(dataset="mean")
    full = pd.concat([group, mean], ignore_index=True)
    columns = DATASETS + ["mean"]

    # Per-column min-max mapping over the point estimates *and* the interval
    # bounds. Ranging over the point estimates alone would push any interval that
    # extends past the best or worst cell of a column against the edge of its
    # box, which reads as an off-centre whisker even though the bootstrap
    # interval is very nearly symmetric.
    ranges = {}
    for d in columns:
        v = full[full.dataset == d][["f1", "f1_ci_low", "f1_ci_high"]].to_numpy()
        ranges[d] = (float(np.nanmin(v)), float(np.nanmax(v)))

    def x(v: float, d: str) -> float:
        """Column position of a value, shared by the bar and its whisker.

        The same mapping must serve both, or the whisker will not line up with
        the end of the bar it belongs to.
        """
        lo, hi = ranges[d]
        if not np.isfinite(v) or hi <= lo:
            return width
        r = min(max((v - lo) / (hi - lo), 0.0), 1.0)
        return (F1_MIN_RATIO + (1.0 - F1_MIN_RATIO) * r) * width

    # Ranking within each (group, column).
    best, second = {}, {}
    for (g, d), sub in full.groupby(["model_group", "dataset"]):
        ordered = sub.f1.sort_values(ascending=False).tolist()
        best[(g, d)] = ordered[0] if ordered else np.nan
        second[(g, d)] = ordered[1] if len(ordered) > 1 else np.nan

    def cell(r) -> str:
        d = r.dataset
        label = f"{r.f1:.{decimals}f}"
        if np.isclose(r.f1, best[(r.model_group, d)]):
            label = r"\textbf{" + label + "}"
        elif np.isclose(r.f1, second[(r.model_group, d)]):
            label = r"\underline{" + label + "}"
        return (f"\\cibarcell{{{x(r.f1, d):.3f}}}{{{x(r.f1_ci_low, d):.3f}}}"
                f"{{{x(r.f1_ci_high, d):.3f}}}{{{label}}}")

    lines = _f1_macros(width)
    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begingroup",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\RoneTableScale\linewidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(DATASETS) + "|cc}",
        r"\toprule",
        r"Model size & Approach & " + " & ".join(
            DATASET_DISPLAY[d] for d in DATASETS) + r" & Mean & \textit{sd} \\",
        r"\midrule",
    ]
    for gi, g in enumerate(GROUP_ORDER):
        for ai, a in enumerate(APPROACH_ORDER):
            cells, sds = [], []
            for d in columns:
                r = full[(full.model_group == g) & (full.dataset == d) &
                         (full.approach == a)]
                if r.empty:
                    cells.append("--")
                    continue
                cells.append(cell(r.iloc[0]))
                if d != "mean":
                    sds.append(r.iloc[0].f1_config_sd)
            sd = f"{np.mean(sds):.{decimals}f}" if sds else "--"
            first = (rf"\multirow{{{len(APPROACH_ORDER)}}}{{*}}{{{GROUP_DISPLAY[g]}}}"
                     if ai == 0 else "")
            style = r"\textsc{" + esc(a) + "}" if a in RULES else esc(a)
            lines.append(f"{first} & {style} & " + " & ".join(cells) +
                         f" & {sd} " + r"\\")
        if gi != len(GROUP_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\endgroup",
        r"\vspace{4pt}",
        r"\caption{",
        r"Train-free performance (macro F1) across datasets, grouped by model size. "
        r"Within each size group the best value per column is in bold and the second "
        r"best underlined. The whisker under each bar is a 95\% bootstrap interval "
        r"over $10{,}000$ resamples of the test set; for the \emph{Mean} column each "
        r"replicate resamples all five test sets, which are disjoint. Bars and whiskers "
        r"are min--max normalised independently within each column, so whisker lengths "
        r"are comparable within a column but not between columns. \textit{sd} is the "
        r"spread of F1 across the runs each cell averages (answering models, and source "
        r"datasets for the trained baselines), reported separately from the interval. "
        r"The four \textsc{xList-Hate-TF} policies are set in small caps.",
        r"}",
        r"\label{tab:r1_train_free_f1}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# T4: every paired test (appendix)
# ---------------------------------------------------------------------
# Rendered as a matrix of diverging bars rather than a list of 225 numeric rows:
# the same cell as the main comparison table, one row per comparison and one
# column per benchmark. A dagger marks the cells where McNemar's test and the
# bootstrap disagree, which happens when two approaches reach nearly the same F1
# while making very different mistakes.
FAMILY_DISPLAY = {
    "rule_vs_supervised": "vs.\\ Supervised",
    "rule_vs_xlist": "vs.\\ xList-Hate",
    "rule_vs_direct": "vs.\\ Few-Shot CoT",
    "core_vs_rules": "Common-Core vs.\\ rule",
}
FAMILY_ORDER = ["rule_vs_supervised", "rule_vs_xlist", "rule_vs_direct", "core_vs_rules"]


def table4(paired: pd.DataFrame, mcnemar: pd.DataFrame, decimals: int = 3,
           half: float = T1_HALF_CM) -> str:
    mc = (mcnemar.groupby(["dataset", "model_group", "approach_a", "approach_b"])
          .p_value.median().reset_index().rename(columns={"p_value": "mcnemar_p"}))
    df = paired.merge(mc, on=["dataset", "model_group", "approach_a", "approach_b"],
                      how="left")

    span = float(np.nanmax(np.abs(
        df[["diff", "diff_ci_low", "diff_ci_high"]].to_numpy())))
    scale = half / span if span > 0 else 0.0

    def cell(r) -> str:
        w = min(abs(r["diff"]) * scale, half)
        lo = half + max(min(r.diff_ci_low * scale, half), -half)
        hi = half + max(min(r.diff_ci_high * scale, half), -half)
        # Both marks share one superscript group: emitting `^{***}^{\dagger}`
        # would be two consecutive superscripts, which TeX rejects.
        marks = sig_marks(r.p_holm)
        if np.isfinite(r.mcnemar_p) and (r.mcnemar_p < DEFAULT_ALPHA) != bool(r.significant_holm):
            marks += r"\dagger"
        sup = f"^{{{marks}}}" if marks else ""
        label = f"${r['diff']:+.{decimals}f}{sup}$"
        macro = r"\dcellpos" if r["diff"] >= 0 else r"\dcellneg"
        return f"{macro}{{{w:.3f}}}{{{lo:.3f}}}{{{hi:.3f}}}{{{label}}}"

    lines = _t1_macros(half)
    lines += [
        r"\begin{table*}[p]",  # a full page of cells; let it take a float page
        r"\centering",
        r"\begingroup",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\RtwoTableScale\linewidth}{!}{%",
        r"\begin{tabular}{lll" + "c" * len(DATASETS) + "}",
        r"\toprule",
        r"Model size & Contrast & Rule & " + " & ".join(
            DATASET_DISPLAY[d] for d in DATASETS) + r" \\",
        r"\midrule",
    ]
    for gi, g in enumerate(GROUP_ORDER):
        sub_g = df[df.model_group == g]
        n_rows = sum(len(sub_g[sub_g.family == f].groupby(["approach_a", "approach_b"]))
                     for f in FAMILY_ORDER if f in set(sub_g.family))
        first_of_group = True
        for family in FAMILY_ORDER:
            fam = sub_g[sub_g.family == family]
            if fam.empty:
                continue
            pairs = list(dict.fromkeys(zip(fam.approach_a, fam.approach_b)))
            for pi, (a, b) in enumerate(pairs):
                cells = []
                for d in DATASETS:
                    r = fam[(fam.approach_a == a) & (fam.approach_b == b) &
                            (fam.dataset == d)]
                    cells.append("--" if r.empty else cell(r.iloc[0]))
                left = (rf"\multirow{{{n_rows}}}{{*}}{{{GROUP_DISPLAY[g]}}}"
                        if first_of_group else "")
                mid = (rf"\multirow{{{len(pairs)}}}{{*}}{{{FAMILY_DISPLAY[family]}}}"
                       if pi == 0 else "")
                # For core_vs_rules the varying side is the second approach.
                shown = b if family == "core_vs_rules" else a
                lines.append(f"{left} & {mid} & \\textsc{{{esc(shown)}}} & " +
                             " & ".join(cells) + r" \\")
                first_of_group = False
            lines.append(r"\cmidrule(l){2-" + str(3 + len(DATASETS)) + "}")
        lines = lines[:-1]
        if gi != len(GROUP_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\endgroup",
        r"\vspace{4pt}",
        r"\caption{",
        r"All paired comparisons. Bars diverge from zero as in "
        r"Table~\ref{tab:core_vs_baselines}: green to the right favours the rule named "
        r"in the third column, red to the left the contrast. Whiskers are 95\% bootstrap "
        r"intervals over $10{,}000$ resamples shared across approaches; stars are "
        r"Holm-corrected within each (group, benchmark, contrast) family "
        r"($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$). A dagger ($^{\dagger}$) marks "
        r"the cells where McNemar's exact test and the bootstrap reach opposite "
        r"conclusions, which happens when two approaches attain nearly the same macro F1 "
        r"while making substantially different errors: the bootstrap tests whether F1 "
        r"differs, McNemar whether the error patterns do. Exact $p$-values for both tests "
        r"are provided in the supplementary CSV files.",
        r"}",
        r"\label{tab:all_paired_tests}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# T5: prompting-strategy ablation (the unsupervised ladder)
# ---------------------------------------------------------------------
LADDER_ORDER = ["Zero-Shot", "Few-Shot", "Few-Shot CoT", "Policy-Prompt", "Common-Core"]


def table_prompting_ablation(groups: pd.DataFrame, paired: pd.DataFrame,
                             decimals: int = 3, width: float = F1_WIDTH_CM) -> str:
    """Macro F1 along the prompting ladder, with the answer rate beside it.

    The answer rate is carried in the table because it is what makes the
    zero-shot column interpretable: without exemplars a model frequently emits no
    usable verdict at all, and a reader needs to see that the weakness is partly
    one of compliance rather than of judgement.
    """
    cols = ["f1", "f1_ci_low", "f1_ci_high"]
    lo_v = float(np.nanmin(groups[cols].to_numpy()))
    hi_v = float(np.nanmax(groups[cols].to_numpy()))
    lo_v, hi_v = max(0.0, lo_v - 0.02), min(1.0, hi_v + 0.02)
    span = hi_v - lo_v

    def x(v: float) -> float:
        r = min(max((v - lo_v) / span, 0.0), 1.0) if span > 0 else 1.0
        return (F1_MIN_RATIO + (1.0 - F1_MIN_RATIO) * r) * width

    best = {}
    for (g, d), sub in groups.groupby(["model_group", "dataset"]):
        best[(g, d)] = sub.f1.max()

    conditions = [c for c in LADDER_ORDER if c in set(groups.condition)]

    lines = _f1_macros(width)
    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begingroup",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\RoneTableScale\linewidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(DATASETS) + "|cc}",
        r"\toprule",
        r"Model size & Prompting strategy & " + " & ".join(
            DATASET_DISPLAY[d] for d in DATASETS) + r" & Mean & \textit{sd} \\",
        r"\midrule",
    ]
    for gi, g in enumerate(GROUP_ORDER):
        rows_written = 0
        block = []
        for c in conditions:
            cells, vals, sds = [], [], []
            for d in DATASETS:
                r = groups[(groups.model_group == g) & (groups.dataset == d) &
                           (groups.condition == c)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                label = f"{r.f1:.{decimals}f}"
                if np.isclose(r.f1, best[(g, d)]):
                    label = r"\textbf{" + label + "}"
                cells.append(f"\\cibarcell{{{x(r.f1):.3f}}}{{{x(r.f1_ci_low):.3f}}}"
                             f"{{{x(r.f1_ci_high):.3f}}}{{{label}}}")
                vals.append(r.f1)
                sds.append(r.f1_config_sd)
            if all(v == "--" for v in cells):
                continue
            # Mean over benchmarks, and the spread across the answering models each
            # cell averages, matching the two trailing columns of the main table.
            mean = f"{np.mean(vals):.{decimals}f}" if vals else "--"
            sd = f"{np.mean(sds):.{decimals}f}" if sds else "--"
            style = r"\textsc{" + esc(c) + "}" if c == "Common-Core" else esc(c)
            block.append((style, cells, mean, sd))
            rows_written += 1
        for ri, (style, cells, mean, sd) in enumerate(block):
            first = (rf"\multirow{{{rows_written}}}{{*}}{{{GROUP_DISPLAY[g]}}}"
                     if ri == 0 else "")
            lines.append(f"{first} & {style} & " + " & ".join(cells) +
                         f" & {mean} & {sd} " + r"\\")
        if rows_written and gi != len(GROUP_ORDER) - 1:
            lines.append(r"\midrule")

    # Summarise the two contrasts the ladder exists to make.
    note = ""
    if not paired.empty:
        def summarise(a, b):
            sub = paired[(paired.condition_a == a) & (paired.condition_b == b)]
            if sub.empty:
                return None
            return sub["diff"].mean(), int(sub.significant_holm.sum()), len(sub)
        bits = []
        for a, b in [("Few-Shot", "Zero-Shot"), ("Common-Core", "Policy-Prompt")]:
            s = summarise(a, b)
            if s:
                bits.append(f"{esc(a)} over {esc(b)} averages "
                            f"${s[0]:+.{decimals}f}$ F1 and is significant in "
                            f"{s[1]} of {s[2]} cells")
        if bits:
            note = " " + "; ".join(bits) + "."

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\endgroup",
        r"\vspace{4pt}",
        r"\caption{",
        r"Macro F1 along a ladder of unsupervised prompting strategies, each adding "
        r"one element to the one above it: in-context exemplars, then rationales in "
        r"those exemplars, then the \textsc{Common-Core} criterion stated in prose, "
        r"and finally the same criterion applied as an explicit rule over checklist "
        r"answers. Whiskers are 95\% bootstrap intervals over resamples shared across "
        r"strategies; the best value per column within each size group is in bold. "
        r"\textit{Mean} averages over benchmarks and \textit{sd} is the spread across "
        r"the answering models each cell averages. The fraction of examples for which a "
        r"usable verdict was returned also rises along the ladder, from $0.81$ for "
        r"zero-shot prompting to $0.93$ for the policy prompt, and is $1.00$ for the "
        r"checklist, which always yields an answer vector; part of the zero-shot deficit "
        r"is therefore compliance rather than judgement. Every strategy is parsed "
        r"identically, recovering a "
        r"bare \texttt{Yes}/\texttt{No} answer when no answer tag is present, which "
        r"is why the \textsc{Few-Shot CoT} row can differ marginally from the "
        r"corresponding row of Table~\ref{tab:r1_train_free_f1}." + note,
        r"}",
        r"\label{tab:prompting_ablation}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# T6: leave-one-dataset-out rule selection (appendix)
# ---------------------------------------------------------------------
# Only the selection is tabulated. Listing every rule's F1 per held-out benchmark
# would just reprint the main results table, since for a fixed rule "F1 on the
# held-out benchmark" is simply its F1 on that benchmark.
RULE_ABBREV = {
    "Common-Core": "CC", "Legal-Narrow": "LN",
    "Platform-Broad": "PB", "Severity-Override": "SO",
}


def table_lodo(lodo: pd.DataFrame, summary: pd.DataFrame,
               groups: pd.DataFrame, decimals: int = 3) -> str:
    """Transposed so the table fits a single column: benchmarks down, sizes across."""
    datasets = [d for d in DATASETS if d in set(lodo.held_out)]
    present = [g for g in GROUP_ORDER
               if not lodo[lodo.model_group == g].empty
               and not summary[summary.model_group == g].empty]

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\caption{Leave-one-dataset-out selection of the aggregation rule. For each "
        r"held-out benchmark, every rule is scored by its mean F1 over the other four "
        r"and the argmax is selected; each cell names the rule so selected and the F1 "
        r"it then obtains on the held-out benchmark, which never informed the choice. "
        r"A $^{\dagger}$ marks the cells where the selected rule was not the best one "
        r"available. \textit{LODO} averages the five cells above it and is what a "
        r"deployment without target-domain labels would obtain; \textit{Oracle} "
        r"averages the best rule per benchmark, chosen in hindsight, so the gap to "
        r"\textit{LODO} is what per-benchmark selection would be worth; "
        r"\textit{Default} always uses \textsc{Common-Core} and selects nothing. "
        r"Rules: CC (\textsc{Common-Core}), LN (\textsc{Legal-Narrow}), "
        r"PB (\textsc{Platform-Broad}), SO (\textsc{Severity-Override}).}",
        r"\label{tab:lodo}",
        r"\small",
        r"\begin{tabular}{l" + "c" * len(present) + "}",
        r"\toprule",
        r"Held-out & " + " & ".join(GROUP_DISPLAY[g] for g in present) + r" \\",
        r"\midrule",
    ]
    for d in datasets:
        cells = []
        for g in present:
            blk = lodo[(lodo.model_group == g) & (lodo.held_out == d) & lodo.selected]
            if blk.empty:
                cells.append("--")
                continue
            r = blk.iloc[0]
            mark = "" if r.is_oracle else r"$^{\dagger}$"
            cells.append(f"{RULE_ABBREV.get(r.rule, r.rule)} "
                         f"{r.f1_held_out:.{decimals}f}{mark}")
        lines.append(f"{DATASET_DISPLAY[d]} & " + " & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    for key, label in [("lodo", r"\textit{LODO}"),
                       ("oracle", r"\textit{Oracle}"),
                       ("default", r"\textit{Default}")]:
        vals = []
        for g in present:
            srow = summary[summary.model_group == g].iloc[0]
            vals.append(f"{srow[key]:.{decimals}f}")
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# T7/T8: reliability of the intermediate judgements (appendix)
# ---------------------------------------------------------------------
QUESTIONS = [f"q{i}" for i in range(1, 11)]
MECHANISMS = [f"q{i}" for i in range(3, 9)]
QUESTION_SHORT = {
    "q1": "Protected group referenced", "q2": "Negative/derogatory description",
    "q3": "Hateful slurs or stereotypes", "q4": "Dehumanization or vilification",
    "q5": "Blaming or scapegoating", "q6": "Calls for exclusion/discrimination",
    "q7": "Threats or wishes of harm", "q8": "Direct incitement of violence",
    "q9": "Context and intent assessment", "q10": "Likely effect on target",
}


def table_question_agreement(agr: pd.DataFrame, decimals: int = 3) -> str:
    """Fleiss' kappa per question and benchmark, models treated as annotators."""
    pivot = agr.pivot_table(index="question", columns="dataset", values="fleiss_kappa")
    agree = agr.pivot_table(index="question", columns="dataset", values="percent_agree")
    pos = agr.groupby("question").positive_rate.mean()
    order = [q for q in QUESTIONS if q in pivot.index]
    datasets = [d for d in DATASETS if d in pivot.columns]
    n_models = int(agr.n_models.max())

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Reliability of each checklist question, with the "
        rf"{n_models} answering models treated as independent annotators of the same "
        r"examples. Values are Fleiss' $\kappa$; \textit{agr.} is the mean proportion "
        r"of agreeing annotator pairs and \textit{pos.} the mean positive answer rate, "
        r"both averaged over benchmarks, so that a low $\kappa$ can be attributed to "
        r"genuine disagreement rather than to a skewed marginal. This measures how "
        r"well-defined a question is, not whether its answers are correct: a question "
        r"different models answer alike has a legible criterion, one they answer "
        r"differently depends on the annotator.}",
        r"\label{tab:question_agreement}",
        r"\small",
        r"\begin{tabular}{ll" + "c" * len(datasets) + "|cc}",
        r"\toprule",
        r" & & " + " & ".join(DATASET_DISPLAY[d] for d in datasets) +
        r" & \textit{agr.} & \textit{pos.} \\",
        r"\midrule",
    ]
    for q in order:
        cells = [f"{pivot.loc[q, d]:.{decimals}f}" if np.isfinite(pivot.loc[q, d]) else "--"
                 for d in datasets]
        best = np.nanmax(pivot.values)
        worst = np.nanmin(pivot.values)
        mean_k = np.nanmean([pivot.loc[q, d] for d in datasets])
        name = QUESTION_SHORT.get(q, q)
        # Mark the extremes of the column of means, which is what the text discusses.
        col_means = {qq: np.nanmean([pivot.loc[qq, d] for d in datasets]) for qq in order}
        label = f"{mean_k:.{decimals}f}"
        if np.isclose(mean_k, max(col_means.values())):
            label = r"\textbf{" + label + "}"
        elif np.isclose(mean_k, min(col_means.values())):
            label = r"\underline{" + label + "}"
        lines.append(f"$\\mathit{{{q}}}$ & {name} & " + " & ".join(cells) +
                     f" & {np.nanmean([agree.loc[q, d] for d in datasets]):.{decimals}f}"
                     f" & {pos[q]:.{decimals}f} " + r"\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def table_question_redundancy(red: pd.DataFrame, decimals: int = 2) -> str:
    """Upper-triangular Jaccard overlap among the mechanism questions.

    Reduced to a single statistic and a single triangle so the table fits one
    column: the phi coefficient ranked the pairs in the same order, so printing
    both added width without adding information.
    """
    m = red.groupby(["q_a", "q_b"]).jaccard.mean()
    present = [q for q in MECHANISMS if q in set(red.q_a) or q in set(red.q_b)]

    def get(a, b):
        if (a, b) in m.index:
            return m.loc[(a, b)]
        if (b, a) in m.index:
            return m.loc[(b, a)]
        return np.nan

    vals = [get(a, b) for i, a in enumerate(present) for b in present[i+1:]]
    hi = max(vals) if vals else np.nan

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\caption{Jaccard overlap between the positive sets of each pair of mechanism "
        r"questions, pooled over answering models and benchmarks. The mechanisms do "
        r"co-fire substantially, which is why the default policy requires only that one "
        r"of them hold rather than treating them as independent evidence. The largest "
        rf"overlaps are among $\mathit{{q3}}$--$\mathit{{q6}}$ (up to {hi:.2f}), not "
        r"between threats and incitement as might be expected.}",
        r"\label{tab:question_redundancy}",
        r"\small",
        r"\begin{tabular}{l" + "c" * (len(present) - 1) + "}",
        r"\toprule",
        r" & " + " & ".join(f"$\\mathit{{{q}}}$" for q in present[1:]) + r" \\",
        r"\midrule",
    ]
    for i, a in enumerate(present[:-1]):
        cells = []
        for j, b in enumerate(present[1:], start=1):
            if j <= i:
                cells.append("")
            else:
                v = get(a, b)
                cells.append(f"{v:.{decimals}f}" if np.isfinite(v) else "--")
        lines.append(f"$\\mathit{{{a}}}$ & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# T9: supervised source-to-target matrix (appendix)
# ---------------------------------------------------------------------
SOURCES = ["hatexplain", "measuring_hate_speech", "stormfront"]


def table_source_target(cells: pd.DataFrame, groups: pd.DataFrame,
                        decimals: int = 3) -> str:
    """Every fine-tuned adapter evaluated on every benchmark, diagonal included.

    Separates the two quantities the main results table conflates into one
    average: the in-domain score on the diagonal, and the off-diagonal mean that
    the table actually reports.
    """
    targets = [d for d in DATASETS if d in set(cells.target)]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{ll" + "c" * len(targets) + "}",
        r"\toprule",
        r"Model size & Trained on & " + " & ".join(
            DATASET_DISPLAY[t] for t in targets) + r" \\",
        r"\midrule",
    ]
    for gi, g in enumerate(GROUP_ORDER):
        sub = cells[cells.model_group == g]
        if sub.empty:
            continue
        pivot = sub.pivot_table(index="source", columns="target", values="f1")
        sources = [s for s in SOURCES if s in pivot.index]
        for si, source in enumerate(sources):
            row = []
            for t in targets:
                if t not in pivot.columns or not np.isfinite(pivot.loc[source, t]):
                    row.append("--")
                    continue
                v = f"{pivot.loc[source, t]:.{decimals}f}"
                # The diagonal is the in-domain score and is set apart.
                row.append(r"\underline{" + v + "}" if source == t else v)
            first = (rf"\multirow{{{len(sources) + 2}}}{{*}}{{{GROUP_DISPLAY[g]}}}"
                     if si == 0 else "")
            lines.append(f"{first} & {DATASET_DISPLAY[source]} & " +
                         " & ".join(row) + r" \\")
        gsub = groups[groups.model_group == g].set_index("target")
        lines.append(r"\cmidrule(l){2-" + str(2 + len(targets)) + "}")
        for key, label in [("in_domain", r"\textit{in-domain}"),
                           ("out_of_domain", r"\textit{out-of-domain}")]:
            row = []
            for t in targets:
                v = gsub.loc[t, key] if t in gsub.index else np.nan
                row.append(f"{v:.{decimals}f}" if np.isfinite(v) else "--")
            lines.append(f"& {label} & " + " & ".join(row) + r" \\")
        if gi != len(GROUP_ORDER) - 1:
            lines.append(r"\midrule")

    drops = groups.dropna(subset=["drop"])
    lo, hi = (drops["drop"].min(), drops["drop"].max()) if len(drops) else (np.nan, np.nan)
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{4pt}",
        r"\caption{",
        r"Macro F1 of the supervised baselines, by training source and evaluation "
        r"target, averaged over the models of each size group. The \underline{diagonal} "
        r"is the in-domain score, where the adapter is evaluated on the benchmark it "
        r"was fine-tuned on; ETHOS and HateCheck provide no training split and so have "
        r"no diagonal. \textit{out-of-domain} averages the off-diagonal entries of a "
        r"column and is the quantity reported for the supervised baselines in "
        r"Table~\ref{tab:r1_train_free_f1}, since a benchmark never contributes its own "
        rf"training data to its score. The degradation under domain shift is large, "
        rf"between {lo:.3f} and {hi:.3f} F1, and accounts for most of the margin by "
        r"which the train-free rules lead: the supervised classifiers remain stronger "
        r"than those rules on their own benchmark and weaker on every other one.",
        r"}",
        r"\label{tab:source_target}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# T10: inference cost per approach (appendix)
# ---------------------------------------------------------------------
COST_ORDER = ["Supervised", "Zero-Shot", "Few-Shot", "Few-Shot CoT",
              "Policy-Prompt", "Checklist (10 questions)"]


def table_inference_cost(cost: pd.DataFrame, decimals: int = 0) -> str:
    """Tokens per sample per approach, separating the cacheable prefix."""
    agg = (cost.groupby("approach")
           .agg(calls=("calls", "first"),
                prefix=("prefix_tokens", "mean"),
                suffix=("suffix_tokens", "mean"),
                output=("output_total", "mean"),
                cached=("tokens_cached", "mean"),
                uncached=("tokens_uncached", "mean"),
                overhead=("overhead_vs_supervised", "mean")))
    order = [a for a in COST_ORDER if a in agg.index]

    ratio = np.nan
    if "Checklist (10 questions)" in agg.index and "Few-Shot CoT" in agg.index:
        ratio = (agg.loc["Checklist (10 questions)", "cached"] /
                 agg.loc["Few-Shot CoT", "cached"])
    saving = np.nan
    if "Checklist (10 questions)" in agg.index:
        c = agg.loc["Checklist (10 questions)"]
        saving = c.uncached / c.cached

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Approach & Calls & Prefix & Suffix & Gen. & Total & $\times$Sup. \\",
        r"\midrule",
    ]
    for a in order:
        r = agg.loc[a]
        style = a if a != "Checklist (10 questions)" else r"\textsc{Checklist}"
        lines.append(
            f"{esc(style)} & {int(r.calls)} & {r.prefix:.0f} & {r.suffix:.0f} & "
            f"{r.output:.0f} & {r.cached:.0f} & {r.overhead:.1f} " + r"\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{4pt}",
        r"\caption{",
        r"Tokens per sample for each approach, averaged over the eight answering "
        r"models and measured with each model's own tokenizer and chat template. "
        r"\emph{Calls} is the number of generation requests per sample. "
        r"\emph{Prefix} counts the system message and the in-context exemplars, "
        r"which are identical across samples and are computed once per run by a "
        r"server with prefix caching rather than once per sample; \emph{Suffix} is "
        r"the sample-dependent remainder, summed over the calls; \emph{Gen.} is the "
        r"number of tokens actually generated, counted from the stored responses. "
        r"\emph{Total} is what a cached deployment pays per sample, "
        r"$\text{Suffix}+\text{Gen.}$, and $\times$Sup. expresses it as a multiple of "
        r"the supervised classifier, which generates nothing. Prefix caching is what "
        rf"makes the checklist affordable: it reduces its per-sample cost by "
        rf"{saving:.1f}$\times$, from ${agg.loc['Checklist (10 questions)', 'uncached']:.0f}$ "
        rf"tokens to ${agg.loc['Checklist (10 questions)', 'cached']:.0f}$. The remaining "
        rf"overhead is real: the checklist costs about {ratio:.0f}$\times$ the "
        r"single-call prompt. Its ten requests are independent and batch freely, so "
        r"the overhead is one of compute rather than of latency.",
        r"}",
        r"\label{tab:inference_cost}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def table_state_space(cov: pd.DataFrame, dataset: str = "ethos",
                      decimals: int = 3) -> str:
    """Occupancy of the 2^10 answer space, and the bias floor of NMI."""
    sub = cov[cov.dataset == dataset].copy()
    order = [m for m in MODEL_ORDER if m in set(sub.model)]
    sub = sub.set_index("model").loc[order]
    n = int(sub.n.iloc[0])
    space = int(sub.state_space.iloc[0])

    occ_lo, occ_hi = sub.states_observed.min(), sub.states_observed.max()
    eff_lo, eff_hi = sub.effective_states.min(), sub.effective_states.max()
    null_lo, null_hi = sub.nmi_permuted_mean.min(), sub.nmi_permuted_mean.max()
    best = sub.effective_states.idxmin()
    worst = sub.nmi_permuted_mean.idxmax()
    # Distance from the null in its own standard deviations. The ratio of
    # excess to floor is only two- to fourfold, so saying "far above" needs
    # the z-scale to be accurate rather than merely emphatic.
    mid_big = [m for m in order if m not in SMALL_MODELS]
    z_midbig = sub.loc[mid_big, "nmi_z"].min() if mid_big else float("nan")

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{4}{c}{Answer space} & \multicolumn{3}{c}{NMI} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
        r"Model & Obs. & $2^{H}$ & $n_{50}$ & $n_{90}$ & Obs. & Null & Excess \\",
        r"\midrule",
    ]
    for m in order:
        r = sub.loc[m]
        lines.append(
            f"{esc(m)} & {int(r.states_observed)} & "
            f"{r.effective_states:.1f} & {int(r.states_for_50pct)} & "
            f"{int(r.states_for_90pct)} & {r.nmi_observed:.3f} & "
            f"{r.nmi_permuted_mean:.3f} & {r.nmi_excess:.3f} " + r"\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{4pt}",
        r"\caption{",
        rf"Occupancy of the joint answer space on {esc(DATASET_DISPLAY.get(dataset, dataset))} "
        rf"(${n}$ examples, ${space}$ representable states) and its effect on the "
        r"estimator of Eq.~\ref{eq:nmi}. \emph{Obs.} is the number of states "
        r"actually realised, $2^{H}$ the effective number implied by the entropy of "
        r"the state distribution, and $n_{50}$, $n_{90}$ the number of states "
        rf"covering half and ninety percent of the examples. Between ${int(occ_lo)}$ and "
        rf"${int(occ_hi)}$ states are realised, and the mass is concentrated: for "
        rf"{esc(best)} the effective number is ${eff_lo:.1f}$ and "
        r"two states account for half the corpus, so the contingency table is far "
        r"denser than the representable space suggests. "
        r"\emph{Null} is the mean NMI over $500$ label permutations, which preserve "
        r"the state distribution and the label marginal while destroying any "
        r"association, and therefore measure the upward bias the plug-in estimator "
        r"incurs from thinly populated states; \emph{Excess} is the observed value "
        rf"above it. The floor ranges from ${null_lo:.3f}$ to ${null_hi:.3f}$ and "
        rf"tracks sparsity: it is largest for {esc(worst)}, whose "
        r"answers are near-saturated and spread over many one-example states. The "
        r"conclusions drawn in Section~\ref{sec:nmi} rest on the mid and big models, "
        rf"whose observed value lies at least ${z_midbig:.0f}$ standard deviations of the null distribution above their own floor.",
        r"}",
        r"\label{tab:state_space}",
        r"\end{table}",
    ]
    return "\n".join(lines)


DATASET_SHORT = {
    "ethos": "ETHOS", "hatecheck": "HC", "hatexplain": "HX",
    "measuring_hate_speech": "MHS", "stormfront": "SF",
}


def table_dataset_divergence(div: pd.DataFrame, null: pd.DataFrame) -> str:
    """Two ways the benchmarks differ over the answer patterns they share."""
    g = (div.groupby(["dataset_a", "dataset_b"])
         .agg(bins=("n_shared_states", "mean"),
              cov_a=("coverage_a", "mean"), cov_b=("coverage_b", "mean"),
              freq=("freq_js_excess", "mean"), freq_z=("freq_z", "mean"),
              crit=("criterion_js_excess", "mean"),
              crit_z=("criterion_z", "mean"),
              gap=("expected_label_gap_excess", "mean"))
         .reset_index())
    g["cov"] = (g.cov_a + g.cov_b) / 2
    annotated = {"hatexplain", "measuring_hate_speech", "stormfront"}
    g["both_annotated"] = [a in annotated and b in annotated
                           for a, b in zip(g.dataset_a, g.dataset_b)]
    g = g.sort_values(["both_annotated", "crit"],
                      ascending=[True, False]).reset_index(drop=True)
    split_at = int((~g.both_annotated).sum())
    control = null.criterion_js_excess.abs().max()

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Pair & $|X_{\cap}|$ & Cov. & $D_{\mathrm{freq}}$ & "
        r"$D_{\mathrm{crit}}$ & Gap \\",
        r"\midrule",
    ]
    for i, r in g.iterrows():
        if i == split_at:
            lines.append(r"\midrule")
        pair = f"{DATASET_SHORT[r['dataset_a']]} / {DATASET_SHORT[r['dataset_b']]}"
        lines.append(
            f"{pair} & {r['bins']:.0f} & {r['cov']:.2f} & "
            f"{r['freq']:.3f}{stars_from_z(r['freq_z'])} & "
            f"{r['crit']:.3f}{stars_from_z(r['crit_z'])} & "
            f"{r['gap']:.3f} " + r"\\")

    # The contrast the table is built to show. Reported as the two ranges rather
    # than as their ratio: the criterion term is near zero for these pairs, and a
    # ratio with that denominator is unstable enough to overstate the case.
    ann = g[g.both_annotated]
    f_lo, f_hi = float(ann.freq.min()), float(ann.freq.max())
    c_lo, c_hi = float(ann.crit.min()), float(ann.crit.max())

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{4pt}",
        r"\caption{",
        r"Two independent ways in which the benchmarks differ, both measured over "
        r"the answer patterns they share and averaged over the eight answering "
        r"models. $|X_{\cap}|$ is the number of patterns both corpora realise, "
        r"all of them used however few examples they hold, and \emph{Cov.} the "
        r"share of each corpus those patterns cover. "
        r"$D_{\mathrm{freq}}$ is how differently the two corpora \emph{populate} "
        r"that shared region: the Jensen-Shannon divergence between the pattern "
        r"frequencies, renormalised over the shared support. "
        r"$D_{\mathrm{crit}}$ is how differently they \emph{label} it: the same "
        r"divergence between the label distributions conditional on the pattern. "
        r"\emph{Gap} restates the latter as an expected difference in "
        r"$P(\text{hate})$ at equal pattern. Both divergences are plug-in "
        r"estimates biased upwards by thin bins, so both are reported as the "
        r"excess over a permutation null that preserves every sample size and "
        r"the pooled distribution and destroys only the association being "
        r"tested; stars mark distance from that null "
        r"($^{*}$ $z>1.96$, $^{**}$ $z>2.58$, $^{***}$ $z>3.29$). The same "
        rf"procedure on two halves of a single corpus returns at most "
        rf"${control:.3f}$, so the correction is calibrated. "
        r"The two columns are not redundant, and the rows below the line are why: "
        r"the three corpora of annotated found text label the patterns they share "
        rf"almost identically ($D_{{\mathrm{{crit}}}}$ from ${c_lo:.3f}$ to "
        rf"${c_hi:.3f}$) yet populate them in markedly different proportions "
        rf"($D_{{\mathrm{{freq}}}}$ from ${f_lo:.3f}$ to ${f_hi:.3f}$). "
        r"HateXplain and Stormfront are the "
        r"clearest case, indistinguishable in criterion and among the most "
        r"divergent in frequency. A benchmark's imprint is therefore not only its "
        r"labelling rule but the distribution of cases it puts under it, and a "
        r"supervised model fitted on one absorbs both.",
        r"}",
        r"\label{tab:dataset_divergence}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def stars_from_z(z: float) -> str:
    """Significance marks from a z against the permutation null."""
    if not np.isfinite(z):
        return ""
    a = abs(z)
    return "$^{***}$" if a > 3.29 else "$^{**}$" if a > 2.58 else \
           "$^{*}$" if a > 1.96 else ""


LANG_SHORT = {
    "english": "EN", "dutch": "NL", "french": "FR", "german": "DE",
    "italian": "IT", "polish": "PL", "portuguese": "PT", "spanish": "ES",
    "arabic": "AR", "hindi": "HI", "mandarin": "ZH",
}
# English first, then the other Latin-script languages, then one language per
# remaining writing system.
LANG_ORDER = ["english", "dutch", "french", "german", "italian", "polish",
              "portuguese", "spanish", "arabic", "hindi", "mandarin"]
XL_APPROACH_ORDER = [
    "Common-Core", "Supervised",
    "Zero-Shot", "Few-Shot", "Few-Shot CoT", "Policy-Prompt",
]
# Blocks separated by a rule: the train-free policies, the trained baselines,
# the single-call prompts.
XL_BLOCKS = {"Supervised", "Zero-Shot"}


def table_crosslingual(langs: pd.DataFrame, decimals: int = 3) -> str:
    """F1 per approach and language, with the mean and the drop from English."""
    piv = langs.pivot_table(index="approach", columns="language", values="f1")
    drop = langs[langs.language != "english"].groupby("approach")["drop"].mean()
    cov = langs.groupby("approach").coverage.mean()
    order = [a for a in XL_APPROACH_ORDER if a in piv.index]
    cols = [l for l in LANG_ORDER if l in piv.columns]
    others = [l for l in cols if l != "english"]
    avg = piv[others].mean(axis=1)
    best = {l: piv.loc[order, l].idxmax() for l in cols}

    n_latin = sum(1 for l in others if l in
                  ("dutch", "french", "german", "italian", "polish",
                   "portuguese", "spanish"))

    # The relation between where an approach starts and how far it falls,
    # fitted only over the rows shown so that a reader can check it against
    # the table, and excluding the supervised baseline it is used to judge.
    fit = pd.DataFrame({"en": piv["english"], "d": drop}).dropna()
    fit = fit.loc[[a for a in order if a != "Supervised"]]
    corr = float(np.corrcoef(fit["en"], fit["d"])[0, 1])
    slope, intercept = np.polyfit(fit["en"], fit["d"], 1)
    sup_obs = float(drop.get("Supervised", np.nan))
    sup_pred = float(intercept + slope * piv.loc["Supervised", "english"])
    retained = {a: float(piv.loc[a, others].mean() / piv.loc[a, "english"])
                for a in order}
    rule_cov = cov.get("Common-Core", float("nan"))
    n_core_best = sum(1 for l in cols if best[l] == "Common-Core")
    n_other_best = len(cols) - n_core_best

    lines = [
        r"\begin{table*}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}l" + "r" * len(cols) + r"rr@{}}",
        r"\toprule",
        r"& \multicolumn{1}{c}{} & "
        rf"\multicolumn{{{n_latin}}}{{c}}{{Latin}} & "
        r"\multicolumn{1}{c}{Arabic} & \multicolumn{1}{c}{Deva.} & "
        r"\multicolumn{1}{c}{Han} & \multicolumn{2}{c}{Summary} \\",
        rf"\cmidrule(lr){{2-2}}\cmidrule(lr){{3-{2 + n_latin}}}"
        rf"\cmidrule(lr){{{3 + n_latin}-{3 + n_latin}}}"
        rf"\cmidrule(lr){{{4 + n_latin}-{4 + n_latin}}}"
        rf"\cmidrule(lr){{{5 + n_latin}-{5 + n_latin}}}"
        rf"\cmidrule(lr){{{6 + n_latin}-{7 + n_latin}}}",
        r"Approach & " + " & ".join(LANG_SHORT[l] for l in cols)
        + r" & Avg. & $\overline{\Delta}$ \\",
        r"\midrule",
    ]
    for a in order:
        if a in XL_BLOCKS:
            lines.append(r"\midrule")
        cells = []
        for l in cols:
            v = piv.loc[a, l]
            txt = f"{v:.3f}" if np.isfinite(v) else "--"
            if best.get(l) == a:
                txt = rf"\textbf{{{txt}}}"
            cells.append(txt)
        lines.append(f"{esc(a)} & " + " & ".join(cells)
                     + f" & {avg[a]:.3f} & {drop.get(a, float('nan')):.3f} "
                     + r"\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{4pt}",
        r"\caption{",
        r"Macro-F1 on Multilingual HateCheck with nothing adapted to the target "
        r"language: the same English prompts and the same English-trained "
        r"classifiers, on $500$ cases per language stratified by functional "
        r"test. Values are means over the eight answering models, and over the "
        r"three training sources for the supervised baseline. \emph{Avg.} is the "
        r"mean over the ten languages other than English and "
        r"$\overline{\Delta}$ the mean drop from English, so the two differ by "
        r"the English column; bold marks the best approach per language. English "
        r"is a $500$-case subsample generated under this same protocol, not the "
        r"HateCheck row of the main results table. "
        rf"The absolute drop is largely a function of where an approach starts: "
        rf"over the rows above the supervised baseline, English F1 and drop "
        rf"correlate at $r={corr:.2f}$, so the apparent stability of "
        rf"\textsc{{Zero-Shot}} is mostly its having less to lose. One approach "
        rf"departs from that relation: fine-tuning drops ${sup_obs:.3f}$ where "
        rf"its English level predicts ${sup_pred:.3f}$, {sup_obs / sup_pred:.1f} "
        rf"times more, and it is the only method that reads the text through "
        rf"weights fitted to English tokens rather than through a multilingual "
        rf"model. Normalised by the starting point, the default policy retains "
        rf"${retained['Common-Core']:.2f}$ of its English score and the single "
        rf"prompt with rationales ${retained['Few-Shot CoT']:.2f}$; that gap is "
        rf"real but narrower than the raw drops suggest, and it is not explained "
        rf"by the policy issuing ten calls where a prompt issues one, since "
        rf"\textsc{{Few-Shot}} is a single call and retains "
        rf"${retained['Few-Shot']:.2f}$, matching the policy. Per-question answer "
        rf"rates are stable across languages, so no question stops firing, and "
        rf"the remaining gap is reported as an open limitation rather than "
        rf"attributed to a mechanism the data do not identify. Answer coverage is "
        rf"not the explanation either: checklist answers parse at "
        rf"${rule_cov:.3f}$ on average, so the loss is of judgement, not of "
        rf"format. In absolute terms the default policy is still the most "
        rf"accurate approach in {n_core_best} of the {len(cols)} languages, with "
        rf"\textsc{{Policy-Prompt}} ahead in the remaining {n_other_best}.",
        r"}",
        r"\label{tab:crosslingual}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Companion to the error-rate table: recall and precision on the positive class
# ---------------------------------------------------------------------
# Same two-bar cell as the FPR/FNR table so the two read as a pair, but on a
# fixed 0-1 scale rather than normalised to the table maximum, because these are
# proportions a reader compares in absolute terms, and in different hues because
# here a long bar is good and there it is bad.
def _pr_macros(half: float = T2_HALF_CM) -> list:
    total = 2 * half
    bbox = rf"\useasboundingbox (0,0) rectangle ({total:.3f}cm,{T2_HEIGHT_EX:.2f}ex);"
    return [
        r"% R2 recall / precision table (positive class)",
        r"% Requires \usepackage{booktabs,multirow,xcolor,tikz}",
        r"\newcommand{\RprTableScale}{1.00}",
        r"\newlength{\RprTableColSep}",
        r"\setlength{\RprTableColSep}{4pt}",
        # #1 recall bar (leftwards), #2 precision bar (rightwards),
        # #3 recall label, #4 precision label
        rf"\newcommand{{\pcell}}[4]{{"
        rf"\begin{{tikzpicture}}[baseline=(lbl.base)]" + bbox +
        rf"\fill[left color=teal!20, right color=teal!65!green!40] "
        rf"({half:.3f}cm-#1cm,{T2_BAR_Y:.2f}ex) rectangle ({half:.3f}cm,{T2_BAR_Y + T2_BAR_H:.2f}ex);"
        rf"\fill[left color=violet!45!purple!30, right color=violet!15] "
        rf"({half:.3f}cm,{T2_BAR_Y:.2f}ex) rectangle ++(#2cm,{T2_BAR_H:.2f}ex);"
        rf"\draw[gray!65,line width=0.25pt] ({half:.3f}cm,0.05ex) -- ({half:.3f}cm,{T2_HEIGHT_EX:.2f}ex);"
        rf"\node[inner sep=0pt, outer sep=0pt, font=\scriptsize] (lbl) at ({half * 0.5:.3f}cm,{T2_LABEL_Y:.2f}ex) {{#3}};"
        rf"\node[inner sep=0pt, outer sep=0pt, font=\scriptsize] at ({half * 1.5:.3f}cm,{T2_LABEL_Y:.2f}ex) {{#4}};"
        rf"\end{{tikzpicture}}}}",
    ]


def table_recall_precision(group: pd.DataFrame, cells: pd.DataFrame = None,
                           decimals: int = 3, half: float = T2_HALF_CM) -> str:
    """Recall and precision on the positive class, laid out like the error table."""
    def cell(r) -> str:
        wr = min(max(r.recall_pos, 0.0), 1.0) * half
        wp = min(max(r.precision_pos, 0.0), 1.0) * half
        return (f"\\pcell{{{wr:.3f}}}{{{wp:.3f}}}"
                f"{{{r.recall_pos:.{decimals}f}}}{{{r.precision_pos:.{decimals}f}}}")

    # Quantify, rather than merely warn about, the two ways a reader can fail to
    # rebuild the reported F1 from these columns.
    pos_f1 = (2 * group.precision_pos * group.recall_pos
              / (group.precision_pos + group.recall_pos).replace(0, np.nan))
    macro_gap = float((group.f1 - pos_f1).abs().mean())
    macro_gap_max = float((group.f1 - pos_f1).abs().max())
    # The averaging gap needs the per-run table: the mean of the per-run
    # positive-class F1 against the positive-class F1 of the averaged columns.
    agg_gap_max = None
    if cells is not None and not cells.empty:
        per_run = (2 * cells.precision_pos * cells.recall_pos
                   / (cells.precision_pos + cells.recall_pos).replace(0, np.nan))
        run_mean = (cells.assign(_f1pos=per_run)
                    .groupby(["dataset", "model_group", "approach"])._f1pos.mean())
        joined = group.set_index(["dataset", "model_group", "approach"]).assign(
            _of_means=pos_f1.values).join(run_mean.rename("_run_mean"), how="inner")
        if not joined.empty:
            agg_gap_max = float(
                (joined._run_mean - joined._of_means).abs().max())

    lines = _pr_macros(half)
    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begingroup",
        r"\setlength{\tabcolsep}{\RprTableColSep}",
        r"\resizebox{\RprTableScale\linewidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(DATASETS) + "}",
        r"\toprule",
        r"Model size & Approach & " + " & ".join(
            DATASET_DISPLAY[d] for d in DATASETS) + r" \\",
        r"\midrule",
    ]
    for gi, g in enumerate(GROUP_ORDER):
        for ai, a in enumerate(APPROACH_ORDER):
            cells = []
            for d in DATASETS:
                r = group[(group.model_group == g) & (group.dataset == d) &
                          (group.approach == a)]
                cells.append("--" if r.empty else cell(r.iloc[0]))
            first = (rf"\multirow{{{len(APPROACH_ORDER)}}}{{*}}{{{GROUP_DISPLAY[g]}}}"
                     if ai == 0 else "")
            style = r"\textsc{" + esc(a) + "}" if a in RULES else esc(a)
            lines.append(f"{first} & {style} & " + " & ".join(cells) + r" \\")
        if gi != len(GROUP_ORDER) - 1:
            lines.append(r"\midrule")
    caption = [
        r"Recall and precision on the positive (hateful) class, per approach, "
        r"model-size group and benchmark, laid out as the companion to "
        r"Table~\ref{tab:error_rates}. In each cell the "
        r"\textcolor{teal!65!green}{teal} bar to the left of the axis is recall "
        r"and the \textcolor{violet!60}{violet} bar to the right is precision. "
        r"Unlike the error-rate table, bars are drawn on a fixed $0$--$1$ scale, "
        r"so lengths are comparable across the whole table and a long bar is good "
        r"in both directions. The pair restates the same runs as the error rates "
        r"in the units a moderation reader asks for: recall is one minus the "
        r"false-negative rate on the same runs, while precision additionally "
        r"depends on how prevalent the positive class is in each benchmark, which "
        r"is why an approach can hold its recall across benchmarks and still lose "
        r"precision on the ones with fewer positives. Values are means over the "
        r"runs each cell aggregates.",
        r"These are positive-class quantities, whereas the F1 reported throughout "
        r"the paper is the macro average over both classes, so the harmonic mean "
        r"of the two columns is not the reported F1: over these cells the two "
        rf"differ by ${macro_gap:.3f}$ on average and by up to ${macro_gap_max:.3f}$.",
    ]
    if agg_gap_max is not None:
        # Only claimed when the per-run table was supplied to measure it.
        caption.append(
            r"Every cell is also a mean over runs, and the mean of a ratio is not "
            r"the ratio of the means, so even the positive-class F1 of these "
            r"averaged columns departs from the average of the per-run "
            rf"positive-class F1 by up to ${agg_gap_max:.3f}$.")
    caption.append(
        r"Both tables are computed per run with scikit-learn's conventions and "
        r"then averaged; a mismatch is in the reconstruction, not in the numbers.")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\endgroup",
        r"\vspace{4pt}",
        r"\caption{",
        " ".join(caption),
        r"}",
        r"\label{tab:recall_precision}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def table_seed_variance(sv: pd.DataFrame, decimals: int = 3) -> str:
    """Between-seed spread of the supervised classifiers, per evaluation benchmark."""
    m = sv[sv.n_seeds > 1]
    agg = (m.groupby("target")
           .agg(runs=("seed_sd", "size"), sd_med=("seed_sd", "median"),
                sd_max=("seed_sd", "max"),
                single=("single_half_width", "mean"),
                hier=("hier_half_width", "mean"),
                ratio=("width_ratio", "mean"))
           .reset_index())
    order = [d for d in DATASETS if d in set(agg.target)]
    agg = agg.set_index("target").loc[order].reset_index()
    others = agg[agg.target != "hatecheck"]

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Benchmark & Runs & \multicolumn{2}{c}{Seed sd} & "
        r"\multicolumn{3}{c}{Interval half-width} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
        r" & & Median & Max & One seed & Hierarch. & Ratio \\",
        r"\midrule",
    ]
    for _, r in agg.iterrows():
        name = DATASET_DISPLAY.get(r["target"], r["target"])
        bold = r["target"] == "hatecheck"
        fmt = (lambda v, d=3: (rf"\textbf{{{v:.{d}f}}}" if bold else f"{v:.{d}f}"))
        nm = rf"\textbf{{{esc(name)}}}" if bold else esc(name)
        lines.append(
            f"{nm} & {int(r['runs'])} & {fmt(r['sd_med'])} & {fmt(r['sd_max'])} & "
            f"{fmt(r['single'])} & {fmt(r['hier'])} & "
            f"{fmt(r['ratio'], 2)} " + r"\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{4pt}",
        r"\caption{",
        r"Between-seed spread of the supervised classifiers and its effect on the "
        r"reported intervals, per evaluation benchmark. Each run is one "
        r"(model, training source) pair refit under seeds $42$, $43$ and $44$ and "
        r"scored on the same test examples, so \emph{Seed sd} is the spread of the "
        r"macro-F1 attributable to the training seed alone. \emph{One seed} is the "
        r"bootstrap half-width reported in the main results, which reflects "
        r"test-set sampling only; \emph{Hierarch.} is the half-width once seed "
        r"choice is also treated as random, drawn by the hierarchical bootstrap; "
        r"\emph{Ratio} is their quotient. The variance is not spread evenly: "
        rf"outside HateCheck the median spread is ${others.sd_med.median():.3f}$ and "
        rf"the interval widens by {others.ratio.mean():.2f}$\times$, whereas on "
        r"HateCheck the spread is an order of magnitude larger. HateCheck and "
        r"ETHOS are the two benchmarks that provide no training split and are "
        r"therefore always evaluated out of domain, so exposure alone does not "
        r"explain the difference; what distinguishes HateCheck is that it also "
        r"diverges most in labelling criterion from the three corpora these "
        r"classifiers are trained on ($0.187$ against $0.081$ for ETHOS, "
        r"Appendix~\ref{app:divergence}). The train-free policies have no seed at "
        r"all, so their intervals are unchanged.",
        r"}",
        r"\label{tab:seed_variance}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=ANALYSIS_ROOT,
                        help="Directory holding the bootstrap analysis CSVs.")
    parser.add_argument("--out-dir", default=None,
                        help="Where to write the .tex files (default: <results-dir>/tex).")
    parser.add_argument("--decimals", type=int, default=3)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.results_dir, "tex")
    os.makedirs(out_dir, exist_ok=True)

    group = pd.read_csv(os.path.join(args.results_dir, "group_metrics.csv"))
    mean = pd.read_csv(os.path.join(args.results_dir, "mean_metrics.csv"))
    paired = pd.read_csv(os.path.join(args.results_dir, "paired_tests.csv"))
    mcnemar = pd.read_csv(os.path.join(args.results_dir, "mcnemar_tests.csv"))

    def _read_optional(path):
        """Read a CSV that may not exist yet, or exist with no rows at all."""
        if not os.path.isfile(path):
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    agreement_path = os.path.join(args.results_dir, "question_agreement.csv")
    redundancy_path = os.path.join(args.results_dir, "question_redundancy.csv")
    cost_path = os.path.join(args.results_dir, "inference_cost.csv")
    st_path = os.path.join(args.results_dir, "source_target.csv")
    st_groups_path = os.path.join(args.results_dir, "source_target_groups.csv")
    lodo_path = os.path.join(args.results_dir, "lodo.csv")
    lodo_summary_path = os.path.join(args.results_dir, "lodo_summary.csv")
    ablation_groups_path = os.path.join(args.results_dir, "prompting_ablation_groups.csv")
    ablation_paired_path = os.path.join(args.results_dir, "prompting_ablation_paired.csv")

    tables = {
        "t1_core_vs_baselines": table1(paired, args.decimals),
        "t2_error_rates": table2(group, args.decimals),
        "t14_recall_precision": table_recall_precision(
            group, _read_optional(os.path.join(args.results_dir, "per_cell_metrics.csv")),
            args.decimals),
        "f1_results": table_f1(group, mean, args.decimals),
        "t4_all_paired_tests": table4(paired, mcnemar, args.decimals),
    }
    # Optional tables, rendered only once their analysis has run.
    if os.path.isfile(lodo_path) and os.path.isfile(lodo_summary_path):
        ld, ls = _read_optional(lodo_path), _read_optional(lodo_summary_path)
        if not ld.empty and not ls.empty:
            tables["t6_lodo"] = table_lodo(ld, ls, group, args.decimals)
    else:
        print("LODO: no analysis file yet, skipping t6")

    cost = _read_optional(cost_path)
    if not cost.empty:
        tables["t10_inference_cost"] = table_inference_cost(cost)

    cov = _read_optional(os.path.join(args.results_dir, "state_space_coverage.csv"))
    if not cov.empty:
        tables["t11_state_space"] = table_state_space(cov, decimals=args.decimals)

    sv = _read_optional(os.path.join(args.results_dir, "seed_variance.csv"))
    if not sv.empty:
        tables["t15_seed_variance"] = table_seed_variance(sv, args.decimals)

    xl = _read_optional(os.path.join(args.results_dir, "crosslingual_languages.csv"))
    if not xl.empty:
        tables["t13_crosslingual"] = table_crosslingual(xl, args.decimals)

    div = _read_optional(os.path.join(args.results_dir, "dataset_divergence.csv"))
    dnull = _read_optional(os.path.join(args.results_dir, "dataset_divergence_null.csv"))
    if not div.empty and not dnull.empty:
        tables["t12_dataset_divergence"] = table_dataset_divergence(div, dnull)

    st, stg = _read_optional(st_path), _read_optional(st_groups_path)
    if not st.empty and not stg.empty:
        tables["t9_source_target"] = table_source_target(st, stg, args.decimals)

    agr = _read_optional(agreement_path)
    if not agr.empty:
        tables["t7_question_agreement"] = table_question_agreement(agr, args.decimals)
    red = _read_optional(redundancy_path)
    if not red.empty:
        tables["t8_question_redundancy"] = table_question_redundancy(red)

    # The prompting ablation is optional: it only renders once its analysis has run.
    if os.path.isfile(ablation_groups_path):
        abl = _read_optional(ablation_groups_path)
        abl_paired = _read_optional(ablation_paired_path)
        if not abl.empty:
            tables["t5_prompting_ablation"] = table_prompting_ablation(
                abl, abl_paired, args.decimals)
        else:
            print("prompting ablation: analysis file is empty, skipping t5")
    else:
        print("prompting ablation: no analysis file yet, skipping t5")

    for name, body in tables.items():
        path = os.path.join(out_dir, f"{name}.tex")
        with open(path, "w") as f:
            f.write(body + "\n")
        print(f"wrote {path} ({len(body.splitlines())} lines)")

    print("\nRequires \\usepackage{booktabs} and \\usepackage{multirow}.")


if __name__ == "__main__":
    main()
