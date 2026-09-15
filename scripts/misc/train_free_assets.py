#!/usr/bin/env python3
"""Generate train-free assets from R1/R2 metric CSV files.

Outputs:
1) R1 LaTeX table (default metric: f1)
2) Mean F1 vs mean PG scatter plot (aggregated)
3) F1 vs PG scatter plot with subfigures by dataset

The R1 table uses columns in this order:
	- model size (with LaTeX multirow)
	- approach
	- ethos, hatecheck, measuring_hate_speech, hatexplain, stormfront

Assets are saved in the same directory as the source CSV files.
"""

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from src.utils.paths import RULE_METRICS_ROOT


DEFAULT_METRICS_ROOT = Path(RULE_METRICS_ROOT)
GROUP_ORDER = ["small", "mid", "big"]
DATASET_ORDER = ["ethos", "hatecheck", "measuring_hate_speech", "hatexplain", "stormfront"]
APPROACH_PRIORITY = ["direct", "supervised", "checklist", "common_core"]
DEFAULT_INCLUDED_APPROACHES = [
	"direct",
	"supervised",
	"checklist",
	"common_core",
	"legal_narrow",
	"platform_broad",
	"severity_override",
]

APPROACH_DISPLAY = {
	"direct": "Few-Shot CoT",
	"supervised": "Supervised",
	"checklist": "xList-Hate",
	"common_core": "Common-Core",
	"legal_narrow": "Legal-Narrow",
	"platform_broad": "Platform-Broad",
	"severity_override": "Severity-Override",

	# Ablations
	"core_no_q1": "w/o Target (q1)",
	"core_no_q2": "w/o Intent (q2)",
	"core_no_q1q2": "w/o Core Gates (q1,q2)",
	"core_no_q9": "w/o Endorsement (q9)",
	"core_only_q1q2q9": "w/o Mechanisms (q3--q8)",
	"core_only_q1q9": "Core-only (q1,q9)",
}

V2_SEPARATOR_TEXT = "xList-Hate v2"
V2_APPROACHES = {"common_core", "legal_narrow", "platform_broad", "severity_override"}

R3_BASE_APPROACH = "common_core"
R3_ABLATION_APPROACHES = [
	"core_no_q1",
	"core_no_q2",
	"core_no_q1q2",
	"core_no_q9",
	"core_only_q1q2q9",
	"core_only_q1q9",
]

GROUP_DISPLAY = {
	"small": "Small",
	"mid": "Mid",
	"big": "Big",
}

DATASET_DISPLAY = {
	"ethos": "ETHOS",
	"hatecheck": "HateCheck",
	"measuring_hate_speech": "MHS",
	"hatexplain": "HateXplain",
	"stormfront": "Stormfront",
}

POINT_SIZE_BY_GROUP = {
	"small": 200,
	"mid": 400,
	"big": 750,
}

BASELINE_COLOR_MAP = {
	"direct": "#8fb9e8",      # pastel blue
	"supervised": "#9fd3a8",  # pastel green
	"checklist": "#c7b2e8",   # pastel violet
}

# xList v2 color family: near yellow -> red
XLISTV2_COLOR_MAP = {
	"legal_narrow": "#f7e6a6",      # pale yellow
	"platform_broad": "#f5c27a",    # soft orange
	"severity_override": "#ef9a6b", # warm salmon
	"common_core": "#e76f51",       # strongest red-orange (primary)
}


def _marker_for_approach(approach: str):
	"""Use smooth circle for baselines and a slightly jagged circle for xList v2."""
	if approach in V2_APPROACHES:
		return (6, 1, 0)  # octagon-like marker (serrated circle feel)
	return "o"


def _point_size_for_approach(base_size: float, approach: str) -> float:
	"""Make xList v2 star-like markers larger for stronger visual separation."""
	if approach in V2_APPROACHES:
		return base_size * 1.35
	return base_size


def _read_metric_csv(csv_path: Path) -> pd.DataFrame:
	if not csv_path.is_file():
		raise FileNotFoundError(f"Missing CSV: {csv_path}")

	df = pd.read_csv(csv_path, sep=";", decimal=",")
	required = {"model_group", "approach"}
	missing = [c for c in required if c not in df.columns]
	if missing:
		raise ValueError(f"CSV {csv_path} missing required columns: {missing}")

	missing_datasets = [d for d in DATASET_ORDER if d not in df.columns]
	if missing_datasets:
		raise ValueError(f"CSV {csv_path} missing dataset columns: {missing_datasets}")

	return df


def _fmt_value(v: float, decimals: int, bold: bool = False) -> str:
	if pd.isna(v):
		return "--"
	text = f"{float(v):.{decimals}f}"
	return rf"\textbf{{{text}}}" if bold else text


def _fmt_ranked_value(v: float, decimals: int, is_best: bool = False, is_second: bool = False) -> str:
	if pd.isna(v):
		return "--"
	text = f"{float(v):.{decimals}f}"
	if is_best:
		return rf"\textbf{{{text}}}"
	if is_second:
		return rf"\underline{{{text}}}"
	return text


def _fmt_bar_cell(
	v: float,
	vmin: float,
	vmax: float,
	width_cm: float,
	min_ratio: float,
	decimals: int,
	bold: bool = False,
	label_override: str = None,
) -> str:
	"""Format a value as a horizontal bar cell in LaTeX."""
	if pd.isna(v):
		return "--"

	if pd.isna(vmin) or pd.isna(vmax) or vmax <= vmin:
		bar_w = width_cm * max(0.0, min(1.0, min_ratio))
	else:
		ratio = (float(v) - float(vmin)) / (float(vmax) - float(vmin))
		ratio = max(0.0, min(1.0, ratio))
		min_ratio = max(0.0, min(1.0, min_ratio))
		effective_ratio = min_ratio + (1.0 - min_ratio) * ratio
		bar_w = effective_ratio * width_cm

	label = label_override if label_override is not None else _fmt_value(v, decimals, bold=bold)
	return rf"\barcell{{{bar_w:.3f}cm}}{{{label}}}"


def _fmt_zero_center_bar_cell(
	v: float,
	abs_max: float,
	half_width_cm: float,
	min_ratio: float,
	decimals: int,
	bold: bool = False,
	label_override: str = None,
) -> str:
	"""Format a zero-centered SPB bar using TikZ-backed LaTeX macros."""
	if pd.isna(v):
		return "--"

	v = float(v)

	if pd.isna(abs_max) or abs_max <= 0:
		ratio = 0.0
	else:
		ratio = min(1.0, abs(v) / abs_max)
		min_ratio = max(0.0, min(1.0, min_ratio))
		if v != 0:
			ratio = min_ratio + (1.0 - min_ratio) * ratio
		else:
			ratio = 0.0

	bar_w = ratio * half_width_cm
	label = label_override if label_override is not None else _fmt_value(v, decimals, bold=bold)

	if v > 0:
		return rf"\zerocellpos{{{bar_w:.3f}}}{{{label}}}"
	elif v < 0:
		return rf"\zerocellneg{{{bar_w:.3f}}}{{{label}}}"
	return rf"\zerocellzero{{{label}}}"


def _latex_escape(text: str) -> str:
	return text.replace("_", r"\_")


def _approach_sort_key(name: str) -> tuple:
	if name in APPROACH_PRIORITY:
		return (0, APPROACH_PRIORITY.index(name), name)
	return (1, 999, name)


def _is_best_value(metric_name: str, value: float, best_value: float) -> bool:
	"""Return whether a cell should be highlighted as the best one."""
	if pd.isna(value) or pd.isna(best_value):
		return False

	if metric_name == "spb":
		return np.isclose(abs(float(value)), abs(float(best_value)), rtol=0.0, atol=1e-12)

	return np.isclose(float(value), float(best_value), rtol=0.0, atol=1e-12)


def _build_latex_table(
	df: pd.DataFrame,
	metric_name: str,
	decimals: int,
	cell_mode: str,
	bar_width_cm: float,
	bar_min_ratio: float,
	landscape: bool,
	included_approaches: List[str],
) -> str:
	df = df.copy()

	if included_approaches:
		allowed = set(included_approaches)
		df = df[df["approach"].isin(allowed)].copy()

	best_by_group_dataset: Dict[tuple, float] = {}
	second_by_group_dataset: Dict[tuple, float] = {}
	for group in GROUP_ORDER:
		gdf = df[df["model_group"] == group]
		if gdf.empty:
			continue
		for d in DATASET_ORDER:
			vals = pd.to_numeric(gdf[d], errors="coerce")
			vals = vals[vals.notna()]
			if vals.empty:
				continue

			if metric_name == "spb":
				ordered = sorted({float(v) for v in vals.tolist()}, key=lambda v: abs(v))
				best_by_group_dataset[(group, d)] = ordered[0]
				if len(ordered) > 1:
					second_by_group_dataset[(group, d)] = ordered[1]
			else:
				ordered = sorted({float(v) for v in vals.tolist()}, reverse=True)
				best_by_group_dataset[(group, d)] = ordered[0]
				if len(ordered) > 1:
					second_by_group_dataset[(group, d)] = ordered[1]

		mean_vals = pd.to_numeric(gdf[DATASET_ORDER].mean(axis=1), errors="coerce")
		mean_vals = mean_vals[mean_vals.notna()]
		if not mean_vals.empty:
			if metric_name == "spb":
				ordered = sorted({float(v) for v in mean_vals.tolist()}, key=lambda v: abs(v))
				best_by_group_dataset[(group, "mean")] = ordered[0]
				if len(ordered) > 1:
					second_by_group_dataset[(group, "mean")] = ordered[1]
			else:
				ordered = sorted({float(v) for v in mean_vals.tolist()}, reverse=True)
				best_by_group_dataset[(group, "mean")] = ordered[0]
				if len(ordered) > 1:
					second_by_group_dataset[(group, "mean")] = ordered[1]

	df["_group_rank"] = df["model_group"].apply(lambda g: GROUP_ORDER.index(g) if g in GROUP_ORDER else 999)
	df["_approach_rank"] = df["approach"].apply(lambda a: _approach_sort_key(str(a)))
	df = df.sort_values(["_group_rank", "_approach_rank"]).drop(columns=["_group_rank", "_approach_rank"])

	lines: List[str] = []
	lines.append("% Requires \\usepackage{booktabs,multirow,xcolor,rotating,graphicx}")
	lines.append("% For SPB centered bars also requires: \\usepackage{tikz}")
	lines.append("% Optional alternative for landscape pages: \\usepackage{pdflscape}")
	lines.append("% Width tuning (adjust as needed):")
	lines.append(r"% \renewcommand{\RoneTableScale}{0.97}  % scales full table to 97% linewidth")
	lines.append(r"% \setlength{\RoneTableColSep}{4pt}      % tighter inter-column spacing")
	lines.append(r"\newcommand{\RoneTableScale}{1.00}")
	lines.append(r"\newlength{\RoneTableColSep}")
	lines.append(r"\setlength{\RoneTableColSep}{6pt}")

	if cell_mode == "bar":
		if metric_name == "spb":
			total_width = 2 * bar_width_cm
			height_ex = 2.35

			lines.append(r"\usetikzlibrary{calc}")
			lines.append(rf"\newcommand{{\spbcellwidth}}{{{total_width:.3f}cm}}")
			lines.append(rf"\newcommand{{\spbhalfwidth}}{{{bar_width_cm:.3f}cm}}")

			lines.append(
				rf"\newcommand{{\zerocellpos}}[2]{{"
				rf"\begin{{tikzpicture}}[baseline=(lbl.base)]"
				rf"\useasboundingbox (0,0) rectangle ({total_width:.3f}cm,{height_ex:.2f}ex);"
				rf"\fill[left color=green!25, right color=green!70!black!20] ({bar_width_cm:.3f}cm,0.25ex) rectangle ++(#1cm,1.65ex);"
				rf"\draw[gray!55,line width=0.18pt] ({bar_width_cm:.3f}cm,0.05ex) -- ({bar_width_cm:.3f}cm,{height_ex:.2f}ex);"
				rf"\node[inner sep=0pt, outer sep=0pt, font=\footnotesize] (lbl) at ({bar_width_cm:.3f}cm,1.10ex) {{#2}};"
				rf"\end{{tikzpicture}}"
				rf"}}"
			)

			lines.append(
				rf"\newcommand{{\zerocellneg}}[2]{{"
				rf"\begin{{tikzpicture}}[baseline=(lbl.base)]"
				rf"\useasboundingbox (0,0) rectangle ({total_width:.3f}cm,{height_ex:.2f}ex);"
				rf"\fill[left color=red!70!black!15, right color=red!25] ({bar_width_cm:.3f}cm-#1cm,0.25ex) rectangle ({bar_width_cm:.3f}cm,1.65ex);"
				rf"\draw[gray!55,line width=0.18pt] ({bar_width_cm:.3f}cm,0.05ex) -- ({bar_width_cm:.3f}cm,{height_ex:.2f}ex);"
				rf"\node[inner sep=0pt, outer sep=0pt, font=\footnotesize] (lbl) at ({bar_width_cm:.3f}cm,1.10ex) {{#2}};"
				rf"\end{{tikzpicture}}"
				rf"}}"
			)

			lines.append(
				rf"\newcommand{{\zerocellzero}}[1]{{"
				rf"\begin{{tikzpicture}}[baseline=(lbl.base)]"
				rf"\useasboundingbox (0,0) rectangle ({total_width:.3f}cm,{height_ex:.2f}ex);"
				rf"\draw[gray!55,line width=0.18pt] ({bar_width_cm:.3f}cm,0.05ex) -- ({bar_width_cm:.3f}cm,{height_ex:.2f}ex);"
				rf"\node[inner sep=0pt, outer sep=0pt, font=\footnotesize] (lbl) at ({bar_width_cm:.3f}cm,1.10ex) {{#1}};"
				rf"\end{{tikzpicture}}"
				rf"}}"
			)
		else:
			lines.append(
				rf"\newcommand{{\barcell}}[2]{{"
				rf"\begingroup\setlength{{\fboxsep}}{{0pt}}\setlength{{\fboxrule}}{{0.2pt}}"
				rf"\fcolorbox{{black!25}}{{white}}{{\makebox[{bar_width_cm:.2f}cm][l]{{\color{{teal!45}}\rule{{#1}}{{2.2ex}}}}}}"
				rf"\endgroup"
				rf"\hspace*{{-{bar_width_cm:.2f}cm}}"
				rf"\makebox[{bar_width_cm:.2f}cm][c]{{\parbox[c][2.2ex][c]{{{bar_width_cm:.2f}cm}}{{\centering\footnotesize\strut #2}}}}"
				rf"}}"
			)

	if landscape:
		lines.append("\\begin{sidewaystable}[p]")
		lines.append("\\centering")

	lines.append(r"\begingroup")
	lines.append(r"\setlength{\tabcolsep}{\RoneTableColSep}")
	lines.append(r"\resizebox{\RoneTableScale\linewidth}{!}{%")
	lines.append("\\begin{tabular}{llccccc|c}")
	lines.append("\\toprule")
	lines.append("Model size & Approach & ETHOS & HateCheck & MHS & HateXplain & Stormfront & Mean \\\\")
	lines.append("\\midrule")

	col_ranges: Dict[str, tuple] = {}
	col_absmax: Dict[str, float] = {}

	if cell_mode == "bar":
		for d in DATASET_ORDER + ["mean"]:
			if d == "mean":
				vals = pd.to_numeric(df[DATASET_ORDER].mean(axis=1), errors="coerce")
			else:
				vals = pd.to_numeric(df[d], errors="coerce")
			vals = vals[vals.notna()]

			if vals.empty:
				col_ranges[d] = (np.nan, np.nan)
				col_absmax[d] = np.nan
			else:
				col_ranges[d] = (float(vals.min()), float(vals.max()))
				col_absmax[d] = float(np.abs(vals).max())

	first_group = True
	for group in GROUP_ORDER:
		gdf = df[df["model_group"] == group]
		if gdf.empty:
			continue

		if not first_group:
			lines.append("\\midrule")
		first_group = False

		nrows = len(gdf)
		model_label = GROUP_DISPLAY.get(group, group.title())

		row_idx = 0
		for _, row in gdf.iterrows():
			raw_approach = str(row["approach"])
			approach = _latex_escape(APPROACH_DISPLAY.get(raw_approach, raw_approach))
			group_name = str(row["model_group"])

			# The xList-Hate-TF policies are marked with small caps rather than a
			# rotated spanning label, matching the R2 statistical tables.
			if raw_approach in V2_APPROACHES:
				approach = r"\textsc{" + approach + "}"

			row_mean = float(pd.to_numeric(pd.Series([row[d] for d in DATASET_ORDER]), errors="coerce").mean())

			if cell_mode == "bar":
				values = []
				for d in DATASET_ORDER + ["mean"]:
					v = row_mean if d == "mean" else row[d]
					best_v = best_by_group_dataset.get((group_name, d), np.nan)
					second_v = second_by_group_dataset.get((group_name, d), np.nan)
					is_best = _is_best_value(metric_name, v, best_v)
					is_second = (not is_best) and _is_best_value(metric_name, v, second_v)
					label_text = _fmt_ranked_value(v, decimals, is_best=is_best, is_second=is_second)

					if metric_name == "spb":
						values.append(
							_fmt_zero_center_bar_cell(
								v,
								col_absmax[d],
								bar_width_cm,
								bar_min_ratio,
								decimals,
								bold=False,
								label_override=label_text,
							)
						)
					else:
						values.append(
							_fmt_bar_cell(
								v,
								col_ranges[d][0],
								col_ranges[d][1],
								bar_width_cm,
								bar_min_ratio,
								decimals,
								bold=False,
								label_override=label_text,
							)
						)
			else:
				values = []
				for d in DATASET_ORDER + ["mean"]:
					v = row_mean if d == "mean" else row[d]
					best_v = best_by_group_dataset.get((group_name, d), np.nan)
					second_v = second_by_group_dataset.get((group_name, d), np.nan)
					is_best = _is_best_value(metric_name, v, best_v)
					is_second = (not is_best) and _is_best_value(metric_name, v, second_v)
					values.append(_fmt_ranked_value(v, decimals, is_best=is_best, is_second=is_second))

			if row_idx == 0:
				left = f"\\multirow{{{nrows}}}{{*}}{{{model_label}}}"
			else:
				left = ""

			lines.append(
				f"{left} & {approach} & " + " & ".join(values) + r" \\"
			)
			row_idx += 1

	lines.append("\\bottomrule")
	lines.append("\\end{tabular}")
	lines.append("}")
	lines.append(r"\endgroup")

	if landscape:
		lines.append("\\end{sidewaystable}")

	lines.append("")
	lines.append(f"% metric: {_latex_escape(metric_name)}")
	if cell_mode == "bar":
		if metric_name == "spb":
			lines.append("% Note: bars are centered at 0 with a thin gray reference line; positive values use soft green, negative values use soft warm red; scale uses max absolute value per dataset column.")
		else:
			lines.append("% Note: bars are min-max normalized per dataset/mean column.")

	return "\n".join(lines)


def _save_latex_txt(csv_path: Path, latex: str) -> Path:
	out_path = csv_path.with_name(f"{csv_path.stem}_latex_table.txt")
	out_path.write_text(latex, encoding="utf-8")
	return out_path


def _build_tradeoff_points(
	f1_df: pd.DataFrame,
	spb_df: pd.DataFrame,
	included_approaches: List[str],
) -> pd.DataFrame:
	"""Build one aggregated point per (approach, model_group) across datasets."""
	points = _build_tradeoff_points_by_dataset(
		f1_df=f1_df,
		spb_df=spb_df,
		included_approaches=included_approaches,
	)

	agg = (
		points.groupby(["model_group", "approach"], as_index=False)
		.agg(
			mean_f1=("f1", "mean"),
			mean_abs_spb=("abs_spb", "mean"),
			std_f1=("f1", "std"),
			std_abs_spb=("abs_spb", "std"),
		)
	)

	agg["std_f1"] = agg["std_f1"].fillna(0.0)
	agg["std_abs_spb"] = agg["std_abs_spb"].fillna(0.0)
	agg["approach_display"] = agg["approach"].map(APPROACH_DISPLAY).fillna(agg["approach"])
	agg["group_display"] = agg["model_group"].map(GROUP_DISPLAY).fillna(agg["model_group"])
	agg["label"] = agg["approach_display"] + " · " + agg["group_display"]

	return agg


def _build_tradeoff_points_by_dataset(
	f1_df: pd.DataFrame,
	spb_df: pd.DataFrame,
	included_approaches: List[str],
) -> pd.DataFrame:
	"""Build one point per (dataset, approach, model_group)."""
	left = f1_df.copy()
	right = spb_df.copy()

	if included_approaches:
		allowed = set(included_approaches)
		left = left[left["approach"].isin(allowed)].copy()
		right = right[right["approach"].isin(allowed)].copy()

	left = left.melt(
		id_vars=["model_group", "approach"],
		value_vars=DATASET_ORDER,
		var_name="dataset",
		value_name="f1",
	)
	right = right.melt(
		id_vars=["model_group", "approach"],
		value_vars=DATASET_ORDER,
		var_name="dataset",
		value_name="spb",
	)

	points = left.merge(
		right,
		on=["model_group", "approach", "dataset"],
		how="inner",
	)

	points["f1"] = pd.to_numeric(points["f1"], errors="coerce")
	points["spb"] = pd.to_numeric(points["spb"], errors="coerce")
	points = points[points["f1"].notna() & points["spb"].notna()].copy()

	points["abs_spb"] = points["spb"].abs()
	points["approach_display"] = points["approach"].map(APPROACH_DISPLAY).fillna(points["approach"])
	points["group_display"] = points["model_group"].map(GROUP_DISPLAY).fillna(points["model_group"])
	points["dataset_display"] = points["dataset"].map(DATASET_DISPLAY).fillna(points["dataset"])
	return points


def _save_tradeoff_plot(points: pd.DataFrame, out_path: Path, dpi: int) -> Path:
	"""Render and save a clean aggregated trade-off plot."""
	if points.empty:
		raise ValueError("No data points available to build trade-off plot.")

	with plt.rc_context({
		"font.family": "serif",
		"font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
		"mathtext.fontset": "stix",
		"axes.titlesize": 13,
		"axes.labelsize": 12,
		"xtick.labelsize": 10,
		"ytick.labelsize": 10,
		"legend.fontsize": 10,
	}):
		fig, ax = plt.subplots(figsize=(8.4, 5.4), dpi=dpi)

		approaches_present = [a for a in sorted(points["approach"].unique(), key=_approach_sort_key)]
		approach_colors = {}
		for a in approaches_present:
			if a in BASELINE_COLOR_MAP:
				approach_colors[a] = BASELINE_COLOR_MAP[a]
			elif a in XLISTV2_COLOR_MAP:
				approach_colors[a] = XLISTV2_COLOR_MAP[a]
			else:
				approach_colors[a] = "#b8c0cc"

		# Keep common_core visually in front by drawing it last with higher z-order.
		plot_rows = points.copy().sort_values(
			by=["approach"],
			key=lambda s: s.map(lambda a: 1 if a == "common_core" else 0),
		)

		for _, row in plot_rows.iterrows():
			is_common_core = str(row["approach"]) == "common_core"
			is_v2 = str(row["approach"]) in V2_APPROACHES
			ax.scatter(
				row["mean_f1"],
				row["mean_abs_spb"],
				s=_point_size_for_approach(
					POINT_SIZE_BY_GROUP.get(str(row["model_group"]), 90),
					str(row["approach"]),
				),
				marker=_marker_for_approach(str(row["approach"])),
				color=approach_colors[str(row["approach"])],
				edgecolors="#f3f4f6" if is_v2 else "white",
				linewidths=0.55 if is_v2 else (1.0 if is_common_core else 0.75),
				alpha=0.95,
				zorder=5 if is_common_core else 3,
			)

		ax.set_xlabel("Mean F1 across datasets")
		ax.set_ylabel("Mean PG across datasets")
		ax.set_title("Train-free trade-off: performance vs prevalence gap", pad=10)

		ax.grid(True, linestyle="-", linewidth=0.65, alpha=0.22, color="#6e7781")
		ax.spines["top"].set_visible(False)
		ax.spines["right"].set_visible(False)
		ax.spines["left"].set_color("#9aa4b2")
		ax.spines["bottom"].set_color("#9aa4b2")

		x_min = max(0.0, float(points["mean_f1"].min()) - 0.03)
		x_max = min(1.0, float(points["mean_f1"].max()) + 0.03)
		y_min = 0.0
		y_max = float(points["mean_abs_spb"].max()) + 0.03

		ax.set_xlim(x_min, x_max)
		ax.set_ylim(y_min, y_max)

		approach_handles = []
		for approach in approaches_present:
			is_v2 = approach in V2_APPROACHES
			approach_handles.append(
				plt.Line2D(
					[0], [0],
					marker=_marker_for_approach(approach),
					linestyle="",
					markerfacecolor=approach_colors[approach],
					markeredgecolor="#f3f4f6" if is_v2 else "white",
					markeredgewidth=0.55 if is_v2 else 0.8,
					markersize=10 if is_v2 else 8,
					label=APPROACH_DISPLAY.get(approach, approach),
				)
			)

		group_handles = []
		for group in GROUP_ORDER:
			group_handles.append(
				plt.Line2D(
					[0], [0],
					marker="o",
					linestyle="",
					color="#374151",
					markerfacecolor="#d1d5db",
					markeredgecolor="#374151",
					markersize={"small": 5, "mid": 9, "big": 14}[group],
					label=GROUP_DISPLAY[group],
				)
			)

		legend1 = fig.legend(
			handles=approach_handles,
			title="Approach",
			loc="upper left",
			bbox_to_anchor=(0.81, 0.98),
			ncol=1,
			frameon=False,
		)
		fig.add_artist(legend1)

		fig.legend(
			handles=group_handles,
			title="Model size",
			loc="upper left",
			bbox_to_anchor=(0.81, 0.50),
			ncol=1,
			frameon=False,
		)

		fig.tight_layout(rect=(0.02, 0.04, 0.79, 0.98))
		fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
		plt.close(fig)
	return out_path


def _save_tradeoff_facet_plot(points: pd.DataFrame, out_path: Path, dpi: int) -> Path:
	"""Render and save trade-off plot with one subfigure per dataset."""
	if points.empty:
		raise ValueError("No data points available to build faceted trade-off plot.")

	with plt.rc_context({
		"font.family": "serif",
		"font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
		"mathtext.fontset": "stix",
		"axes.titlesize": 12,
		"axes.labelsize": 11,
		"xtick.labelsize": 9,
		"ytick.labelsize": 9,
		"legend.fontsize": 9,
	}):
		fig, axs = plt.subplots(2, 3, figsize=(12.6, 7.0), dpi=dpi, sharex=True, sharey=True)
		axes = axs.flatten()

		approaches_present = [a for a in sorted(points["approach"].unique(), key=_approach_sort_key)]

		approach_colors = {}
		for a in approaches_present:
			if a in BASELINE_COLOR_MAP:
				approach_colors[a] = BASELINE_COLOR_MAP[a]
			elif a in XLISTV2_COLOR_MAP:
				approach_colors[a] = XLISTV2_COLOR_MAP[a]
			else:
				approach_colors[a] = "#b8c0cc"

		x_min = max(0.0, float(points["f1"].min()) - 0.03)
		x_max = min(1.0, float(points["f1"].max()) + 0.03)
		y_min = 0.0
		y_max = float(points["abs_spb"].max()) + 0.03

		for i, ds in enumerate(DATASET_ORDER):
			ax = axes[i]
			df_ds = points[points["dataset"] == ds].copy()
			if df_ds.empty:
				ax.axis("off")
				continue

			plot_rows = df_ds.sort_values(
				by=["approach"],
				key=lambda s: s.map(lambda a: 1 if a == "common_core" else 0),
			)
			for _, row in plot_rows.iterrows():
				is_common_core = str(row["approach"]) == "common_core"
				is_v2 = str(row["approach"]) in V2_APPROACHES
				ax.scatter(
					row["f1"],
					row["abs_spb"],
					s=_point_size_for_approach(
						POINT_SIZE_BY_GROUP.get(str(row["model_group"]), 90),
						str(row["approach"]),
					),
					marker=_marker_for_approach(str(row["approach"])),
					color=approach_colors[str(row["approach"])],
					edgecolors="#f3f4f6" if is_v2 else "white",
					linewidths=0.55 if is_v2 else (1.0 if is_common_core else 0.7),
					alpha=0.95,
					zorder=5 if is_common_core else 3,
				)

			ax.set_title(DATASET_DISPLAY.get(ds, ds), pad=7)
			ax.grid(True, linestyle="-", linewidth=0.6, alpha=0.20, color="#6e7781")
			ax.spines["top"].set_visible(False)
			ax.spines["right"].set_visible(False)
			ax.spines["left"].set_color("#9aa4b2")
			ax.spines["bottom"].set_color("#9aa4b2")
			ax.set_xlim(x_min, x_max)
			ax.set_ylim(y_min, y_max)

		for i in range(len(DATASET_ORDER), len(axes)):
			axes[i].axis("off")

		fig.supxlabel("F1")
		fig.supylabel("PG")
		fig.suptitle("Train-free trade-off by dataset", y=0.995)

		approach_handles = []
		for approach in approaches_present:
			is_v2 = approach in V2_APPROACHES
			approach_handles.append(
				plt.Line2D(
					[0], [0],
					marker=_marker_for_approach(approach),
					linestyle="",
					markerfacecolor=approach_colors[approach],
					markeredgecolor="#f3f4f6" if is_v2 else "white",
					markeredgewidth=0.55 if is_v2 else 0.8,
					markersize=10 if is_v2 else 8,
					label=APPROACH_DISPLAY.get(approach, approach),
				)
			)

		group_handles = []
		for group in GROUP_ORDER:
			group_handles.append(
				plt.Line2D(
					[0], [0],
					marker="o",
					linestyle="",
					color="#374151",
					markerfacecolor="#d1d5db",
					markeredgecolor="#374151",
					markersize={"small": 5, "mid": 9, "big": 14}[group],
					label=GROUP_DISPLAY[group],
				)
			)

		legend1 = fig.legend(
			handles=approach_handles,
			title="Approach",
			loc="upper left",
			bbox_to_anchor=(0.81, 0.98),
			ncol=1,
			frameon=False,
		)
		fig.add_artist(legend1)

		fig.legend(
			handles=group_handles,
			title="Model size",
			loc="upper left",
			bbox_to_anchor=(0.81, 0.50),
			ncol=1,
			frameon=False,
		)

		fig.tight_layout(rect=(0.02, 0.04, 0.79, 0.98))
		fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
		plt.close(fig)
	return out_path

def _build_full_ablation_table(
	f1_df: pd.DataFrame,
	decimals: int,
	landscape: bool,
	bar_half_width_cm: float = 1.15,
	bar_min_ratio: float = 0.10,
) -> str:
	"""Build fixed R3 ablation table: common_core vs predefined gate/mechanism removals.

	Cell style is comparative with zero-centered bars on ΔF1 vs common_core:
	- green: F1 increases vs common_core
	- red: F1 decreases vs common_core
	Label shows absolute F1 (common_core in bold).
	"""

	selected = [R3_BASE_APPROACH] + R3_ABLATION_APPROACHES
	df = f1_df[f1_df["approach"].isin(selected)].copy()

	df = df.melt(
		id_vars=["model_group", "approach"],
		value_vars=DATASET_ORDER,
		var_name="dataset",
		value_name="f1",
	)
	df["f1"] = pd.to_numeric(df["f1"], errors="coerce")

	mean_df = (
		df.groupby(["model_group", "approach"], as_index=False)["f1"]
		.mean()
		.rename(columns={"f1": "mean_f1"})
	)

	# Baseline per (model_group, dataset)
	base = df[df["approach"] == R3_BASE_APPROACH][["model_group", "dataset", "f1"]].rename(columns={"f1": "base_f1"})
	df = df.merge(base, on=["model_group", "dataset"], how="left")
	df["delta_f1"] = df["f1"] - df["base_f1"]

	base_mean = (
		mean_df[mean_df["approach"] == R3_BASE_APPROACH][["model_group", "mean_f1"]]
		.rename(columns={"mean_f1": "base_mean_f1"})
	)
	mean_df = mean_df.merge(base_mean, on="model_group", how="left")
	mean_df["delta_f1"] = mean_df["mean_f1"] - mean_df["base_mean_f1"]

	# Ranking per size and column: best in bold, second in underline.
	rank_targets = DATASET_ORDER + ["mean"]
	best_by_group_col: Dict[tuple, float] = {}
	second_by_group_col: Dict[tuple, float] = {}
	for group in GROUP_ORDER:
		group_df = df[df["model_group"] == group]
		for d in DATASET_ORDER:
			vals = pd.to_numeric(group_df.loc[group_df["dataset"] == d, "f1"], errors="coerce")
			vals = vals[vals.notna()]
			if vals.empty:
				continue
			unique_desc = sorted({float(v) for v in vals.tolist()}, reverse=True)
			best_by_group_col[(group, d)] = unique_desc[0]
			if len(unique_desc) > 1:
				second_by_group_col[(group, d)] = unique_desc[1]

		vals = pd.to_numeric(mean_df.loc[mean_df["model_group"] == group, "mean_f1"], errors="coerce")
		vals = vals[vals.notna()]
		if not vals.empty:
			unique_desc = sorted({float(v) for v in vals.tolist()}, reverse=True)
			best_by_group_col[(group, "mean")] = unique_desc[0]
			if len(unique_desc) > 1:
				second_by_group_col[(group, "mean")] = unique_desc[1]

	# Compute per-dataset absolute max delta for centered scaling
	col_absmax: Dict[str, float] = {}
	for d in DATASET_ORDER:
		vals = pd.to_numeric(df.loc[df["dataset"] == d, "delta_f1"], errors="coerce")
		vals = vals[vals.notna()]
		col_absmax[d] = float(np.abs(vals).max()) if not vals.empty else np.nan
	vals = pd.to_numeric(mean_df["delta_f1"], errors="coerce")
	vals = vals[vals.notna()]
	col_absmax["mean"] = float(np.abs(vals).max()) if not vals.empty else np.nan

	# Keep fixed approach order always
	approach_order = selected

	lines: List[str] = []
	lines.append("% R3 fixed ablation table vs common_core")
	lines.append("% Requires \\usepackage{booktabs,multirow,xcolor,tikz}")
	lines.append("% Optional alternative for landscape pages: \\usepackage{pdflscape}")
	lines.append("% Width tuning (adjust as needed):")
	lines.append(r"% \renewcommand{\RthreeTableScale}{0.97}  % scales full table to 97% linewidth")
	lines.append(r"% \setlength{\RthreeTableColSep}{4pt}      % tighter inter-column spacing")
	lines.append(r"\newcommand{\RthreeTableScale}{1.00}")
	lines.append(r"\newlength{\RthreeTableColSep}")
	lines.append(r"\setlength{\RthreeTableColSep}{6pt}")

	total_width = 2 * bar_half_width_cm
	height_ex = 2.35

	lines.append(r"\usetikzlibrary{calc}")
	lines.append(rf"\newcommand{{\rthreecellwidth}}{{{total_width:.3f}cm}}")
	lines.append(rf"\newcommand{{\rthreehalfwidth}}{{{bar_half_width_cm:.3f}cm}}")

	lines.append(
		rf"\newcommand{{\zerocellpos}}[2]{{"
		rf"\begin{{tikzpicture}}[baseline=(lbl.base)]"
		rf"\useasboundingbox (0,0) rectangle ({total_width:.3f}cm,{height_ex:.2f}ex);"
		rf"\fill[left color=green!25, right color=green!70!black!20] ({bar_half_width_cm:.3f}cm,0.25ex) rectangle ++(#1cm,1.65ex);"
		rf"\draw[gray!55,line width=0.18pt] ({bar_half_width_cm:.3f}cm,0.05ex) -- ({bar_half_width_cm:.3f}cm,{height_ex:.2f}ex);"
		rf"\node[inner sep=0pt, outer sep=0pt, font=\footnotesize] (lbl) at ({bar_half_width_cm:.3f}cm,1.10ex) {{#2}};"
		rf"\end{{tikzpicture}}"
		rf"}}"
	)

	lines.append(
		rf"\newcommand{{\zerocellneg}}[2]{{"
		rf"\begin{{tikzpicture}}[baseline=(lbl.base)]"
		rf"\useasboundingbox (0,0) rectangle ({total_width:.3f}cm,{height_ex:.2f}ex);"
		rf"\fill[left color=red!70!black!15, right color=red!25] ({bar_half_width_cm:.3f}cm-#1cm,0.25ex) rectangle ({bar_half_width_cm:.3f}cm,1.65ex);"
		rf"\draw[gray!55,line width=0.18pt] ({bar_half_width_cm:.3f}cm,0.05ex) -- ({bar_half_width_cm:.3f}cm,{height_ex:.2f}ex);"
		rf"\node[inner sep=0pt, outer sep=0pt, font=\footnotesize] (lbl) at ({bar_half_width_cm:.3f}cm,1.10ex) {{#2}};"
		rf"\end{{tikzpicture}}"
		rf"}}"
	)

	lines.append(
		rf"\newcommand{{\zerocellzero}}[1]{{"
		rf"\begin{{tikzpicture}}[baseline=(lbl.base)]"
		rf"\useasboundingbox (0,0) rectangle ({total_width:.3f}cm,{height_ex:.2f}ex);"
		rf"\draw[gray!55,line width=0.18pt] ({bar_half_width_cm:.3f}cm,0.05ex) -- ({bar_half_width_cm:.3f}cm,{height_ex:.2f}ex);"
		rf"\node[inner sep=0pt, outer sep=0pt, font=\footnotesize] (lbl) at ({bar_half_width_cm:.3f}cm,1.10ex) {{#1}};"
		rf"\end{{tikzpicture}}"
		rf"}}"
	)

	if landscape:
		lines.append("\\begin{sidewaystable}[p]")
		lines.append("\\centering")

	lines.append(r"\begingroup")
	lines.append(r"\setlength{\tabcolsep}{\RthreeTableColSep}")
	lines.append(r"\resizebox{\RthreeTableScale\linewidth}{!}{%")
	lines.append("\\begin{tabular}{llcccccc}")
	lines.append("\\toprule")
	lines.append(r"Model size & Approach & ETHOS & HateCheck & MHS & HateXplain & Stormfront & Mean \\")
	lines.append("\\midrule")

	for gi, group in enumerate(GROUP_ORDER):
		gdf = df[df["model_group"] == group]
		if gdf.empty:
			continue

		rows_for_group = approach_order
		nrows = len(rows_for_group)
		for i, approach in enumerate(rows_for_group):
			left = f"\\multirow{{{nrows}}}{{*}}{{{GROUP_DISPLAY[group]}}}" if i == 0 else ""
			label = _latex_escape(APPROACH_DISPLAY.get(approach, approach))

			cells = []
			for d in DATASET_ORDER:
				sub = gdf[(gdf["approach"] == approach) & (gdf["dataset"] == d)]
				if sub.empty or pd.isna(sub["f1"].iloc[0]):
					cells.append("--")
					continue

				f1 = float(sub["f1"].iloc[0])
				delta = float(sub["delta_f1"].iloc[0]) if pd.notna(sub["delta_f1"].iloc[0]) else np.nan
				best_v = best_by_group_col.get((group, d), np.nan)
				second_v = second_by_group_col.get((group, d), np.nan)
				is_best = pd.notna(best_v) and np.isclose(f1, best_v, rtol=0.0, atol=1e-12)
				is_second = (not is_best) and pd.notna(second_v) and np.isclose(f1, second_v, rtol=0.0, atol=1e-12)
				label_text = _fmt_ranked_value(f1, decimals=decimals, is_best=is_best, is_second=is_second)
				cells.append(
					_fmt_zero_center_bar_cell(
						delta,
						col_absmax[d],
						bar_half_width_cm,
						bar_min_ratio,
						decimals,
						bold=False,
						label_override=label_text,
					)
				)

			mean_sub = mean_df[(mean_df["model_group"] == group) & (mean_df["approach"] == approach)]
			if mean_sub.empty or pd.isna(mean_sub["mean_f1"].iloc[0]):
				cells.append("--")
			else:
				mean_f1 = float(mean_sub["mean_f1"].iloc[0])
				mean_delta = float(mean_sub["delta_f1"].iloc[0]) if pd.notna(mean_sub["delta_f1"].iloc[0]) else np.nan
				best_v = best_by_group_col.get((group, "mean"), np.nan)
				second_v = second_by_group_col.get((group, "mean"), np.nan)
				is_best = pd.notna(best_v) and np.isclose(mean_f1, best_v, rtol=0.0, atol=1e-12)
				is_second = (not is_best) and pd.notna(second_v) and np.isclose(mean_f1, second_v, rtol=0.0, atol=1e-12)
				label_text = _fmt_ranked_value(mean_f1, decimals=decimals, is_best=is_best, is_second=is_second)
				cells.append(
					_fmt_zero_center_bar_cell(
						mean_delta,
						col_absmax["mean"],
						bar_half_width_cm,
						bar_min_ratio,
						decimals,
						bold=False,
						label_override=label_text,
					)
				)

			lines.append(f"{left} & {label} & " + " & ".join(cells) + r" \\")

		if gi < len(GROUP_ORDER) - 1:
			lines.append("\\midrule")

	lines.append("\\bottomrule")
	lines.append("\\end{tabular}")
	lines.append("}")
	lines.append(r"\endgroup")

	if landscape:
		lines.append("\\end{sidewaystable}")

	lines.append("")
	lines.append("% R3 note: bars are centered at common_core (delta=0).")
	lines.append("% Green means F1 increases vs common_core, red means F1 decreases.")
	lines.append("% Cell label is absolute F1; best per size/column is bold, second best is underlined.")

	return "\n".join(lines)


def main() -> None:
	parser = argparse.ArgumentParser(description="Generate LaTeX .txt tables from train-free R1/R2 CSV outputs.")
	parser.add_argument(
		"--metrics_root",
		type=str,
		default=str(DEFAULT_METRICS_ROOT),
		help="Root folder containing r1_metrics_by_size and r2_rates_by_size.",
	)
	parser.add_argument(
		"--r1_metric",
		type=str,
		default="f1",
		choices=["f1", "accuracy", "precision", "recall"],
		help="R1 metric to render (default: f1).",
	)
	parser.add_argument(
		"--rate_metric",
		type=str,
		default="spb",
		choices=["pred_pos_rate", "label_pos_rate", "spb"],
		help="R2 metric used in the trade-off plot y-axis as absolute value (default: spb).",
	)
	parser.add_argument(
		"--plot_dpi",
		type=int,
		default=300,
		help="DPI for the mean F1 vs mean PG scatter plot.",
	)
	parser.add_argument(
		"--decimals",
		type=int,
		default=3,
		help="Decimal places for numeric values.",
	)
	parser.add_argument(
		"--cell_mode",
		type=str,
		default="bar",
		choices=["numeric", "bar"],
		help="Render cell values as numbers or horizontal bars (default: bar).",
	)
	parser.add_argument(
		"--bar_width_cm",
		type=float,
		default=1.1,
		help="Width in cm used for full-scale bar cells. For spb, this is the half-width around zero.",
	)
	parser.add_argument(
		"--bar_min_ratio",
		type=float,
		default=0.10,
		help="Minimum bar ratio in [0,1] so the smallest non-zero value does not render as zero width.",
	)
	parser.add_argument(
		"--landscape",
		action="store_true",
		help="Wrap tabular in sidewaystable (apaisado).",
	)
	parser.add_argument(
		"--approaches",
		type=str,
		default=",".join(DEFAULT_INCLUDED_APPROACHES),
		help="Comma-separated approaches to include in the table and plot.",
	)

	parser.add_argument(
		"--ablations",
		type=str,
		default=None,
		help="Deprecated: ignored. R3 ablation table is fixed vs common_core.",
	)

	args = parser.parse_args()
	included_approaches = [a.strip() for a in args.approaches.split(",") if a.strip()]

	metrics_root = Path(args.metrics_root)
	r1_csv = metrics_root / "r1_metrics_by_size" / f"{args.r1_metric}.csv"
	r2_csv = metrics_root / "r2_rates_by_size" / f"{args.rate_metric}.csv"

	r1_df = _read_metric_csv(r1_csv)
	r2_df = _read_metric_csv(r2_csv)

	r1_latex = _build_latex_table(
		r1_df,
		metric_name=args.r1_metric,
		decimals=args.decimals,
		cell_mode=args.cell_mode,
		bar_width_cm=args.bar_width_cm,
		bar_min_ratio=args.bar_min_ratio,
		landscape=args.landscape,
		included_approaches=included_approaches,
	)
	r1_out = _save_latex_txt(r1_csv, r1_latex)

	points = _build_tradeoff_points(
		r1_df,
		r2_df,
		included_approaches=included_approaches,
	)
	points_by_dataset = _build_tradeoff_points_by_dataset(
		r1_df,
		r2_df,
		included_approaches=included_approaches,
	)
	plot_base = r2_csv.with_name(f"{r1_csv.stem}_vs_abs_{args.rate_metric}_tradeoff")
	facet_plot_base = r2_csv.with_name(f"{r1_csv.stem}_vs_abs_{args.rate_metric}_tradeoff_facets")

	plot_paths = []
	facet_plot_paths = []
	for ext in [".png", ".svg", ".pdf"]:
		plot_paths.append(_save_tradeoff_plot(points, plot_base.with_suffix(ext), dpi=args.plot_dpi))
		facet_plot_paths.append(_save_tradeoff_facet_plot(points_by_dataset, facet_plot_base.with_suffix(ext), dpi=args.plot_dpi))

	print(f"✓ R1 LaTeX table saved to: {r1_out}")
	for p in plot_paths:
		print(f"✓ Trade-off plot saved to: {p}")
	for p in facet_plot_paths:
		print(f"✓ Faceted trade-off plot saved to: {p}")

	# Always build fixed R3 ablation table from F1 grouped results.
	r3_f1_csv = metrics_root / "r1_metrics_by_size" / "f1.csv"
	r3_f1_df = _read_metric_csv(r3_f1_csv)
	r3_latex = _build_full_ablation_table(
		r3_f1_df,
		decimals=args.decimals,
		landscape=args.landscape,
		bar_half_width_cm=args.bar_width_cm,
		bar_min_ratio=args.bar_min_ratio,
	)
	r3_dir = metrics_root / "r3_ablations"
	r3_dir.mkdir(parents=True, exist_ok=True)
	r3_out = r3_dir / "r3_ablations_vs_common_core_f1.txt"
	r3_out.write_text(r3_latex, encoding="utf-8")
	print(f"✓ R3 ablation table saved to: {r3_out}")


if __name__ == "__main__":
	main()
