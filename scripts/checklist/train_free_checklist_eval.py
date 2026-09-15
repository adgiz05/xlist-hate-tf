#!/usr/bin/env python3
"""Train-free checklist evaluation script (policy rules + diagnostics)."""
import os
import sys
import argparse
from dotenv import parser
import pandas as pd
import numpy as np
from typing import List, Dict, Callable

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.compute_metrics import compute_metrics
from src.utils.paths import (DEFAULT_SEED, RESULTS_ROOT, ARTIFACTS_ROOT,
                            RULE_METRICS_ROOT, SUMMARY_PATH)

# -----------------------------
# Baseline predictions paths (for rates)
# -----------------------------
TRAIN_DATASETS = ["hatexplain", "measuring_hate_speech", "stormfront"]

CHECKLIST_PRED_PATH = "{results_root}/checklist_decision_tree/version=v2_model={model_name}/{method}/{trained_on}/seed={seed}/{eval_on}/predictions.csv"
DIRECT_PRED_PATH = "{results_root}/direct_prompting/{model_name}/{eval_on}/predictions.csv"
SUPERVISED_PRED_PATH = "{results_root}/supervised/{model_name}/{trained_on}/seed={seed}/test/{eval_on}/predictions.csv"

CHECKLIST_BASELINE_METHOD = "baseline"

MODELS = [
    "llama3-1b", "llama3-3b", "gemma3-4b", "mistral-7b",
    "llama3-8b", "gemma3-12b", "mistral-24b", "gemma3-27b"
]

MODEL_GROUPS = {
    "small": ["llama3-1b", "llama3-3b", "gemma3-4b"],
    "mid": ["mistral-7b", "llama3-8b", "gemma3-12b"],
    "big": ["mistral-24b", "gemma3-27b"],
}

MODEL_TO_GROUP = {
    model: group
    for group, group_models in MODEL_GROUPS.items()
    for model in group_models
}

GROUP_ORDER = ["small", "mid", "big"]

# -----------------------------
# Rule Functions (Binary)
# -----------------------------
def rule_common_core(df: pd.DataFrame) -> pd.DataFrame:
    """Common-core: HATE = q1 ∧ q2 ∧ q9 ∧ (q3 ∨ q4 ∨ q5 ∨ q6 ∨ q7 ∨ q8)."""
    any_mechanism = (
        (df["q3"] == 1.0) | (df["q4"] == 1.0) | (df["q5"] == 1.0) |
        (df["q6"] == 1.0) | (df["q7"] == 1.0) | (df["q8"] == 1.0)
    )
    df["pred"] = ((df["q1"] == 1.0) & (df["q2"] == 1.0) & (df["q9"] == 1.0) & any_mechanism).astype(float)
    return df

def rule_legal_narrow(df: pd.DataFrame) -> pd.DataFrame:
    """Legal-narrow: HATE = q1 ∧ q9 ∧ (q7 ∨ q8)."""
    df["pred"] = ((df["q1"] == 1.0) & (df["q9"] == 1.0) & ((df["q7"] == 1.0) | (df["q8"] == 1.0))).astype(float)
    return df

def rule_platform_broad(df: pd.DataFrame) -> pd.DataFrame:
    """Platform-broad: HATE = q1 ∧ q9 ∧ ( q2 ∧ (any(q3..q8) ∨ q10) )."""
    any_mechanism = (
        (df["q3"] == 1.0) | (df["q4"] == 1.0) | (df["q5"] == 1.0) |
        (df["q6"] == 1.0) | (df["q7"] == 1.0) | (df["q8"] == 1.0)
    )
    df["pred"] = (
        (df["q1"] == 1.0) & (df["q9"] == 1.0) &
        (df["q2"] == 1.0) & (any_mechanism | (df["q10"] == 1.0))
    ).astype(float)
    return df

def rule_discrimination_only(df: pd.DataFrame) -> pd.DataFrame:
    """Discrimination/exclusion: HATE = q1 ∧ q2 ∧ q9 ∧ q6."""
    df["pred"] = ((df["q1"] == 1.0) & (df["q2"] == 1.0) & (df["q9"] == 1.0) & (df["q6"] == 1.0)).astype(float)
    return df

def rule_dehuman_slur(df: pd.DataFrame) -> pd.DataFrame:
    """Slur/dehumanization core: HATE = q1 ∧ q2 ∧ q9 ∧ (q3 ∨ q4)."""
    df["pred"] = (
        (df["q1"] == 1.0) & (df["q2"] == 1.0) & (df["q9"] == 1.0) &
        ((df["q3"] == 1.0) | (df["q4"] == 1.0))
    ).astype(float)
    return df

def rule_severity_override(df: pd.DataFrame) -> pd.DataFrame:
    """Severity override: HATE = q1 ∧ q9 ∧ ( (q7 ∨ q8) ∨ (q2 ∧ any(q3..q6)) )."""
    any_mid = (
        (df["q3"] == 1.0) | (df["q4"] == 1.0) | (df["q5"] == 1.0) | (df["q6"] == 1.0)
    )
    df["pred"] = (
        (df["q1"] == 1.0) & (df["q9"] == 1.0) &
        (((df["q7"] == 1.0) | (df["q8"] == 1.0)) | ((df["q2"] == 1.0) & any_mid))
    ).astype(float)
    return df

# -----------------------------
# Ablation Rules (Binary)
# -----------------------------
def rule_core_no_q9(df: pd.DataFrame) -> pd.DataFrame:
    """Ablation: remove q9 gate. HATE = q1 ∧ q2 ∧ any(q3..q8)."""
    any_mechanism = (
        (df["q3"] == 1.0) | (df["q4"] == 1.0) | (df["q5"] == 1.0) |
        (df["q6"] == 1.0) | (df["q7"] == 1.0) | (df["q8"] == 1.0)
    )
    df["pred"] = ((df["q1"] == 1.0) & (df["q2"] == 1.0) & any_mechanism).astype(float)
    return df

def rule_core_no_q2(df: pd.DataFrame) -> pd.DataFrame:
    """Ablation: remove q2 gate. HATE = q1 ∧ q9 ∧ any(q3..q8)."""
    any_mechanism = (
        (df["q3"] == 1.0) | (df["q4"] == 1.0) | (df["q5"] == 1.0) |
        (df["q6"] == 1.0) | (df["q7"] == 1.0) | (df["q8"] == 1.0)
    )
    df["pred"] = ((df["q1"] == 1.0) & (df["q9"] == 1.0) & any_mechanism).astype(float)
    return df

def rule_q9_strong_override(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ablation: keep q9, but allow strong cues to bypass it.
    HATE = q1 ∧ q2 ∧ ( (q9 ∧ any(q3..q8)) ∨ strong(q3,q4,q7,q8) ).
    """
    any_mechanism = (
        (df["q3"] == 1.0) | (df["q4"] == 1.0) | (df["q5"] == 1.0) |
        (df["q6"] == 1.0) | (df["q7"] == 1.0) | (df["q8"] == 1.0)
    )
    strong = (
        (df["q3"] == 1.0) | (df["q4"] == 1.0) | (df["q7"] == 1.0) | (df["q8"] == 1.0)
    )
    df["pred"] = (
        (df["q1"] == 1.0) & (df["q2"] == 1.0) &
        (((df["q9"] == 1.0) & any_mechanism) | strong)
    ).astype(float)
    return df

def rule_core_q2_implied(df: pd.DataFrame) -> pd.DataFrame:
    """q2 is required unless hostility is implied by strong cues (q3/q4/q7/q8)."""
    any_mech = (
        (df["q3"] == 1.0) | (df["q4"] == 1.0) | (df["q5"] == 1.0) |
        (df["q6"] == 1.0) | (df["q7"] == 1.0) | (df["q8"] == 1.0)
    )
    implied_hostility = (
        (df["q2"] == 1.0) | (df["q3"] == 1.0) | (df["q4"] == 1.0) |
        (df["q7"] == 1.0) | (df["q8"] == 1.0)
    )
    df["pred"] = ((df["q1"] == 1.0) & (df["q9"] == 1.0) & any_mech & implied_hostility).astype(float)
    return df

def rule_core_evidence2(df: pd.DataFrame) -> pd.DataFrame:
    """Require at least 2 supporting mechanisms (except for severity q7/q8)."""
    mech_cols = ["q3", "q4", "q5", "q6", "q7", "q8"]
    mech_count = df[mech_cols].sum(axis=1)
    severe = (df["q7"] == 1.0) | (df["q8"] == 1.0)
    df["pred"] = (
        (df["q1"] == 1.0) & (df["q9"] == 1.0) & (df["q2"] == 1.0) &
        ((mech_count >= 2) | severe)
    ).astype(float)
    return df

def rule_core_weighted_evidence2(df: pd.DataFrame) -> pd.DataFrame:
    """Weighted evidence: strong cues count more than weak cues (binary, train-free)."""
    strong = (df["q3"] == 1.0).astype(float) + (df["q4"] == 1.0).astype(float) + (df["q7"] == 1.0).astype(float) + (df["q8"] == 1.0).astype(float)
    weak = (df["q5"] == 1.0).astype(float) + (df["q6"] == 1.0).astype(float)

    score = 2.0 * strong + 1.0 * weak

    # Hostility is required only when there is no strong cue
    hostility_ok = (df["q2"] == 1.0) | (strong > 0)

    df["pred"] = (
        (df["q9"] == 1.0) &
        ((df["q1"] == 1.0) | (df["q3"] == 1.0)) &  # optional: allow slur to imply protected group
        hostility_ok &
        (score >= 2.0)
    ).astype(float)
    return df

def rule_core_only_q1q2q9(df: pd.DataFrame) -> pd.DataFrame:
    """Ablation: remove mechanism requirement. HATE = q1 ∧ q2 ∧ q9."""
    df["pred"] = ((df["q1"] == 1.0) & (df["q2"] == 1.0) & (df["q9"] == 1.0)).astype(float)
    return df

def rule_core_only_q1q9(df: pd.DataFrame) -> pd.DataFrame:
    """Ablation: keep only q1 and q9. HATE = q1 ∧ q9."""
    df["pred"] = ((df["q1"] == 1.0) & (df["q9"] == 1.0)).astype(float)
    return df

def rule_core_no_q1(df: pd.DataFrame) -> pd.DataFrame:
    """Ablation: remove q1 gate. HATE = q2 ∧ q9 ∧ any(q3..q8)."""
    any_mech = ((df["q3"]==1.0)|(df["q4"]==1.0)|(df["q5"]==1.0)|
                (df["q6"]==1.0)|(df["q7"]==1.0)|(df["q8"]==1.0))
    df["pred"] = ((df["q2"]==1.0) & (df["q9"]==1.0) & any_mech).astype(float)
    return df

def rule_core_no_q1q2(df: pd.DataFrame) -> pd.DataFrame:
    """Ablation: remove q1 and q2 gates. HATE = q9 ∧ any(q3..q8)."""
    any_mech = ((df["q3"]==1.0)|(df["q4"]==1.0)|(df["q5"]==1.0)|
                (df["q6"]==1.0)|(df["q7"]==1.0)|(df["q8"]==1.0))
    df["pred"] = ((df["q9"]==1.0) & any_mech).astype(float)
    return df

# Registry of available rules
RULES: Dict[str, Callable] = {
    "common_core": rule_common_core,
    "legal_narrow": rule_legal_narrow,
    "platform_broad": rule_platform_broad,
    "discrimination_only": rule_discrimination_only,
    "dehuman_slur": rule_dehuman_slur,
    "severity_override": rule_severity_override,
    # Ablations
    "core_no_q9": rule_core_no_q9,
    "core_no_q2": rule_core_no_q2,
    "q9_strong_override": rule_q9_strong_override,
    "core_q2_implied": rule_core_q2_implied,
    "core_evidence2": rule_core_evidence2,
    "core_weighted_evidence2": rule_core_weighted_evidence2,
    "core_only_q1q2q9": rule_core_only_q1q2q9,
    "core_only_q1q9": rule_core_only_q1q9,
    "core_no_q1": rule_core_no_q1,
    "core_no_q1q2": rule_core_no_q1q2,
}

ABLATION_RULES = [
    "core_no_q9",
    "core_no_q2",
    "q9_strong_override",
    "core_q2_implied",
    "core_evidence2",
    "core_weighted_evidence2",
    "core_only_q1q2q9",
    "core_only_q1q9",
    "core_no_q1",
    "core_no_q1q2",
]

# -----------------------------
# Helpers
# -----------------------------
def load_split(version: str, dataset: str, split: str, datasets_root: str) -> pd.DataFrame:
    answers_root = os.path.join(datasets_root, version, dataset, split)
    fixed = os.path.join(answers_root, "answers_fixed.csv")
    raw = os.path.join(answers_root, "answers.csv")
    csv_path = fixed if os.path.exists(fixed) else raw
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing split '{split}' for dataset '{dataset}': {csv_path}")
    return pd.read_csv(csv_path)

def _to_binary_series(s: pd.Series) -> pd.Series:
    """Convert a column to binary {0.0, 1.0} robustly."""
    # If numeric, preserve it
    if pd.api.types.is_numeric_dtype(s):
        return (s.fillna(0.0) > 0.5).astype(float)

    # Otherwise parse text values
    t = s.astype(str).str.strip().str.lower()
    # Common affirmative tokens
    yes = t.isin(["yes", "y", "true", "1", "si", "sí"])
    no = t.isin(["no", "n", "false", "0"])
    # Unknowns -> 0.0 by default
    out = pd.Series(np.zeros(len(s), dtype=float), index=s.index)
    out[yes] = 1.0
    out[no] = 0.0
    return out

def normalize_questions(df: pd.DataFrame, question_cols: List[str]) -> pd.DataFrame:
    """Normalize q1..q10 into float binaries without destroying pre-binarized columns."""
    for c in question_cols:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = _to_binary_series(df[c])
    return df

# -----------------------------
# Baseline rates from predictions.csv
# -----------------------------
_BASELINE_RATE_CACHE: Dict[tuple, Dict[str, float]] = {}

def _parse_binary_series_allow_nan(s: pd.Series) -> pd.Series:
    """
    Parse a series into {0.0, 1.0} with NaN for unknown/unparseable values.
    This is used for predictions/labels coming from predictions.csv.
    """
    if pd.api.types.is_numeric_dtype(s):
        # Keep NaNs, threshold numeric values
        return pd.to_numeric(s, errors="coerce").apply(lambda x: np.nan if pd.isna(x) else (1.0 if x > 0.5 else 0.0))

    t = s.astype(str).str.strip().str.lower()

    # Treat common NA tokens as NaN
    na_tokens = {"na", "n/a", "nan", "none", "", "null"}
    is_na = t.isin(na_tokens)

    pos_tokens = {"1", "yes", "y", "true", "hate", "hateful", "toxic", "positive"}
    neg_tokens = {"0", "no", "n", "false", "non-hate", "nonhate", "not_hate", "negative", "neutral"}

    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[t.isin(pos_tokens)] = 1.0
    out[t.isin(neg_tokens)] = 0.0
    out[is_na] = np.nan
    return out

def _compute_rates_from_predictions_csv(path: str, pred_col: str, label_col: str) -> Dict[str, float]:
    """
    Compute pred_pos_rate and label_pos_rate from a predictions CSV.

    Rows whose *prediction* cannot be parsed are counted as negative rather than
    dropped, matching how the F1 metrics score them
    (src/direct_prompting/scoring.py). Dropping them would compute the predicted
    positive rate over a different, non-randomly selected subset than the one the
    F1 is computed on, so the two halves of the trade-off plot would not describe
    the same evaluation. Only rows with an unparseable *label* are dropped, since
    those carry no ground truth.
    """
    df = pd.read_csv(path)

    if pred_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Missing columns in {path}. Expected pred='{pred_col}', label='{label_col}'. Got: {list(df.columns)}")

    pred = _parse_binary_series_allow_nan(df[pred_col])
    lab = _parse_binary_series_allow_nan(df[label_col])

    valid = ~lab.isna()
    if valid.sum() == 0:
        return {"pred_pos_rate": np.nan, "label_pos_rate": np.nan, "parse_rate": np.nan}

    parse_rate = float(pred[valid].notna().mean())
    pred = pred[valid].fillna(0.0).astype(float)
    lab = lab[valid].astype(float)

    return {
        "pred_pos_rate": float(pred.mean()),
        "label_pos_rate": float(lab.mean()),
        "parse_rate": parse_rate,
    }

def _get_baseline_rates(approach: str, model_name: str, eval_on: str, trained_on: str = None,
                        method: str = None, seed: int = DEFAULT_SEED) -> Dict[str, float]:
    """
    Cached access to rates for direct/checklist/supervised baselines.

    `seed` selects one replicate of the trained baselines; direct prompting is
    currently stored unseeded and ignores it.
    """
    key = (approach, model_name, method, trained_on, eval_on, seed)
    if key in _BASELINE_RATE_CACHE:
        return _BASELINE_RATE_CACHE[key]

    if approach == "direct":
        path = DIRECT_PRED_PATH.format(results_root=RESULTS_ROOT, model_name=model_name, eval_on=eval_on)
        rates = _compute_rates_from_predictions_csv(path, pred_col="prediction", label_col="label")

    elif approach == "checklist":
        path = CHECKLIST_PRED_PATH.format(results_root=RESULTS_ROOT, model_name=model_name, method=method,
                                          trained_on=trained_on, eval_on=eval_on, seed=seed)
        rates = _compute_rates_from_predictions_csv(path, pred_col="prediction", label_col="label")

    elif approach == "supervised":
        path = SUPERVISED_PRED_PATH.format(results_root=RESULTS_ROOT, model_name=model_name,
                                           trained_on=trained_on, eval_on=eval_on, seed=seed)
        # Supervised files use plural column names in your example
        rates = _compute_rates_from_predictions_csv(path, pred_col="predictions", label_col="labels")

    else:
        raise ValueError(f"Unknown baseline approach: {approach}")

    _BASELINE_RATE_CACHE[key] = rates
    return rates

def _baseline_rates_pivot(approach: str, metric: str, eval_datasets: List[str]) -> pd.DataFrame:
    """
    Build pivot table (index=model, columns=eval_on) for pred_pos_rate/label_pos_rate.
    For checklist/supervised, averages across trained_on != eval_on (OOD-like).
    """
    rows = []

    if approach == "direct":
        for model in MODELS:
            for eval_on in eval_datasets:
                try:
                    rates = _get_baseline_rates("direct", model, eval_on)
                    rows.append({"model_name": model, "eval_on": eval_on, metric: rates.get(metric, np.nan)})
                except (FileNotFoundError, ValueError):
                    continue

    elif approach == "checklist":
        for model in MODELS:
            for trained_on in TRAIN_DATASETS:
                for eval_on in eval_datasets:
                    if trained_on == eval_on:
                        continue
                    try:
                        rates = _get_baseline_rates("checklist", model, eval_on, trained_on=trained_on, method=CHECKLIST_BASELINE_METHOD)
                        rows.append({"model_name": model, "eval_on": eval_on, metric: rates.get(metric, np.nan)})
                    except (FileNotFoundError, ValueError):
                        continue

    elif approach == "supervised":
        for model in MODELS:
            for trained_on in TRAIN_DATASETS:
                for eval_on in eval_datasets:
                    if trained_on == eval_on:
                        continue
                    try:
                        rates = _get_baseline_rates("supervised", model, eval_on, trained_on=trained_on)
                        rows.append({"model_name": model, "eval_on": eval_on, metric: rates.get(metric, np.nan)})
                    except (FileNotFoundError, ValueError):
                        continue
    else:
        raise ValueError(f"Unknown approach: {approach}")

    if not rows:
        return pd.DataFrame(index=MODELS, columns=eval_datasets, dtype=float)

    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="model_name", columns="eval_on", values=metric, aggfunc="mean")
    return pivot

def compute_extra_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute precision/recall and rates (positive class = 1)."""
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "pred_pos_rate": float(y_pred.mean()) if len(y_pred) else 0.0,
        "label_pos_rate": float(y_true.mean()) if len(y_true) else 0.0,
    }

def eval_df(df: pd.DataFrame, pred_col: str = "pred", label_col: str = "label") -> Dict[str, float]:
    """Evaluate using project metrics + extra diagnostics."""
    base = compute_metrics(df[label_col], df[pred_col])  # keeps compatibility (accuracy/f1)
    extra = compute_extra_binary_metrics(df[label_col].to_numpy(), df[pred_col].to_numpy())
    base.update(extra)
    return base

def _format_and_save(df: pd.DataFrame, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, sep=";", decimal=",")
    print(f"✓ Saved -> {out_path}")



def _load_baseline_summary_rows(metrics: List[str]) -> pd.DataFrame:
    summary = pd.read_csv(SUMMARY_PATH)
    keep_cols = ["approach", "method", "model_name", "eval_on", "trained_on"] + metrics
    for c in keep_cols:
        if c not in summary.columns:
            summary[c] = np.nan

    rows = []

    direct = summary[summary["approach"] == "direct"].copy()
    if not direct.empty:
        direct["approach_name"] = "direct"
        rows.append(direct[keep_cols + ["approach_name"]])

    checklist = summary[(summary["approach"] == "checklist") & (summary["method"] == CHECKLIST_BASELINE_METHOD)].copy()
    if not checklist.empty:
        checklist = checklist[checklist["trained_on"] != checklist["eval_on"]]
        checklist["approach_name"] = "checklist"
        rows.append(checklist[keep_cols + ["approach_name"]])

    supervised = summary[summary["approach"] == "supervised"].copy()
    if not supervised.empty:
        supervised = supervised[supervised["trained_on"] != supervised["eval_on"]]
        supervised["approach_name"] = "supervised"
        rows.append(supervised[keep_cols + ["approach_name"]])

    if not rows:
        return pd.DataFrame(columns=keep_cols + ["approach_name"])

    out = pd.concat(rows, ignore_index=True)

    # summary.csv may not contain baseline rates. Recover them from predictions.csv.
    needs_pred_rate = "pred_pos_rate" in metrics
    needs_label_rate = "label_pos_rate" in metrics
    if needs_pred_rate or needs_label_rate:
        for idx, row in out.iterrows():
            pred_missing = ("pred_pos_rate" not in out.columns) or pd.isna(row.get("pred_pos_rate", np.nan))
            label_missing = ("label_pos_rate" not in out.columns) or pd.isna(row.get("label_pos_rate", np.nan))

            if not (pred_missing or label_missing):
                continue

            try:
                rates = _get_baseline_rates(
                    approach=row["approach_name"],
                    model_name=row["model_name"],
                    eval_on=row["eval_on"],
                    trained_on=row.get("trained_on", None),
                    method=row.get("method", None),
                )
                if needs_pred_rate:
                    out.at[idx, "pred_pos_rate"] = rates.get("pred_pos_rate", np.nan)
                if needs_label_rate:
                    out.at[idx, "label_pos_rate"] = rates.get("label_pos_rate", np.nan)
            except (FileNotFoundError, ValueError):
                # Keep NaN when a baseline prediction file/columns are unavailable.
                continue

    return out

def _aggregate_baselines_by_group(metrics: List[str]) -> pd.DataFrame:
    df = _load_baseline_summary_rows(metrics)
    if df.empty:
        return pd.DataFrame(columns=["approach", "model_group", "dataset"] + metrics)

    # Keep a single approach column to avoid duplicated labels in groupby.
    if "approach" in df.columns:
        df = df.drop(columns=["approach"])
    df = df.rename(columns={"model_name": "model", "eval_on": "dataset", "approach_name": "approach"})
    df["model_group"] = df["model"].map(MODEL_TO_GROUP)
    df = df[df["model_group"].notna()].copy()

    grouped = (
        df.groupby(["approach", "model_group", "dataset"], as_index=False)[metrics]
          .mean(numeric_only=True)
    )
    return grouped

def _aggregate_rules_by_group(rule_results: Dict[str, pd.DataFrame], metrics: List[str]) -> pd.DataFrame:
    rows = []
    for rule_name, results_df in rule_results.items():
        needed = ["model", "dataset"] + [m for m in metrics if m in results_df.columns]
        if len(needed) <= 2:
            continue

        r = results_df[needed].copy()
        r["approach"] = rule_name
        r["model_group"] = r["model"].map(MODEL_TO_GROUP)
        r = r[r["model_group"].notna()].copy()
        rows.append(r)

    if not rows:
        return pd.DataFrame(columns=["approach", "model_group", "dataset"] + metrics)

    full = pd.concat(rows, ignore_index=True)
    grouped = (
        full.groupby(["approach", "model_group", "dataset"], as_index=False)[metrics]
            .mean(numeric_only=True)
    )
    return grouped

def _pivot_group_metric(long_df: pd.DataFrame, metric: str, datasets: List[str]) -> pd.DataFrame:
    if long_df.empty or metric not in long_df.columns:
        return pd.DataFrame(columns=datasets)

    pivot = long_df.pivot_table(
        index=["model_group", "approach"],
        columns="dataset",
        values=metric,
        aggfunc="mean",
    )

    for ds in datasets:
        if ds not in pivot.columns:
            pivot[ds] = np.nan
    pivot = pivot[datasets]

    if isinstance(pivot.index, pd.MultiIndex):
        ordered_idx = []
        available = set(pivot.index.tolist())
        for g in GROUP_ORDER:
            for approach in pivot.index.get_level_values(1).unique().tolist():
                key = (g, approach)
                if key in available:
                    ordered_idx.append(key)
        extra = [idx for idx in pivot.index.tolist() if idx not in ordered_idx]
        pivot = pivot.reindex(ordered_idx + extra)

    return pivot

def _build_group_level_long(rule_results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    core_metrics = ["f1", "accuracy", "precision", "recall", "pred_pos_rate", "label_pos_rate"]
    baseline_long = _aggregate_baselines_by_group(core_metrics)
    rule_long = _aggregate_rules_by_group(rule_results, core_metrics)

    long_df = pd.concat([baseline_long, rule_long], ignore_index=True)
    if long_df.empty:
        return long_df

    long_df["spb"] = long_df["pred_pos_rate"] - long_df["label_pos_rate"]
    return long_df

def save_r1_metrics_outputs(group_long: pd.DataFrame, metrics_dir: str, datasets: List[str]) -> None:
    r1_dir = os.path.join(metrics_dir, "r1_metrics_by_size")
    os.makedirs(r1_dir, exist_ok=True)
    for metric in ["f1", "accuracy", "recall", "precision"]:
        table = _pivot_group_metric(group_long, metric=metric, datasets=datasets)
        out_path = os.path.join(r1_dir, f"{metric}.csv")
        _format_and_save(table, out_path)

def save_r2_rates_outputs(group_long: pd.DataFrame, metrics_dir: str, datasets: List[str]) -> None:
    r2_dir = os.path.join(metrics_dir, "r2_rates_by_size")
    os.makedirs(r2_dir, exist_ok=True)

    for metric in ["pred_pos_rate", "label_pos_rate", "spb"]:
        table = _pivot_group_metric(group_long, metric=metric, datasets=datasets)
        out_path = os.path.join(r2_dir, f"{metric}.csv")
        _format_and_save(table, out_path)

    direction_df = group_long[["model_group", "approach", "dataset", "spb"]].copy()
    direction_df["spb_direction"] = np.where(
        direction_df["spb"] > 0,
        "over-flagging",
        np.where(direction_df["spb"] < 0, "under-flagging", "balanced"),
    )
    _format_and_save(direction_df, os.path.join(r2_dir, "spb_direction.csv"))

def save_r3_ablations_outputs(group_long: pd.DataFrame, metrics_dir: str) -> None:
    r3_dir = os.path.join(metrics_dir, "r3_ablations")
    os.makedirs(r3_dir, exist_ok=True)

    cols = ["model_group", "approach", "dataset", "f1", "accuracy", "precision", "recall", "pred_pos_rate", "label_pos_rate", "spb"]
    ablations_df = group_long[group_long["approach"].isin(ABLATION_RULES)].copy()
    ablations_df = ablations_df[cols].sort_values(["approach", "model_group", "dataset"])
    _format_and_save(ablations_df, os.path.join(r3_dir, "gates_q9_q2_by_size.csv"))

    core = group_long[group_long["approach"] == "common_core"][ ["model_group", "dataset", "f1", "accuracy", "precision", "recall", "pred_pos_rate", "spb"] ].copy()
    if not core.empty:
        core = core.rename(columns={
            "f1": "core_f1",
            "accuracy": "core_accuracy",
            "precision": "core_precision",
            "recall": "core_recall",
            "pred_pos_rate": "core_pred_pos_rate",
            "spb": "core_spb",
        })

        merged = ablations_df.merge(core, on=["model_group", "dataset"], how="left")
        merged["delta_f1_vs_core"] = merged["f1"] - merged["core_f1"]
        merged["delta_accuracy_vs_core"] = merged["accuracy"] - merged["core_accuracy"]
        merged["delta_precision_vs_core"] = merged["precision"] - merged["core_precision"]
        merged["delta_recall_vs_core"] = merged["recall"] - merged["core_recall"]
        merged["delta_pred_pos_rate_vs_core"] = merged["pred_pos_rate"] - merged["core_pred_pos_rate"]
        merged["delta_spb_vs_core"] = merged["spb"] - merged["core_spb"]
        _format_and_save(merged, os.path.join(r3_dir, "gates_q9_q2_delta_vs_common_core.csv"))

def add_approach_to_data(summary, approach_filter, datasets, metric, all_data):
    data = summary[approach_filter] if isinstance(approach_filter, pd.Series) else summary[summary["approach"] == approach_filter]
    if "trained_on" in data.columns:
        data = data[data["trained_on"] != data["eval_on"]]
    pivot = data.pivot_table(index="model_name", columns="eval_on", values=metric, aggfunc="mean")
    approach_name = approach_filter if isinstance(approach_filter, str) else data["approach"].iloc[0]
    for model in MODELS:
        if model in pivot.index:
            row = {"model": model, "approach": approach_name}
            for dataset in datasets:
                row[dataset] = pivot.loc[model, dataset] if dataset in pivot.columns else np.nan
            all_data.append(row)

def build_results_table(rule_results: Dict[str, pd.DataFrame], metric="f1"):
    """Build final table combining existing approaches and new rule results."""
    summary = pd.read_csv(SUMMARY_PATH)
    datasets = summary["eval_on"].unique().tolist()
    all_data = []

    # 1) Add existing approaches from summary.csv when available
    if metric in summary.columns:
        add_approach_to_data(summary, (summary["approach"] == "checklist") & (summary["method"] == "baseline"), datasets, metric, all_data)
        add_approach_to_data(summary, "supervised", datasets, metric, all_data)
        add_approach_to_data(summary, "direct", datasets, metric, all_data)

    # 2) For rate metrics, compute baselines from predictions.csv (even if summary lacks them)
    if metric in ["pred_pos_rate", "label_pos_rate"]:
        for approach in ["direct", "checklist", "supervised"]:
            pivot = _baseline_rates_pivot(approach, metric=metric, eval_datasets=datasets)
            for model in MODELS:
                if model in pivot.index:
                    row = {"model": model, "approach": approach}
                    for ds in datasets:
                        row[ds] = pivot.loc[model, ds] if ds in pivot.columns else np.nan
                    all_data.append(row)

    # 3) Add rule-based results (computed in this script)
    for rule_name, results_df in rule_results.items():
        if metric not in results_df.columns:
            continue
        pivot = results_df.pivot_table(index="model", columns="dataset", values=metric, aggfunc="mean")
        for model in MODELS:
            if model in pivot.index:
                row = {"model": model, "approach": rule_name}
                for dataset in datasets:
                    row[dataset] = pivot.loc[model, dataset] if dataset in pivot.columns else np.nan
                all_data.append(row)

    result = pd.DataFrame(all_data).set_index(["model", "approach"])[datasets]
    return result.reindex(MODELS, level=0)

def main():
    # The baseline loaders read the module-level SUMMARY_PATH, which --summary rebinds.
    global SUMMARY_PATH

    parser = argparse.ArgumentParser(description="Train-free checklist evaluation (policy rules + diagnostics)")
    parser.add_argument("--output", type=str, default=f"{RULE_METRICS_ROOT}/tables/train_free_comparison.csv")
    parser.add_argument("--details", type=str, default=f"{RULE_METRICS_ROOT}/tables/train_free_rule_details.csv",
                        help="Per-rule detailed metrics (accuracy/f1/precision/recall/rates).")
    parser.add_argument("--metric", type=str, default="f1",
                        choices=["accuracy", "f1", "precision", "recall", "pred_pos_rate", "label_pos_rate"],
                        help="Metric to use in final comparison table.")
    parser.add_argument("--rules", type=str, default="all",
                        help="Comma-separated list of rules to run, or 'all'.")
    parser.add_argument("--summary", type=str, default=SUMMARY_PATH,
                        help="Path to the consolidated baseline summary CSV (see scripts/misc/create_summary.py).")
    parser.add_argument("--metrics_root", type=str, default=RULE_METRICS_ROOT,
                        help="Root folder where R1/R2/R3 outputs by model size will be created.")
    args = parser.parse_args()

    # Bind the module-level summary path so the loaders below read the requested file.
    SUMMARY_PATH = args.summary

    version = "v2"
    datasets = ["ethos", "hatecheck", "measuring_hate_speech", "hatexplain", "stormfront"]
    datasets_root = os.path.join(ARTIFACTS_ROOT, "checklist")
    question_cols = [f"q{i}" for i in range(1, 11)]

    # Select rules
    if args.rules.strip().lower() == "all":
        selected_rules = list(RULES.keys())
    else:
        selected_rules = [r.strip() for r in args.rules.split(",") if r.strip()]
        missing = [r for r in selected_rules if r not in RULES]
        if missing:
            raise ValueError(f"Unknown rules: {missing}. Available: {list(RULES.keys())}")

    # Evaluate all rules
    rule_results = {}
    details_rows = []

    for rule_name in selected_rules:
        rule_func = RULES[rule_name]
        print(f"\nEvaluating rule: {rule_name}")
        results = []

        for dataset in datasets:
            for model in MODELS:
                print(f"  {model} on {dataset}...")
                split_df = load_split(f"version={version}_model={model}", dataset, "test", datasets_root)
                split_df = normalize_questions(split_df, question_cols)
                split_df = rule_func(split_df.copy())
                metrics = eval_df(split_df)
                metrics.update({"dataset": dataset, "model": model, "rule": rule_name})
                results.append(metrics)
                details_rows.append(metrics)

        results_df = pd.DataFrame(results)
        rule_results[rule_name] = results_df

        # Print per-model averages with diagnostics
        cols = [c for c in ["accuracy", "f1", "precision", "recall", "pred_pos_rate", "label_pos_rate"] if c in results_df.columns]
        print(f"  {rule_name} summary:\n{results_df.groupby('model')[cols].mean()}")

    # Save detailed rule diagnostics
    details_df = pd.DataFrame(details_rows)
    os.makedirs(os.path.dirname(args.details), exist_ok=True)
    details_df.to_csv(args.details, index=False)
    print(f"\n✓ Rule details saved to: {args.details} (rows={len(details_df)})")

    # Build final comparison table
    print(f"\nBuilding final table with metric: {args.metric}")
    final_table = build_results_table(rule_results, metric=args.metric)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    final_table.to_csv(args.output, sep=";", decimal=",")
    print(f"\n✓ Saved to: {args.output}\nShape: {final_table.shape}\n{final_table.head(20)}")

    # Build and save grouped-by-size outputs for results section (R1, R2, R3)
    group_long = _build_group_level_long(rule_results)
    if group_long.empty:
        print("\n! No grouped data available for R1/R2/R3 exports.")
    else:
        save_r1_metrics_outputs(group_long, metrics_dir=args.metrics_root, datasets=datasets)
        save_r2_rates_outputs(group_long, metrics_dir=args.metrics_root, datasets=datasets)
        save_r3_ablations_outputs(group_long, metrics_dir=args.metrics_root)

    # os.makedirs(os.path.dirname(args.condensed_output), exist_ok=True)
    # condensed_table.to_csv(args.condensed_output, sep=";", decimal=",")
    # print(f"\n✓ Condensed top-{args.topk} mean table saved to: {args.condensed_output}")
    # print(f"Shape: {condensed_table.shape}\n{condensed_table.head(20)}")

if __name__ == "__main__":
    main()
