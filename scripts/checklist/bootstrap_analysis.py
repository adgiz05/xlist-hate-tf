#!/usr/bin/env python3
"""Bootstrap CIs, class-conditional error rates and paired tests for the R2 revision.

Answers three reviewer requests from the predictions already on disk, with no
new training:

* uncertainty on every reported number (R2 comment 4);
* precision/recall/FPR/FNR/confusion matrices reported separately, since false
  positives and false negatives carry different costs (R1 comment 13);
* the prevalence gap kept distinct from calibration (R3 comment 4).

Three CSVs are written to ``<train_free_results>/r2/``:

``per_cell_metrics.csv``
    One row per (model, dataset, approach, trained_on) run: point estimates and
    bootstrap CIs for every metric, plus raw confusion counts.

``group_metrics.csv``
    One row per (model_group, dataset, approach) -- the granularity of Table 3.
    Each entry averages the runs the table averages, and the CI is *fixed
    effects*: only the test examples are resampled, so the interval describes
    "the mean of these runs on a resampled test set". ``config_sd`` reports the
    spread across the averaged runs separately; that is the stability claim, and
    it is deliberately not folded into the CI, because the group with the fewest
    models has only two and a random-effects interval over two models would not
    be credible.

``paired_tests.csv``
    Paired comparisons at group granularity over shared resamples: each rule vs
    Supervised, each rule vs xList-Hate, and Common-Core vs each other rule.
    Holm correction is applied within each (model_group, dataset, family);
    uncorrected p-values are kept so any other scope can be recomputed.

``mcnemar_tests.csv``
    McNemar's exact test, which needs two concrete prediction vectors and so is
    reported per run rather than on group averages: every rule against every
    baseline run of the same model. It tests whether the error *patterns* differ
    (an accuracy-flavoured statement), and complements the F1 bootstrap rather
    than replacing it.

Bootstrap resamples are shared across every approach within a dataset, which is
what makes the comparisons paired.
"""
import os
import sys
import argparse
import importlib.util
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.direct_prompting.scoring import recover_verdict, is_refusal
from src.utils.bootstrap import (
    to_cells, cell_counts, metrics_from_counts, bootstrap_indices,
    _counts_over_resamples, mcnemar, METRIC_NAMES, DEFAULT_N_BOOT, DEFAULT_ALPHA,
)
from src.utils.paths import (
    ARTIFACTS_ROOT, RESULTS_ROOT, ANALYSIS_ROOT, DEFAULT_SEED,
    checklist_version_key, supervised_predictions, decision_tree_predictions,
    direct_prompting_predictions,
)


# Reuse the rule definitions and answer handling from the evaluation script so
# that predictions here are identical to the ones behind the reported tables.
def _load_train_free_module():
    path = os.path.join(project_root, "scripts", "checklist", "train_free_checklist_eval.py")
    spec = importlib.util.spec_from_file_location("_train_free_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TF = _load_train_free_module()

VERSION = "v2"
QUESTION_COLS = [f"q{i}" for i in range(1, 11)]

# `load_split` joins <root>/<version_key>/<dataset>/<split>, so its root is the
# directory that holds the version keys, not the artifacts root itself.
CHECKLIST_ROOT = os.path.join(ARTIFACTS_ROOT, "checklist")

MODELS = list(TF.MODELS)
MODEL_GROUPS = dict(TF.MODEL_GROUPS)
MODEL_TO_GROUP = dict(TF.MODEL_TO_GROUP)
GROUP_ORDER = list(TF.GROUP_ORDER)

DATASETS = ["ethos", "hatecheck", "hatexplain", "measuring_hate_speech", "stormfront"]
# Datasets a baseline can have been trained on.
TRAIN_DATASETS = list(TF.TRAIN_DATASETS)
CHECKLIST_METHOD = TF.CHECKLIST_BASELINE_METHOD

# The four policies reported in the paper, in table order.
RULES = {
    "Common-Core": TF.rule_common_core,
    "Legal-Narrow": TF.rule_legal_narrow,
    "Platform-Broad": TF.rule_platform_broad,
    "Severity-Override": TF.rule_severity_override,
}

DEFAULT_RULE = "Common-Core"
SUPERVISED = "Supervised"
XLIST = "xList-Hate"
# The baseline supplies ten in-context exemplars with rationales, so it is
# reported as Few-Shot CoT rather than as a zero-shot condition.
DIRECT = "Few-Shot CoT"

# Comparison families. Correction is applied within each family.
FAMILIES = {
    "rule_vs_supervised": [(r, SUPERVISED) for r in RULES],
    "rule_vs_xlist": [(r, XLIST) for r in RULES],
    "rule_vs_direct": [(r, DIRECT) for r in RULES],
    "core_vs_rules": [("Common-Core", r) for r in RULES if r != "Common-Core"],
}

# Metrics kept as bootstrap replicates (needed for group-level CIs).
REPLICATE_METRICS = ("f1", "accuracy", "fpr", "fnr", "prevalence_gap", "recall_pos", "precision_pos")


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------
def load_rule_predictions(model: str, dataset: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Rule predictions and labels for one (model, dataset), from checklist answers."""
    df = TF.load_split(checklist_version_key(VERSION, model), dataset, "test", CHECKLIST_ROOT)
    df = TF.normalize_questions(df, QUESTION_COLS)
    y = df["label"].to_numpy()
    preds = {}
    for name, fn in RULES.items():
        preds[name] = fn(df.copy())["pred"].to_numpy().astype(int)
    return preds, y


def _read_predictions(path: str, pred_col: str,
                      label_col: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """Predictions, labels and the fraction of predictions that parsed.

    Unparseable predictions are counted as negative rather than dropped.  Under
    direct prompting a model sometimes fails to emit a verdict at all, and the
    two alternatives are both worse: dropping those rows scores each model on a
    different, non-randomly selected subset, and mapping them to a sentinel
    class silently turns the macro average into a three-class average.  Mapping
    them to the negative class keeps every method on the same examples and
    matches how the checklist pipeline already treats unknown answers
    (`_to_binary_series`).  `coverage` is returned so the failure rate is
    reported rather than hidden.
    """
    df = pd.read_csv(path)
    pred = TF._parse_binary_series_allow_nan(df[pred_col])
    label = TF._parse_binary_series_allow_nan(df[label_col])
    coverage = float(pred.notna().mean())
    keep = label.notna()
    return (pred[keep].fillna(0.0).to_numpy().astype(int),
            label[keep].to_numpy().astype(int),
            coverage)


def _read_rationales(path: str) -> dict:
    """example_id -> response text, tolerating the legacy unquoted format."""
    if not os.path.isfile(path):
        return {}
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(df.columns[:2]) == ["example_id", "rationale"]:
            return dict(zip(df["example_id"], df["rationale"]))
    except pd.errors.ParserError:
        pass
    records, current, cid = {}, [], None
    with open(path, newline="") as f:
        next(f)
        for line in f:
            head, sep, rest = line.partition(",")
            if sep and head and all(c.isalnum() or c in "-_." for c in head):
                if cid is not None:
                    records[cid] = "\n".join(current)
                cid, current = head, [rest.rstrip("\n")]
            else:
                current.append(line.rstrip("\n"))
    if cid is not None:
        records[cid] = "\n".join(current)
    return records


def _read_prompting_predictions(path: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """Predictions, labels and answer rate for a prompting run, with recovery.

    Identical in policy to `_read_predictions`, with one addition: a response
    that carried no well-formed answer tag but whose whole text reduces to
    "Yes" or "No" is counted as that verdict rather than as a failure to answer.
    A model that is not shown the tag format often answers correctly and ignores
    the tag, and scoring those rows as negative measures format compliance
    rather than classification.

    This is the rule `scripts/direct/prompting_ablation_analysis.py` already
    applies, and it is adopted here so that the same runs are not reported with
    two different numbers in Table 3 and Table 5. It changes only the prompting
    baseline: every other approach emits a structured answer and has nothing to
    recover. Rows that remain unreadable, refusals included, still count as the
    negative class, for the reasons given in `_read_predictions`.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rationales = None
    preds, answered = [], 0
    for row in df.itertuples(index=False):
        if row.prediction in ("Yes", "No"):
            preds.append(1 if row.prediction == "Yes" else 0)
            answered += 1
            continue
        if rationales is None:
            rationales = _read_rationales(
                os.path.join(os.path.dirname(path), "rationales.csv"))
        verdict = recover_verdict(rationales.get(str(row.example_id), ""))
        if verdict is not None:
            preds.append(verdict)
            answered += 1
            continue
        preds.append(0)
    label = TF._parse_binary_series_allow_nan(df["label"])
    keep = label.notna().to_numpy()
    pred = np.asarray(preds, dtype=int)
    coverage = float(answered / len(df)) if len(df) else 0.0
    return pred[keep], label[keep].to_numpy().astype(int), coverage


def load_baseline_runs(model: str, dataset: str, seed: int) -> List[dict]:
    """Every baseline run available for one (model, dataset).

    Trained baselines contribute one run per source dataset, restricted to
    ``trained_on != eval_on`` to keep the comparison out-of-domain, exactly as
    the reported tables do. Direct prompting contributes a single run.
    """
    runs = []

    path = direct_prompting_predictions(model, dataset)
    if os.path.isfile(path):
        pred, label, cov = _read_prompting_predictions(path)
        runs.append({"approach": DIRECT, "trained_on": None, "pred": pred,
                     "label": label, "coverage": cov})

    for trained_on in TRAIN_DATASETS:
        if trained_on == dataset:
            continue

        path = decision_tree_predictions(VERSION, model, CHECKLIST_METHOD, trained_on, dataset, seed)
        if os.path.isfile(path):
            pred, label, cov = _read_predictions(path, "prediction", "label")
            runs.append({"approach": XLIST, "trained_on": trained_on, "pred": pred,
                         "label": label, "coverage": cov})

        path = supervised_predictions(model, trained_on, dataset, seed)
        if os.path.isfile(path):
            pred, label, cov = _read_predictions(path, "predictions", "labels")
            runs.append({"approach": SUPERVISED, "trained_on": trained_on, "pred": pred,
                         "label": label, "coverage": cov})

    return runs


# ---------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------
def _ci(reps: np.ndarray, alpha: float) -> Tuple[float, float]:
    lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def analyse_dataset(dataset: str, seed: int, n_boot: int, boot_seed: int,
                    alpha: float):
    """Per-cell metrics, group aggregates, paired tests, McNemar tests, and the
    group-level bootstrap replicates (needed to interval the mean over
    benchmarks, since that requires one resample of every test set per
    replicate)."""
    per_cell, group_rows, paired_rows, mcnemar_rows = [], [], [], []

    # runs[approach] -> list of (label_for_config, cells)
    runs: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    indices = None
    y_ref = None

    for model in MODELS:
        group = MODEL_TO_GROUP.get(model)
        if group is None:
            continue
        try:
            rule_preds, y = load_rule_predictions(model, dataset)
        except FileNotFoundError:
            print(f"  [skip] no checklist answers for {model}/{dataset}")
            continue

        if indices is None:
            y_ref = y
            indices = bootstrap_indices(len(y), n_boot, boot_seed)
            print(f"  n={len(y)}, {n_boot} replicates")
        if len(y) != len(y_ref):
            raise ValueError(f"{model}/{dataset}: length {len(y)} != {len(y_ref)}")

        entries = [{"approach": name, "trained_on": None, "pred": p, "label": y,
                    "coverage": 1.0}
                   for name, p in rule_preds.items()]
        entries += load_baseline_runs(model, dataset, seed)

        for entry in entries:
            pred, label = entry["pred"], entry["label"]
            if len(pred) != len(y_ref):
                print(f"  [skip] {model}/{dataset}/{entry['approach']}: "
                      f"length {len(pred)} != {len(y_ref)}")
                continue
            if not np.array_equal(label, y_ref):
                print(f"  [skip] {model}/{dataset}/{entry['approach']}: labels disagree")
                continue

            cells = to_cells(pred, label)
            counts = cell_counts(cells)
            point = metrics_from_counts(counts)
            # Computed once here and reused for the group aggregation below.
            all_reps = metrics_from_counts(_counts_over_resamples(cells, indices))
            reps = {m: all_reps[m] for m in REPLICATE_METRICS}

            row = {"dataset": dataset, "model": model, "model_group": group,
                   "approach": entry["approach"], "trained_on": entry["trained_on"],
                   "seed": seed, "n": int(len(pred)), "n_boot": n_boot,
                   "parse_coverage": float(entry.get("coverage", 1.0))}
            for m in METRIC_NAMES:
                row[m] = float(point[m])
                if m in REPLICATE_METRICS:
                    lo, hi = _ci(reps[m], alpha)
                    row[f"{m}_ci_low"], row[f"{m}_ci_high"] = lo, hi
                    row[f"{m}_se"] = float(reps[m].std(ddof=1))
            for k in ("tn", "fp", "fn", "tp"):
                row[k] = int(point[k])
            per_cell.append(row)

            config = f"{model}" + (f"|{entry['trained_on']}" if entry["trained_on"] else "")
            runs.setdefault((group, entry["approach"]), []).append(
                {"config": config, "model": model, "trained_on": entry["trained_on"],
                 "pred": pred, "reps": reps, "coverage": float(entry.get("coverage", 1.0)),
                 "points": {m: float(point[m]) for m in REPLICATE_METRICS}})

    if indices is None:
        return per_cell, group_rows, paired_rows, mcnemar_rows, group_reps, {}

    # ---- restrict each group to models common to every approach ----
    # A paired difference between two averages is only meaningful if both
    # averages are taken over the same models. Whenever an approach is missing a
    # model for this dataset, that model is dropped from every approach in the
    # group, so all cells of a column aggregate the same set.
    for group in GROUP_ORDER:
        approaches = {a for (g, a) in runs if g == group}
        if not approaches:
            continue
        per_approach = {a: {c["model"] for c in runs[(group, a)]} for a in approaches}
        common = set.intersection(*per_approach.values())
        dropped = set.union(*per_approach.values()) - common
        if dropped:
            print(f"  [{group}] restricting to models present for every approach; "
                  f"dropped {sorted(dropped)}")
            for a in approaches:
                runs[(group, a)] = [c for c in runs[(group, a)] if c["model"] in common]
                if not runs[(group, a)]:
                    del runs[(group, a)]

    # ---- group-level fixed-effects aggregation ----
    # Replicates of the *average over runs*, on shared resamples.
    group_reps: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    for (group, approach), configs in runs.items():
        averaged = {m: np.mean(np.stack([c["reps"][m] for c in configs]), axis=0)
                    for m in REPLICATE_METRICS}
        per_config_points = {m: [c["points"][m] for c in configs] for m in REPLICATE_METRICS}
        group_reps[(group, approach)] = averaged

        row = {"dataset": dataset, "model_group": group, "approach": approach,
               "n_configs": len(configs),
               "n_models": len({c["model"] for c in configs}),
               "models": ";".join(sorted({c["model"] for c in configs})),
               "configs": ";".join(sorted(c["config"] for c in configs)),
               "seed": seed, "n": int(len(y_ref)), "n_boot": n_boot,
               "parse_coverage": float(np.mean([c["coverage"] for c in configs]))}
        for m in REPLICATE_METRICS:
            pts = np.array(per_config_points[m])
            lo, hi = _ci(averaged[m], alpha)
            row[m] = float(pts.mean())
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = lo, hi
            row[f"{m}_se"] = float(averaged[m].std(ddof=1))
            # Spread across the averaged runs: the stability claim, reported
            # separately rather than folded into the interval above.
            row[f"{m}_config_sd"] = float(pts.std(ddof=1)) if len(pts) > 1 else 0.0
        group_rows.append(row)

    # ---- paired comparisons ----
    for group in GROUP_ORDER:
        for family, pairs in FAMILIES.items():
            family_rows = []
            for a, b in pairs:
                ka, kb = (group, a), (group, b)
                if ka not in group_reps or kb not in group_reps:
                    continue
                diff = group_reps[ka]["f1"] - group_reps[kb]["f1"]
                lo, hi = _ci(diff, alpha)
                p_raw = 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())
                p_raw = min(1.0, max(p_raw, 1.0 / n_boot))

                family_rows.append({
                    "dataset": dataset, "model_group": group, "family": family,
                    "approach_a": a, "approach_b": b,
                    "f1_a": float(np.mean(group_reps[ka]["f1"])),
                    "f1_b": float(np.mean(group_reps[kb]["f1"])),
                    "diff": float(np.mean(diff)),
                    "diff_ci_low": lo, "diff_ci_high": hi,
                    "diff_se": float(diff.std(ddof=1)),
                    "p_raw": float(p_raw),
                    "significant_ci": bool(lo > 0 or hi < 0),
                    "seed": seed, "n_boot": n_boot,
                })

            # Holm within this (group, dataset, family)
            order = np.argsort([r["p_raw"] for r in family_rows])
            k = len(family_rows)
            running = 0.0
            for rank, i in enumerate(order):
                adj = min(1.0, (k - rank) * family_rows[i]["p_raw"])
                running = max(running, adj)  # Holm is monotone in rank
                family_rows[i]["p_holm"] = running
                family_rows[i]["significant_holm"] = bool(running < alpha)
            paired_rows.extend(family_rows)

    # ---- McNemar, per concrete pair of prediction vectors ----
    # Needs two actual vectors, so it is run per (model, baseline run) rather
    # than on the group averages: each rule against each baseline of the same
    # model, on that model's own predictions.
    by_model: Dict[Tuple[str, str], List[dict]] = {}
    for (group, approach), configs in runs.items():
        for c in configs:
            by_model.setdefault((group, c["model"]), []).append({**c, "approach": approach})

    for (group, model), entries in by_model.items():
        rules = [e for e in entries if e["approach"] in RULES]
        baselines = [e for e in entries if e["approach"] not in RULES]
        # Rule-vs-baseline, plus the default policy against the other rules so
        # that every family in FAMILIES has a McNemar counterpart.
        pairs = [(r, b) for r in rules for b in baselines]
        pairs += [(r, o) for r in rules if r["approach"] == DEFAULT_RULE
                  for o in rules if o["approach"] != DEFAULT_RULE]
        for r, b in pairs:
            if True:
                res = mcnemar(r["pred"], b["pred"], y_ref)
                mcnemar_rows.append({
                    "dataset": dataset, "model_group": group, "model": model,
                    "approach_a": r["approach"], "approach_b": b["approach"],
                    "trained_on_b": b["trained_on"],
                    "b_only_a_correct": res["b"], "c_only_b_correct": res["c"],
                    "n_discordant": res["n_discordant"],
                    "p_value": res["p_value"], "significant": res["significant"],
                    "exact": res["exact"], "seed": seed,
                })

    return per_cell, group_rows, paired_rows, mcnemar_rows, group_reps


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT,
                        help="Directory for the output CSVs.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Training seed of the baselines to analyse.")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT,
                        help="Bootstrap replicates.")
    parser.add_argument("--boot-seed", type=int, default=12345,
                        help="Seed for the resampling itself (shared across approaches).")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help="Significance level; CIs are 1-alpha.")
    parser.add_argument("--datasets", type=str, default=",".join(DATASETS),
                        help="Comma-separated datasets to analyse.")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    all_cells, all_groups, all_paired, all_mcnemar = [], [], [], []
    reps_by_dataset: Dict[str, Dict[Tuple[str, str], Dict[str, np.ndarray]]] = {}
    for dataset in datasets:
        print(f"[{dataset}]")
        cells, groups, paired, mc, reps = analyse_dataset(
            dataset, args.seed, args.n_boot, args.boot_seed, args.alpha)
        all_cells += cells
        all_groups += groups
        all_paired += paired
        all_mcnemar += mc
        reps_by_dataset[dataset] = reps
        print(f"  {len(cells)} runs, {len(groups)} group aggregates, "
              f"{len(paired)} comparisons, {len(mc)} McNemar tests")

    # ---- mean over benchmarks, with its own interval ----
    # Test sets are disjoint, so averaging one resample of each per replicate
    # gives a valid bootstrap distribution for the mean.
    mean_rows = []
    group_df = pd.DataFrame(all_groups)
    keys = sorted({k for reps in reps_by_dataset.values() for k in reps})
    for group, approach in keys:
        present = [d for d in datasets
                   if (group, approach) in reps_by_dataset.get(d, {})]
        if len(present) < len(datasets):
            print(f"Skipping mean for {group}/{approach}: only {len(present)} "
                  f"of {len(datasets)} benchmarks available")
            continue
        row = {"model_group": group, "approach": approach,
               "n_datasets": len(present), "seed": args.seed, "n_boot": args.n_boot}
        for m in REPLICATE_METRICS:
            stacked = np.stack([reps_by_dataset[d][(group, approach)][m]
                                for d in present])
            reps = stacked.mean(axis=0)
            lo, hi = _ci(reps, args.alpha)
            sub = group_df[(group_df.model_group == group) &
                           (group_df.approach == approach)]
            row[m] = float(sub[m].mean())
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = lo, hi
            row[f"{m}_se"] = float(reps.std(ddof=1))
            row[f"{m}_config_sd"] = float(sub[f"{m}_config_sd"].mean())
        mean_rows.append(row)

    for name, rows in [("per_cell_metrics", all_cells),
                       ("mean_metrics", mean_rows),
                       ("group_metrics", all_groups),
                       ("paired_tests", all_paired),
                       ("mcnemar_tests", all_mcnemar)]:
        path = os.path.join(args.out_dir, f"{name}.csv")
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
