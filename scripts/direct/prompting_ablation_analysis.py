#!/usr/bin/env python3
"""Analyse the prompting-strategy ablation: the unsupervised ladder.

Compares, on the same examples and over shared bootstrap resamples:

    Zero-Shot      no exemplars
    Few-Shot       10 exemplars, bare answers
    Few-Shot CoT   10 exemplars with rationales (the baseline reported in Table 3)
    Policy-Prompt  Few-Shot CoT plus the Common-Core criterion stated in prose
    Common-Core    the checklist decomposition with the same criterion as a rule

The last two are the point of the exercise: the same decision criterion is handed
to the model as prose in one case and applied as an explicit rule over checklist
answers in the other.

Every condition is parsed identically. A response that carries no answer tag but
reduces to a bare "Yes"/"No" counts as that verdict, because otherwise the
zero-shot condition measures format compliance rather than classification (it
loses roughly three quarters of its answers). This is applied to all conditions,
including the published one, so that the ladder is not confounded by parser
strictness; the caption should note that the Few-Shot CoT figure can therefore
differ slightly from Table 3, which does not recover.

Outputs, under ``<train_free_results>/r2/``:

``prompting_ablation_cells.csv``    one row per (condition, model, dataset)
``prompting_ablation_groups.csv``   one row per (condition, model_group, dataset)
``prompting_ablation_paired.csv``   each rung of the ladder against the previous one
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

from src.direct_prompting.scoring import recover_verdict, is_refusal
from src.utils.bootstrap import (
    to_cells, cell_counts, metrics_from_counts, bootstrap_indices,
    _counts_over_resamples, METRIC_NAMES, DEFAULT_N_BOOT, DEFAULT_ALPHA,
)
from src.utils.paths import (
    ARTIFACTS_ROOT, ANALYSIS_ROOT, checklist_version_key, prompt_ablation_dir,
)

# Reuse the rule definitions and answer handling of the main evaluation script.
_spec = importlib.util.spec_from_file_location(
    "_tf_eval", os.path.join(project_root, "scripts", "checklist", "train_free_checklist_eval.py"))
TF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TF)

VERSION = "v2"
CHECKLIST_ROOT = os.path.join(ARTIFACTS_ROOT, "checklist")
QUESTION_COLS = [f"q{i}" for i in range(1, 11)]

MODELS = list(TF.MODELS)
MODEL_TO_GROUP = dict(TF.MODEL_TO_GROUP)
GROUP_ORDER = list(TF.GROUP_ORDER)
DATASETS = ["ethos", "hatecheck", "hatexplain", "measuring_hate_speech", "stormfront"]

# The ladder, in order. Each entry is (display name, kind, key).
LADDER = [
    ("Zero-Shot", "prompt", "zero_shot"),
    ("Few-Shot", "prompt", "few_shot"),
    ("Few-Shot CoT", "prompt", "few_shot_cot"),
    ("Policy-Prompt", "prompt", "policy"),
    ("Common-Core", "rule", "rule_common_core"),
]
LADDER_NAMES = [name for name, _, _ in LADDER]

REPLICATE_METRICS = ("f1", "accuracy", "fpr", "fnr", "prevalence_gap")


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------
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


def load_prompt_condition(condition: str, model: str, dataset: str, recover: bool):
    """Predictions, labels and answer-source counts for one prompting condition."""
    run_dir = prompt_ablation_dir(condition, model, dataset)
    path = os.path.join(run_dir, "predictions.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.empty:
        return None

    rationales = None
    preds, sources = [], []
    for row in df.itertuples(index=False):
        prediction = row.prediction
        if prediction in ("Yes", "No"):
            preds.append(1 if prediction == "Yes" else 0)
            sources.append("tag")
            continue
        # `answer_source` is present in runs produced after the parser fix; for the
        # published run it is derived here, without touching that run's files.
        if recover:
            if rationales is None:
                rationales = _read_rationales(os.path.join(run_dir, "rationales.csv"))
            text = rationales.get(str(row.example_id), "")
            verdict = recover_verdict(text)
            if verdict is not None:
                preds.append(verdict)
                sources.append("recovered")
                continue
            sources.append("refusal" if is_refusal(text) else "unreadable")
        else:
            sources.append("unanswered")
        preds.append(0)  # an unanswered row counts as the negative class

    labels = df["label"].astype(int).to_numpy()
    counts = {k: sources.count(k) for k in
              ("tag", "recovered", "refusal", "unreadable", "unanswered")}
    return np.array(preds), labels, counts


def load_rule(rule_key: str, model: str, dataset: str):
    """Predictions and labels for one train-free rule, from the checklist answers."""
    try:
        df = TF.load_split(checklist_version_key(VERSION, model), dataset, "test",
                           CHECKLIST_ROOT)
    except FileNotFoundError:
        return None
    df = TF.normalize_questions(df, QUESTION_COLS)
    fn = getattr(TF, rule_key)
    pred = fn(df.copy())["pred"].to_numpy().astype(int)
    return pred, df["label"].to_numpy().astype(int), {}


# ---------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------
def analyse(n_boot: int, boot_seed: int, alpha: float, recover: bool):
    cells, groups, paired = [], [], []

    for dataset in DATASETS:
        indices, y_ref = None, None
        # runs[(group, name)] -> list of dicts with replicates
        runs = {}

        for model in MODELS:
            group = MODEL_TO_GROUP.get(model)
            if group is None:
                continue
            for name, kind, key in LADDER:
                loaded = (load_prompt_condition(key, model, dataset, recover)
                          if kind == "prompt" else load_rule(key, model, dataset))
                if loaded is None:
                    continue
                pred, labels, src = loaded

                if y_ref is None:
                    y_ref = labels
                    indices = bootstrap_indices(len(labels), n_boot, boot_seed)
                if len(pred) != len(y_ref) or not np.array_equal(labels, y_ref):
                    print(f"  [skip] {dataset}/{model}/{name}: examples do not align")
                    continue

                cell_arr = to_cells(pred, labels)
                point = metrics_from_counts(cell_counts(cell_arr))
                reps = metrics_from_counts(_counts_over_resamples(cell_arr, indices))

                n = len(pred)
                answered = src.get("tag", n) + src.get("recovered", 0)
                row = {"dataset": dataset, "model": model, "model_group": group,
                       "condition": name, "n": n, "n_boot": n_boot,
                       "answer_rate": (answered / n) if src else 1.0,
                       "tag_rate": src.get("tag", n) / n if src else 1.0,
                       "recovered_rate": src.get("recovered", 0) / n if src else 0.0,
                       "refusal_rate": src.get("refusal", 0) / n if src else 0.0,
                       "unreadable_rate": src.get("unreadable", 0) / n if src else 0.0}
                for m in METRIC_NAMES:
                    row[m] = float(point[m])
                    if m in REPLICATE_METRICS:
                        lo, hi = np.percentile(reps[m], [100*alpha/2, 100*(1-alpha/2)])
                        row[f"{m}_ci_low"], row[f"{m}_ci_high"] = float(lo), float(hi)
                for k in ("tn", "fp", "fn", "tp"):
                    row[k] = int(point[k])
                cells.append(row)

                runs.setdefault((group, name), []).append(
                    {"model": model,
                     "reps": {m: reps[m] for m in REPLICATE_METRICS},
                     "points": {m: float(point[m]) for m in REPLICATE_METRICS},
                     "rates": row})

        if indices is None:
            continue

        # Restrict each group to models present for every condition, so that a
        # difference between two rungs is not a difference in which models it
        # averages over.
        for group in GROUP_ORDER:
            names = {n for (g, n) in runs if g == group}
            if not names:
                continue
            per = {n: {c["model"] for c in runs[(group, n)]} for n in names}
            common = set.intersection(*per.values())
            dropped = set.union(*per.values()) - common
            if dropped:
                print(f"  [{dataset}/{group}] restricting to models common to every "
                      f"condition; dropped {sorted(dropped)}")
            for n in names:
                runs[(group, n)] = [c for c in runs[(group, n)] if c["model"] in common]
                if not runs[(group, n)]:
                    del runs[(group, n)]

        # Group aggregates (fixed effects: resample examples only).
        group_reps = {}
        for (group, name), configs in runs.items():
            averaged = {m: np.mean(np.stack([c["reps"][m] for c in configs]), axis=0)
                        for m in REPLICATE_METRICS}
            group_reps[(group, name)] = averaged
            row = {"dataset": dataset, "model_group": group, "condition": name,
                   "n_models": len(configs),
                   "models": ";".join(sorted(c["model"] for c in configs)),
                   "n": int(len(y_ref)), "n_boot": n_boot}
            for key in ("answer_rate", "tag_rate", "recovered_rate",
                        "refusal_rate", "unreadable_rate"):
                row[key] = float(np.mean([c["rates"][key] for c in configs]))
            for m in REPLICATE_METRICS:
                pts = np.array([c["points"][m] for c in configs])
                lo, hi = np.percentile(averaged[m], [100*alpha/2, 100*(1-alpha/2)])
                row[m] = float(pts.mean())
                row[f"{m}_ci_low"], row[f"{m}_ci_high"] = float(lo), float(hi)
                row[f"{m}_config_sd"] = float(pts.std(ddof=1)) if len(pts) > 1 else 0.0
            groups.append(row)

        # Each rung against the previous one, plus the contrast that matters:
        # the same criterion as prose versus as an explicit rule.
        # Consecutive rungs only. The contrast that motivates the ablation --
        # the same criterion as prose versus as an explicit rule -- is already the
        # last of these, so appending it again would duplicate the comparison and
        # add a spurious test to the Holm correction.
        steps = [(LADDER_NAMES[i], LADDER_NAMES[i-1]) for i in range(1, len(LADDER_NAMES))]
        for group in GROUP_ORDER:
            rows = []
            for a, b in steps:
                ka, kb = (group, a), (group, b)
                if ka not in group_reps or kb not in group_reps:
                    continue
                diff = group_reps[ka]["f1"] - group_reps[kb]["f1"]
                lo, hi = np.percentile(diff, [100*alpha/2, 100*(1-alpha/2)])
                p = 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())
                p = min(1.0, max(p, 1.0 / n_boot))
                rows.append({"dataset": dataset, "model_group": group,
                             "condition_a": a, "condition_b": b,
                             "f1_a": float(np.mean(group_reps[ka]["f1"])),
                             "f1_b": float(np.mean(group_reps[kb]["f1"])),
                             "diff": float(np.mean(diff)),
                             "diff_ci_low": float(lo), "diff_ci_high": float(hi),
                             "p_raw": float(p), "n_boot": n_boot,
                             "significant_ci": bool(lo > 0 or hi < 0)})
            # Holm within each (dataset, group) family of ladder steps.
            order = np.argsort([r["p_raw"] for r in rows])
            k, running = len(rows), 0.0
            for rank, i in enumerate(order):
                running = max(running, min(1.0, (k - rank) * rows[i]["p_raw"]))
                rows[i]["p_holm"] = running
                rows[i]["significant_holm"] = bool(running < alpha)
            paired.extend(rows)

    return cells, groups, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--boot-seed", type=int, default=12345)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--no-recover", action="store_true",
                        help="Score only well-formed answer tags, as the original "
                             "parser did. Kept for comparison; not the default, "
                             "because it makes the zero-shot condition measure "
                             "format compliance instead of classification.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cells, groups, paired = analyse(args.n_boot, args.boot_seed, args.alpha,
                                    recover=not args.no_recover)

    for name, rows in [("prompting_ablation_cells", cells),
                       ("prompting_ablation_groups", groups),
                       ("prompting_ablation_paired", paired)]:
        path = os.path.join(args.out_dir, f"{name}.csv")
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"wrote {path} ({len(rows)} rows)")

    if cells:
        have = pd.DataFrame(cells).groupby("condition").dataset.count().to_dict()
        expected = len(MODELS) * len(DATASETS)
        print("\ncoverage per condition (of "
              f"{expected} model x dataset runs):")
        for name in LADDER_NAMES:
            print(f"  {name:16} {have.get(name, 0):4}")


if __name__ == "__main__":
    main()
