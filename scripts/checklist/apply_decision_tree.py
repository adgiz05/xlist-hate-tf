#!/usr/bin/env python3
"""Apply an already-fitted xList-Hate tree to further evaluation datasets.

The aggregator is fitted on English checklist answers and is a function of the
ten binary answers alone, so it can be applied to a new language without
retraining -- which is precisely the property the cross-lingual evaluation is
testing. What it cannot do is fit itself again: re-running the trainer with the
new datasets in ``--eval-datasets`` would rewrite the published seed-42 trees,
so this script loads ``decision_tree.pkl`` and only predicts.

Outputs land in the same layout the trainer uses, so
``decision_tree_predictions()`` finds them and the downstream analyses need no
special case.

    uv run scripts/checklist/apply_decision_tree.py --eval-datasets mhc_english,mhc_hindi
"""
import os
import sys
import argparse
import importlib.util

import yaml
import joblib
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.compute_metrics import compute_metrics
from src.utils.paths import (
    ARTIFACTS_ROOT, DEFAULT_SEED, checklist_version_key,
    decision_tree_run_dir, decision_tree_predictions,
)

_spec = importlib.util.spec_from_file_location(
    "_tree_trainer", os.path.join(current_dir, "train_checklist_decision_tree.py"))
TT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TT)

VERSION = "v2"
CHECKLIST_ROOT = os.path.join(ARTIFACTS_ROOT, "checklist")
MODELS = ["llama3-1b", "llama3-3b", "gemma3-4b", "mistral-7b",
          "llama3-8b", "gemma3-12b", "mistral-24b", "gemma3-27b"]
TRAIN_DATASETS = ["hatexplain", "measuring_hate_speech", "stormfront"]
METHOD = "baseline"
QUESTION_COLS = [f"q{i}" for i in range(1, 11)]


def apply_one(model: str, trained_on: str, eval_on: str, seed: int,
              method: str, overwrite: bool) -> dict:
    run_dir = decision_tree_run_dir(VERSION, model, method, trained_on, seed)
    tree_path = os.path.join(run_dir, "decision_tree.pkl")
    if not os.path.isfile(tree_path):
        return {"status": "no tree"}

    out_path = decision_tree_predictions(VERSION, model, method, trained_on,
                                         eval_on, seed)
    if os.path.isfile(out_path) and not overwrite:
        return {"status": "exists"}

    version_key = checklist_version_key(VERSION, model)
    try:
        df = TT.load_split(version_key, eval_on, "test", CHECKLIST_ROOT)
    except FileNotFoundError:
        return {"status": "no answers"}

    clf = joblib.load(tree_path)
    # The fitted tree carries the column order it was trained on; reusing it
    # keeps the features aligned even if the answers file orders them
    # differently or omits one.
    cols = list(getattr(clf, "feature_names_in_", QUESTION_COLS))
    df = TT.normalize_questions(df, cols)

    example_ids = (df["example_id"] if "example_id" in df.columns
                   else df.index.to_series())
    X = df[cols]
    y = df["label"]

    y_pred = clf.predict(X)
    probs = clf.predict_proba(X)[:, 1]
    metrics = compute_metrics(y_pred, y, probs=probs)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(TT.build_predictions_payload(clf, X, y, example_ids)).to_csv(
        out_path, index=False)
    with open(os.path.join(os.path.dirname(out_path), "results.yaml"), "w") as f:
        yaml.safe_dump(metrics, f, sort_keys=False)

    return {"status": "written", "f1": metrics.get("f1"),
            "n": int(len(df)), "pred_prevalence": float(np.mean(y_pred))}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-datasets", required=True,
                        help="Comma-separated datasets to score, by artifact "
                             "directory name (e.g. mhc_hindi).")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--train-datasets", default=",".join(TRAIN_DATASETS))
    parser.add_argument("--method", default=METHOD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true",
                        help="Rewrite predictions that already exist.")
    args = parser.parse_args()

    evals = [d.strip() for d in args.eval_datasets.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    trains = [t.strip() for t in args.train_datasets.split(",") if t.strip()]

    tally = {}
    for model in models:
        for trained_on in trains:
            for eval_on in evals:
                r = apply_one(model, trained_on, eval_on, args.seed,
                              args.method, args.overwrite)
                tally[r["status"]] = tally.get(r["status"], 0) + 1
                if r["status"] == "written":
                    print(f"  {model:13} {trained_on[:12]:13}-> {eval_on:15} "
                          f"f1={r['f1']:.3f} pred_prev={r['pred_prevalence']:.3f}")

    print("\n" + ", ".join(f"{v} {k}" for k, v in sorted(tally.items())))


if __name__ == "__main__":
    main()
