#!/usr/bin/env python3
import os
import sys
import argparse
import joblib
import yaml
import pandas as pd
import numpy as np
import optuna
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from typing import List, Dict, Tuple
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.utils.compute_metrics import compute_metrics
from src.utils.paths import DEFAULT_SEED, seed_key

# ---------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_split(version: str, dataset: str, split: str, datasets_root: str) -> pd.DataFrame:
    """
    Load a split CSV located at:
    runs/artifacts/checklist/{version}/{dataset}/{split}/answers.csv
    """
    answers_root = os.path.join(datasets_root, version, dataset, split)
    if os.path.exists(os.path.join(answers_root, "answers_fixed.csv")):
        csv_path = os.path.join(answers_root, "answers_fixed.csv")
    else:
        csv_path = os.path.join(answers_root, "answers.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing split '{split}' for dataset '{dataset}': {csv_path}")
    return pd.read_csv(csv_path)


def normalize_questions(df: pd.DataFrame, question_cols: List[str]) -> pd.DataFrame:
    """
    Convert q* columns from 'Yes' to 1.0 and others/NaN to 0.0.
    Ensures all expected question_cols exist (missing ones are filled with 0.0).
    """
    # Create any missing question columns as NaN (will become 0.0)
    for c in question_cols:
        if c not in df.columns:
            df[c] = np.nan

    for c in question_cols:
        df[c] = (df[c].astype(str).str.lower().eq("yes")).astype(float)
        df[c] = df[c].fillna(0.0)

    return df


def build_predictions_payload(
    clf: DecisionTreeClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    example_ids: pd.Series
) -> List[Dict]:
    """
    Return a list of dicts: {example_id, prediction, confidence, label}
    where confidence is the probability of the predicted class.
    """
    y_pred = clf.predict(X)

    # Use predict_proba if available (DecisionTreeClassifier provides it)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)
        conf = probs[np.arange(len(y_pred)), y_pred]
    else:
        conf = np.ones_like(y_pred, dtype=float)

    rows: List[Dict] = []
    for i in range(len(y_pred)):
        # Keep original example_id if present; fallback to index
        eid = example_ids.iloc[i] if "example_id" in X.columns or example_ids is not None else i
        # Normalize types for YAML friendliness
        eid_out = int(eid) if (isinstance(eid, (int, np.integer)) or str(eid).isdigit()) else str(eid)
        label_out = int(y.iloc[i]) if isinstance(y.iloc[i], (int, np.integer, np.bool_)) else int(y.iloc[i])

        rows.append({
            "example_id": eid_out,
            "prediction": int(y_pred[i]),
            "confidence": float(conf[i]),
            "label": label_out,
        })
    return rows


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Decision Tree on one dataset and evaluate on selected datasets (test splits only)."
    )

    parser.add_argument("--name", required=True, type=str,
                        help="Root directory containing checklist data.")

    # LLM + dataset args
    parser.add_argument("--version", required=True, type=str,
                        help="LLM version folder under 'runs/artifacts/checklist/'.")
    parser.add_argument("--train-dataset", required=True, type=str,
                        help="Dataset to train the decision tree on (train split).")
    parser.add_argument("--eval-datasets", required=True, type=str,
                        help="Comma-separated list of datasets to evaluate (test split only).")
    parser.add_argument("--datasets-root", required=True, type=str,
                        help="Root directory containing checklist data.")
    parser.add_argument("--out-base", required=True, type=str,
                        help="Base output directory for results.")

    # Decision tree parameters
    parser.add_argument("--max-depth", type=int, default=None,
                        help="Maximum depth of the decision tree.")
    parser.add_argument("--min-weight-fraction-leaf", type=float, default=0.0,
                        help="The minimum weighted fraction of the sum total of weights required to be at a leaf node.")
        
    # Hyperoptimization
    parser.add_argument("--use-optuna", action="store_true", default=False,
                        help="Whether to use Optuna for hyperparameter optimization.")
    parser.add_argument("--optuna-trials", type=int, default=100,
                        help="Number of Optuna trials if hyperparameter optimization is enabled.")
    parser.add_argument("--use-all-datasets-validation", action="store_true", default=False,
                        help="Whether to use all datasets for validation during hyperparameter optimization.")

    # Reproducibility
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed for tree fitting and Optuna sampling. Also keys the output directory.")

    return parser.parse_args()

# ---------------------------------------------------------------------
# DecisionTreeClassifier optimizer
# ---------------------------------------------------------------------
def optimize_tree(X_train, y_train, X_val, y_val, optuna_trials: int = 100,
                  seed: int = DEFAULT_SEED):
    # Optuna objective
    def objective(trial: optuna.Trial) -> float:
        """Optimize DecisionTree hyperparameters for ROC-AUC."""
        # Suggest hyperparameters
        params = {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "max_depth": trial.suggest_int("max_depth", 2, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 50),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50),
            "max_features": trial.suggest_categorical(
                "max_features",
                [None, "sqrt", "log2"]
            ),
        }

        # Create and train the model
        clf = DecisionTreeClassifier(
            **params,
            random_state=seed
        )
        clf.fit(X_train, y_train)

        # Evaluate on validation set
        y_probs = clf.predict_proba(X_val)[:, 1]
        roc_auc = roc_auc_score(y_val, y_probs)
        return roc_auc

    # Optuna study. The sampler is seeded so that hyperparameter search is a
    # reproducible function of `seed` rather than an uncontrolled source of variance.
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=optuna_trials)

    best_params = study.best_params
    best_params["random_state"] = seed  # Ensure reproducibility

    return DecisionTreeClassifier(**best_params).fit(X_train, y_train)

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    args = parse_args()
    version = args.version
    train_dataset = args.train_dataset
    eval_datasets = [d.strip() for d in args.eval_datasets.split(",") if d.strip()]

    # Output root
    root_out = os.path.join(args.out_base, version, args.name, train_dataset, seed_key(args.seed))
    ensure_dir(root_out)

    # ----------------------
    # Train on train split
    # ----------------------
    df_train = load_split(version, train_dataset, "train", args.datasets_root)

    # Detect q* columns from the training data
    question_cols = [c for c in df_train.columns if c.startswith("q")]
    if not question_cols:
        raise ValueError("No question columns (starting with 'q') found in training data.")

    # Normalize training questions
    df_train = normalize_questions(df_train, question_cols)

    # Features/labels
    X_train = df_train[question_cols]
    y_train = df_train["label"]

    # Train the decision tree
    if args.use_optuna:
        # Prepare validation data
        if args.use_all_datasets_validation:
            # Combine all eval datasets for validation
            val_dfs = []
            for ds in ["measuring_hate_speech", "hatexplain", "stormfront"]:
                df_tmp = load_split(version, ds, "validation", args.datasets_root)
                df_tmp = normalize_questions(df_tmp, question_cols)
                val_dfs.append(df_tmp)
            df_val_combined = pd.concat(val_dfs, ignore_index=True)
            X_val = df_val_combined[question_cols]
            y_val = df_val_combined["label"]
        else:
            # Use only the validation split of the training dataset
            df_val = load_split(version, train_dataset, "validation", args.datasets_root)
            df_val = normalize_questions(df_val, question_cols)
            X_val = df_val[question_cols]
            y_val = df_val["label"]

        # Optimize hyperparameters
        clf = optimize_tree(X_train, y_train, X_val, y_val,
                            optuna_trials=args.optuna_trials, seed=args.seed)
    else:
        # Train with provided parameters
        clf = DecisionTreeClassifier(max_depth=args.max_depth, min_weight_fraction_leaf=args.min_weight_fraction_leaf, random_state=args.seed)
        clf = clf.fit(X_train, y_train)
    # Save model
    joblib.dump(clf, os.path.join(root_out, "decision_tree.pkl"))

    # ----------------------
    # Evaluate on requested test splits (only test)
    # ----------------------
    aggregated_results: Dict[str, Dict[str, float]] = {}

    for ds in eval_datasets:
        df_test = load_split(version, ds, "test", args.datasets_root)

        # Keep original example_id if present; fall back to index
        example_ids = df_test["example_id"] if "example_id" in df_test.columns else df_test.index.to_series()

        # Normalize to the training question columns (fill missing with 0.0)
        df_test = normalize_questions(df_test, question_cols)

        X_test = df_test[question_cols]
        y_test = df_test["label"]

        # Metrics
        try:
            y_pred = clf.predict(X_test)
        except Exception as e:
            print(f"Error during prediction on dataset '{ds}': {e}")
            continue
        probs = clf.predict_proba(X_test)[:, 1]
        
        metrics = compute_metrics(y_pred, y_test, probs=probs)
        aggregated_results[ds] = metrics

        # Predictions payload (with confidence)
        preds = build_predictions_payload(clf, X_test, y_test, example_ids)

        # Per-eval-dataset folder: out/.../{version}/{train_dataset}/{eval_dataset}
        ds_out = os.path.join(root_out, ds)
        ensure_dir(ds_out)

        # results.yaml
        with open(os.path.join(ds_out, "results.yaml"), "w") as f:
            yaml.safe_dump(metrics, f, sort_keys=False)

        # predictions.csv
        preds_df = pd.DataFrame(preds)
        preds_df.to_csv(os.path.join(ds_out, "predictions.csv"), index=False)

    # ----------------------
    # args.yaml (arguments + final model params)
    # ----------------------
    args_yaml = {
        "args": {
            "version": version,
            "train_dataset": train_dataset,
            "eval_datasets": eval_datasets,
            "seed": args.seed,
        },
        "model_params": clf.get_params(),
    }
    with open(os.path.join(root_out, "args.yaml"), "w") as f:
        yaml.safe_dump(args_yaml, f, sort_keys=False)

    # ----------------------
    # results.yaml (aggregated metrics for all evaluated datasets)
    # ----------------------
    with open(os.path.join(root_out, "results.yaml"), "w") as f:
        yaml.safe_dump(aggregated_results, f, sort_keys=False)

    print(f"Done. Outputs written to: {root_out}")

if __name__ == "__main__":
    main()
