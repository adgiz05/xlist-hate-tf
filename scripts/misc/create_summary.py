import sys
import os
import yaml
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from collections import defaultdict

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.paths import SUMMARY_PATH, RESULTS_ROOT, REPORTED_SEEDS

# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------
TRAIN_DATASETS = [
    'hatexplain',
    'measuring_hate_speech',
    'stormfront'
]

EVAL_DATASETS = [
    'hatexplain',
    'measuring_hate_speech',
    'stormfront',
    'ethos',
    'hatecheck',
]

MODELS = [
    'bert-base-uncased',
    'roberta-base',
    'deberta-v3-base',
    'modernbert-base',
    'mistral-7b',
    'mistral-24b',
    'gemma3-4b',
    'gemma3-12b',
    'gemma3-27b',
    'llama3-1b',
    'llama3-3b',
    'llama3-8b'
]

RESULTS_BASE_PATH = RESULTS_ROOT + '/'

CHECKLIST_RESULTS_PATH = os.path.join(
    RESULTS_BASE_PATH,
    'checklist_decision_tree/version=v2_model={model_name}/{method}/{trained_on}/seed={seed}/{eval_on}/results.yaml'
)

CHECKLIST_METHODS = [
    'baseline',
    'max_depth_3',
    'max_depth_5',
    'optuna',
    'optuna_all_datasets_validation'
]

DIRECT_PROMPTING_RESULTS_PATH = os.path.join(
    RESULTS_BASE_PATH,
    'direct_prompting/{model_name}/{eval_on}/results.yaml'
)

SUPERVISED_RESULTS_PATH = os.path.join(
    RESULTS_BASE_PATH,
    'supervised/{model_name}/{trained_on}/seed={seed}/test/{eval_on}/results.yaml'
)

# -------------------------------------------------------------------------
# Utility function
# -------------------------------------------------------------------------
def load_yaml(filepath: str):
    """
    Load YAML content from the given file path.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Missing YAML file: {filepath}")
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)
    
# -------------------------------------------------------------------------
# Load predictions
# -------------------------------------------------------------------------
def load_checklist_predictions(model_name, method, trained_on, eval_on, seed):
    path = CHECKLIST_RESULTS_PATH.format(
        model_name=model_name,
        method=method,
        trained_on=trained_on,
        eval_on=eval_on,
        seed=seed
    )
    results = load_yaml(path)

    return {
        "approach": "checklist",
        "model_name": model_name,
        "method": method,
        "trained_on": trained_on,
        "seed": seed,
        "eval_on": eval_on,
        "accuracy": results['accuracy'],
        "precision": results['precision'],
        "recall": results['recall'],
        "f1": results['f1'],
        "auc": results['auc'],
    }

def load_direct_predictions(model_name, eval_on):
    path = DIRECT_PROMPTING_RESULTS_PATH.format(
        model_name=model_name,
        eval_on=eval_on
    )
    results = load_yaml(path)

    return {
        "approach": "direct",
        "model_name": model_name,
        "method": None,
        "trained_on": None,
        "seed": None,
        "eval_on": eval_on,
        "accuracy": results['accuracy'],
        "precision": results['precision'],
        "recall": results['recall'],
        "f1": results['f1'],
        "auc": results['auc'],
    }


def load_supervised_predictions(model_name, trained_on, eval_on, seed):
    path = SUPERVISED_RESULTS_PATH.format(
        model_name=model_name,
        trained_on=trained_on,
        eval_on=eval_on,
        seed=seed
    )
    results = load_yaml(path)

    return {
        "approach": "supervised",
        "model_name": model_name,
        "method": None,
        "trained_on": trained_on,
        "seed": seed,
        "eval_on": eval_on,
        "accuracy": results['metrics']['accuracy'],
        "precision": results['metrics']['precision'],
        "recall": results['metrics']['recall'],
        "f1": results['metrics']['f1'],
        "auc": results['metrics']['auc'],
    }


# -------------------------------------------------------------------------
# Main logic
# -------------------------------------------------------------------------
def main(output_path: str):
    """
    Build a consolidated results DataFrame and write it as CSV.

    Args:
        output_path (str): Path where the summary CSV will be saved.
    """
    all_results = []

    # Checklist results
    for model_name in MODELS:
        for method in CHECKLIST_METHODS:
            for trained_on in TRAIN_DATASETS:
                for eval_on in EVAL_DATASETS:
                    for seed in REPORTED_SEEDS:
                        try:
                            result = load_checklist_predictions(
                                model_name, method, trained_on, eval_on, seed
                            )
                            all_results.append(result)
                        except FileNotFoundError:
                            print(f"Missing checklist results for {model_name}, {method}, "
                                  f"{trained_on}, {eval_on}, seed={seed}")
                            continue

    # Direct prompting results
    for model_name in MODELS:
        for eval_on in EVAL_DATASETS:
            try:
                result = load_direct_predictions(
                    model_name, eval_on
                )
                all_results.append(result)
            except FileNotFoundError:
                continue

    # Supervised results
    for model_name in MODELS:
        for trained_on in TRAIN_DATASETS:
            for eval_on in EVAL_DATASETS:
                for seed in REPORTED_SEEDS:
                    try:
                        result = load_supervised_predictions(
                            model_name, trained_on, eval_on, seed
                        )
                        all_results.append(result)
                    except FileNotFoundError:
                        continue

    # Create DataFrame and save as CSV
    df = pd.DataFrame(all_results)
    df.to_csv(output_path, index=False)
    print(f"Summary CSV saved to {output_path}")

# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate evaluation results into some folder."
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=SUMMARY_PATH,
        help="Path to the output CSV file."
    )

    args = parser.parse_args()
    main(args.output_path)
