"""Centralized filesystem layout for experiment artifacts and results.

Every directory produced by a *stochastic* run is keyed by the seed that
produced it, so that multi-seed runs coexist instead of overwriting each
other.  The seed key is placed immediately below the identity of the trained
object (model + training dataset), because that identity is what selects a
checkpoint while the seed only selects one replicate of it.

Layout::

    <results>/supervised/<model>/<trained_on>/seed=<S>/                      # adapter + tokenizer
    <results>/supervised/<model>/<trained_on>/seed=<S>/test/<eval_on>/predictions.csv
    <results>/checklist_decision_tree/version=<V>_model=<M>/<method>/<trained_on>/seed=<S>/decision_tree.pkl
    <results>/checklist_decision_tree/version=<V>_model=<M>/<method>/<trained_on>/seed=<S>/<eval_on>/predictions.csv
    <results>/direct_prompting/<model>/<eval_on>/predictions.csv             # unseeded (legacy)
    <artifacts>/checklist/version=<V>_model=<M>/<dataset>/<split>/answers.csv  # unseeded (legacy)

Generation-side outputs (``direct_prompting`` and the checklist ``artifacts``)
accept an optional ``seed``; passing ``None`` reproduces the historical
unseeded path so that the existing runs remain readable while new
multi-sampling-seed runs get their own directories.
"""
import os

# The repository ships the prompts; everything else under `runs/` is produced by
# the pipeline.  `runs/` defaults to a directory inside the repository so a fresh
# clone works with no configuration; set XLIST_RUNS to put it on a larger volume.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROMPTS_ROOT = os.path.join(REPO_ROOT, "prompts")
RUNS_ROOT = os.environ.get("XLIST_RUNS", os.path.join(REPO_ROOT, "runs"))

DATA_ROOT = os.path.join(RUNS_ROOT, "data")            # downloaded benchmarks
ARTIFACTS_ROOT = os.path.join(RUNS_ROOT, "artifacts")  # checklist answers
RESULTS_ROOT = os.path.join(RUNS_ROOT, "results")      # adapters and predictions
ANALYSIS_ROOT = os.path.join(RUNS_ROOT, "analysis")    # the analysis CSVs
FIGURES_ROOT = os.path.join(RUNS_ROOT, "figures")

# Scores of the aggregation rules, by model-size group, consumed by the table
# and figure generators.
RULE_METRICS_ROOT = os.path.join(RUNS_ROOT, "rule_metrics")

# Consolidated per-run metrics of the baselines, written by create_summary.py.
SUMMARY_PATH = os.path.join(RUNS_ROOT, "summary.csv")

# Seed used for every run reported in the first submission.
DEFAULT_SEED = 42

# Seeds to report in the revision (the original one plus two replicates).
REPORTED_SEEDS = (42, 43, 44)

# Replicates added for the R2 revision. Seed 42 is already on disk from the
# first submission, so the R2 launchers only need to produce these.
R2_SEEDS = (43, 44)


def seed_key(seed: int) -> str:
    """Directory component encoding a seed, e.g. ``seed=42``."""
    return f"seed={seed}"


def parse_seed_key(component: str) -> int:
    """Inverse of :func:`seed_key`; raises ``ValueError`` on a non-seed component."""
    if not component.startswith("seed="):
        raise ValueError(f"Not a seed directory component: {component!r}")
    return int(component.split("=", 1)[1])


def checklist_version_key(version: str, model_name: str) -> str:
    """Directory component identifying a checklist generation run."""
    return f"version={version}_model={model_name}"


# ---------------------------------------------------------------------
# Supervised classifiers
# ---------------------------------------------------------------------
def supervised_run_dir(model_name: str, trained_on: str, seed: int = DEFAULT_SEED,
                       results_root: str = None) -> str:
    """Directory holding the fine-tuned adapter for one (model, dataset, seed)."""
    root = results_root or RESULTS_ROOT
    return os.path.join(root, "supervised", model_name, trained_on, seed_key(seed))


def supervised_test_dir(model_name: str, trained_on: str, seed: int = DEFAULT_SEED,
                        results_root: str = None) -> str:
    """Directory holding the cross-dataset evaluation of one supervised run."""
    return os.path.join(supervised_run_dir(model_name, trained_on, seed, results_root), "test")


def supervised_predictions(model_name: str, trained_on: str, eval_on: str,
                           seed: int = DEFAULT_SEED, results_root: str = None) -> str:
    """Per-example predictions of a supervised run on one evaluation dataset."""
    return os.path.join(
        supervised_test_dir(model_name, trained_on, seed, results_root), eval_on, "predictions.csv"
    )


# ---------------------------------------------------------------------
# Checklist decision tree (xList-Hate v1 aggregator)
# ---------------------------------------------------------------------
def decision_tree_run_dir(version: str, model_name: str, method: str, trained_on: str,
                          seed: int = DEFAULT_SEED, results_root: str = None) -> str:
    """Directory holding one fitted decision tree."""
    root = results_root or RESULTS_ROOT
    return os.path.join(
        root, "checklist_decision_tree", checklist_version_key(version, model_name),
        method, trained_on, seed_key(seed),
    )


def decision_tree_predictions(version: str, model_name: str, method: str, trained_on: str,
                              eval_on: str, seed: int = DEFAULT_SEED,
                              results_root: str = None) -> str:
    """Per-example predictions of a fitted tree on one evaluation dataset."""
    return os.path.join(
        decision_tree_run_dir(version, model_name, method, trained_on, seed, results_root),
        eval_on, "predictions.csv",
    )


# ---------------------------------------------------------------------
# Generation-side outputs (sampling seed, optional)
# ---------------------------------------------------------------------
def direct_prompting_dir(model_name: str, eval_on: str, seed: int = None,
                         results_root: str = None) -> str:
    """Directory holding zero-shot direct-prompting predictions.

    ``seed=None`` yields the historical unseeded path.
    """
    root = results_root or RESULTS_ROOT
    parts = [root, "direct_prompting", model_name]
    if seed is not None:
        parts.append(seed_key(seed))
    parts.append(eval_on)
    return os.path.join(*parts)


def direct_prompting_predictions(model_name: str, eval_on: str, seed: int = None,
                                 results_root: str = None) -> str:
    return os.path.join(direct_prompting_dir(model_name, eval_on, seed, results_root),
                        "predictions.csv")


# Prompting-strategy ablation. Written to its own tree so that the published
# `direct_prompting/` results stay exactly where every existing script expects
# them; the `few_shot_cot` condition *is* that published run and resolves to it
# rather than being re-generated.
PROMPT_ABLATION_CONDITIONS = ("zero_shot", "few_shot", "few_shot_cot", "policy")
PUBLISHED_CONDITION = "few_shot_cot"


def prompt_ablation_dir(condition: str, model_name: str, eval_on: str,
                        results_root: str = None) -> str:
    """Directory holding one prompting condition's predictions for one dataset."""
    root = results_root or RESULTS_ROOT
    if condition == PUBLISHED_CONDITION:
        return os.path.join(root, "direct_prompting", model_name, eval_on)
    return os.path.join(root, "direct_prompting_ablation", condition, model_name, eval_on)


def prompt_ablation_predictions(condition: str, model_name: str, eval_on: str,
                                results_root: str = None) -> str:
    return os.path.join(prompt_ablation_dir(condition, model_name, eval_on, results_root),
                        "predictions.csv")


def checklist_artifact_dir(version: str, model_name: str, dataset: str, split: str = None,
                           seed: int = None, artifacts_root: str = None) -> str:
    """Directory holding generated checklist answers.

    ``seed=None`` yields the historical unseeded path.  ``split=None`` returns
    the dataset-level directory (the ``--output_path`` expected by
    ``scripts/checklist/generate_checklist.py``, which appends the split
    itself).
    """
    root = artifacts_root or ARTIFACTS_ROOT
    parts = [root, "checklist", checklist_version_key(version, model_name), dataset]
    if seed is not None:
        parts.append(seed_key(seed))
    if split is not None:
        parts.append(split)
    return os.path.join(*parts)


def checklist_answers(version: str, model_name: str, dataset: str, split: str,
                      seed: int = None, artifacts_root: str = None) -> str:
    return os.path.join(
        checklist_artifact_dir(version, model_name, dataset, split, seed, artifacts_root),
        "answers.csv",
    )
