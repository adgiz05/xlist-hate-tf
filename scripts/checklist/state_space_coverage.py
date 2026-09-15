#!/usr/bin/env python3
"""How much of the 2^10 answer space the checklist actually occupies.

Reviewer #1 observes that with ten questions the joint answer pattern X_S admits
1024 states, so the contingency table behind NMI(S) may be sparse -- especially
for ETHOS, which has 998 test examples, roughly one per state.

The concern has two distinct parts, and they need different answers.

*Occupancy.* How many states are actually realised, and how concentrated the
mass is. This is a property of the answers and is reported directly: states
observed, singleton states, the effective number of states 2^H(X_S), and how
many states are needed to cover half and ninety percent of the examples. A
space that admits 1024 states but concentrates on a few dozen does not produce
the sparse table the reviewer is picturing.

*Estimator bias.* Occupancy alone does not settle it, because the plug-in
estimator of mutual information is biased upwards precisely when states are
numerous and thinly populated: a state holding one example is pure by
construction, contributing zero conditional entropy whether or not the answers
carry any signal. In the limit of one example per state the estimator returns
NMI = 1 from noise alone. The size of that bias is measured here by permuting
the labels, which destroys any real dependence while preserving the state
distribution and the label marginal exactly, and recomputing NMI. The permuted
value is the bias floor; the observed value is only interpretable as the excess
above it.

Also reported, because they say whether the answers behave coherently:
the mass on the all-No and all-Yes patterns, the mass on states whose answers
are logically inconsistent (a mechanism asserted without a protected group),
and the mass on states where the four published rules disagree with each other,
which is how much the choice of rule can matter at all.

Writes ``state_space_coverage.csv`` (one row per model and dataset) and
``state_space_top.csv`` (the most frequent patterns, with their label mix).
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

from src.utils.paths import ANALYSIS_ROOT

_spec = importlib.util.spec_from_file_location(
    "_bootstrap_analysis", os.path.join(project_root, "scripts", "checklist",
                                        "bootstrap_analysis.py"))
BA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BA)

QUESTION_COLS = BA.QUESTION_COLS
N_QUESTIONS = len(QUESTION_COLS)
STATE_SPACE = 2 ** N_QUESTIONS

# Mechanism questions: the ways in which hostility is expressed. q1 is the
# gating question (is a protected group referenced at all).
MECHANISMS = ["q3", "q4", "q5", "q6", "q7", "q8"]

DEFAULT_DATASETS = ["ethos", "hatecheck", "hatexplain", "measuring_hate_speech",
                    "stormfront"]
DEFAULT_N_PERM = 500
TOP_K = 12


def encode(answers: np.ndarray) -> np.ndarray:
    """Pack one row of binary answers per example into a single state index."""
    return (answers.astype(np.int64) * (2 ** np.arange(N_QUESTIONS))).sum(axis=1)


def decode(state: int) -> str:
    """State index back to a readable answer pattern, q1 leftmost."""
    return "".join("1" if (state >> i) & 1 else "0" for i in range(N_QUESTIONS))


def entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def conditional_entropy(index: np.ndarray, counts: np.ndarray,
                        y: np.ndarray) -> float:
    """H(Y|X) for binary Y, from per-state positive counts.

    With two label values the within-state entropy is a function of the
    positive rate alone, so the whole quantity reduces to two ``bincount``
    passes. That matters only because the permutation null recomputes it
    hundreds of times per (model, dataset).
    """
    pos = np.bincount(index, weights=y, minlength=len(counts))
    p1 = pos / counts
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where((p1 > 0) & (p1 < 1),
                         -(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1)), 0.0)
    return float((counts / counts.sum() * terms).sum())


def nmi_from_index(index: np.ndarray, counts: np.ndarray, y: np.ndarray,
                   h_y: float) -> float:
    """Plug-in NMI(S) = I(X_S;Y)/H(Y), the quantity the paper reports."""
    if h_y == 0:
        return float("nan")
    return (h_y - conditional_entropy(index, counts, y)) / h_y


def compress(states: np.ndarray) -> tuple:
    """Relabel occupied states to 0..k-1 and return their sizes."""
    index = np.unique(states, return_inverse=True)[1]
    return index, np.bincount(index)


def nmi(states: np.ndarray, y: np.ndarray) -> float:
    index, counts = compress(states)
    return nmi_from_index(index, counts, y, entropy(np.bincount(y)))


def permutation_null(states: np.ndarray, y: np.ndarray, n_perm: int,
                     seed: int) -> tuple:
    """NMI under label permutation: the bias floor of the plug-in estimator.

    Permuting Y removes every real association but leaves the state
    distribution and the label marginal untouched, so whatever NMI survives is
    what the estimator reports from sparsity alone.
    """
    rng = np.random.default_rng(seed)
    index, counts = compress(states)
    h_y = entropy(np.bincount(y))
    vals = np.empty(n_perm)
    perm = y.astype(float).copy()
    for i in range(n_perm):
        rng.shuffle(perm)
        vals[i] = nmi_from_index(index, counts, perm, h_y)
    return float(vals.mean()), float(np.percentile(vals, 95)), float(vals.std(ddof=1))


def rule_disagreement(df: pd.DataFrame) -> float:
    """Fraction of examples whose state the four published rules label differently."""
    preds = np.vstack([fn(df.copy())["pred"].to_numpy() for fn in BA.RULES.values()])
    return float((preds.min(axis=0) != preds.max(axis=0)).mean())


def analyse(model: str, dataset: str, n_perm: int, seed: int):
    df = BA.TF.load_split(BA.checklist_version_key(BA.VERSION, model), dataset,
                          "test", BA.CHECKLIST_ROOT)
    df = BA.TF.normalize_questions(df, QUESTION_COLS)
    answers = df[QUESTION_COLS].to_numpy()
    states = encode(answers)
    y = df["label"].to_numpy().astype(int)
    n = len(df)

    counts = pd.Series(states).value_counts()
    p = (counts / n).to_numpy()
    cum = p.cumsum()
    h_x = entropy(counts.to_numpy())

    # Label purity per state, and how much of it is the trivial kind. A state
    # holding one example is pure by construction and carries no evidence; a
    # pure state holding many examples does.
    per_state = pd.DataFrame({"state": states, "y": y}).groupby("state").y.agg(
        ["mean", "size"])
    pure = (per_state["mean"] == 0) | (per_state["mean"] == 1)
    mass_pure = float(per_state.loc[pure, "size"].sum() / n)
    mass_pure_ge10 = float(
        per_state.loc[pure & (per_state["size"] >= 10), "size"].sum() / n)
    mass_singletons = float((counts == 1).sum() / n)

    observed = nmi(states, y)
    null_mean, null_p95, null_sd = permutation_null(states, y, n_perm, seed)

    all_no = int((answers.sum(axis=1) == 0).sum())
    all_yes = int((answers.sum(axis=1) == N_QUESTIONS).sum())
    # Logically inconsistent: a mechanism of hate asserted while denying that
    # any protected group is referenced.
    mech = df[MECHANISMS].to_numpy().max(axis=1)
    incoherent = int(((mech == 1) & (df["q1"].to_numpy() == 0)).sum())

    row = {
        "model": model, "model_group": BA.MODEL_TO_GROUP.get(model),
        "dataset": dataset, "n": n,
        "state_space": STATE_SPACE,
        "states_observed": int(len(counts)),
        "occupancy": len(counts) / STATE_SPACE,
        "states_per_example": len(counts) / n,
        "singleton_states": int((counts == 1).sum()),
        "mass_singletons": mass_singletons,
        "entropy_bits": h_x,
        "effective_states": 2 ** h_x,
        "top1_mass": float(p[0]),
        "top10_mass": float(p[:10].sum()),
        "states_for_50pct": int((cum < 0.5).sum() + 1),
        "states_for_90pct": int((cum < 0.9).sum() + 1),
        "mass_pure_states": mass_pure,
        "mass_pure_states_ge10": mass_pure_ge10,
        "nmi_observed": observed,
        "nmi_permuted_mean": null_mean,
        "nmi_permuted_p95": null_p95,
        "nmi_excess": observed - null_mean,
        "nmi_z": ((observed - null_mean) / null_sd) if null_sd > 0 else np.nan,
        "mass_all_no": all_no / n,
        "mass_all_yes": all_yes / n,
        "mass_incoherent": incoherent / n,
        "mass_rules_disagree": rule_disagreement(df),
    }

    top = per_state.join(counts.rename("count")).sort_values(
        "count", ascending=False).head(TOP_K)
    top_rows = [{
        "model": model, "dataset": dataset, "rank": rank,
        "pattern": decode(int(state)),
        "count": int(r["count"]), "share": r["count"] / n,
        "label_positive_rate": float(r["mean"]),
    } for rank, (state, r) in enumerate(top.iterrows(), start=1)]

    return row, top_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS),
                        help="Comma-separated datasets. ETHOS is the one the "
                             "comment is about; the others give it context.")
    parser.add_argument("--models", default=",".join(BA.MODELS))
    parser.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    rows, tops = [], []
    for dataset in datasets:
        for model in models:
            try:
                row, top = analyse(model, dataset, args.n_perm, args.seed)
            except FileNotFoundError:
                print(f"  ! no answers for {model}/{dataset}")
                continue
            rows.append(row)
            tops.extend(top)
        print(f"  {dataset} done")

    df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, "state_space_coverage.csv"), index=False)
    pd.DataFrame(tops).to_csv(
        os.path.join(args.out_dir, "state_space_top.csv"), index=False)
    print(f"\nwrote state_space_coverage.csv ({len(df)} rows) and "
          f"state_space_top.csv\n")

    for dataset in datasets:
        sub = df[df.dataset == dataset]
        if sub.empty:
            continue
        print(f"[{dataset}]  n={int(sub.n.iloc[0])}, state space {STATE_SPACE}")
        print(f"{'model':13}{'obs':>6}{'sing':>6}{'eff':>8}{'n50':>5}{'n90':>5}"
              f"{'NMI':>7}{'perm':>7}{'excess':>8}{'z':>7}{'incoh':>7}{'rules≠':>8}")
        for _, r in sub.iterrows():
            print(f"{r.model:13}{r.states_observed:>6}{r.singleton_states:>6}"
                  f"{r.effective_states:>8.1f}{r.states_for_50pct:>5}"
                  f"{r.states_for_90pct:>5}{r.nmi_observed:>7.3f}"
                  f"{r.nmi_permuted_mean:>7.3f}{r.nmi_excess:>8.3f}"
                  f"{r.nmi_z:>7.1f}{r.mass_incoherent:>7.3f}"
                  f"{r.mass_rules_disagree:>8.3f}")
        print()


if __name__ == "__main__":
    main()
