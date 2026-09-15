#!/usr/bin/env python3
"""Inter-model agreement per checklist question.

Reviewer #1 asks whether q10 is too subjective to be reliable, and Reviewer #2
asks for evidence that the intermediate judgements q1--q10 are stable. Without
human annotation neither can be answered as accuracy, but they can be answered as
*reliability*: the eight answering models are treated as independent annotators
of the same examples, and the agreement among them measures how well-defined each
question is. A question that different models answer the same way is one whose
criterion is legible; one they answer differently is one that depends on the
annotator, which is exactly the property under discussion.

Reported per question and benchmark:

``fleiss_kappa``   chance-corrected agreement across the models that answered
                   this example (Fleiss' kappa, binary categories).
``percent_agree``  the raw proportion of annotator pairs that agree, which is
                   easier to read and is not distorted when a question is almost
                   always answered the same way.
``positive_rate``  the mean answer, to make a low kappa attributable to a skewed
                   marginal rather than to disagreement.
``n_models``       how many models contributed.

Also reports pairwise co-occurrence between the mechanism questions q3--q8, which
is the redundancy Reviewer #1 raises (threats, wishes of harm and incitement can
all fire on the same text).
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

from src.utils.paths import ARTIFACTS_ROOT, ANALYSIS_ROOT, checklist_version_key

_spec = importlib.util.spec_from_file_location(
    "_tf_eval", os.path.join(project_root, "scripts", "checklist",
                             "train_free_checklist_eval.py"))
TF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TF)

VERSION = "v2"
CHECKLIST_ROOT = os.path.join(ARTIFACTS_ROOT, "checklist")
QUESTIONS = [f"q{i}" for i in range(1, 11)]
MODELS = list(TF.MODELS)
DATASETS = ["ethos", "hatecheck", "hatexplain", "measuring_hate_speech", "stormfront"]

MECHANISMS = [f"q{i}" for i in range(3, 9)]


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' kappa from a (n_items, n_categories) matrix of rating counts.

    Rows may have different totals, which happens when a model is missing for a
    benchmark; items rated fewer than twice carry no agreement information and
    are dropped.
    """
    totals = counts.sum(axis=1)
    keep = totals >= 2
    counts, totals = counts[keep], totals[keep]
    if len(counts) == 0:
        return float("nan")
    # Per-item agreement, then its mean.
    p_i = ((counts * (counts - 1)).sum(axis=1)) / (totals * (totals - 1))
    p_bar = p_i.mean()
    # Expected agreement from the pooled marginals.
    p_cat = counts.sum(axis=0) / totals.sum()
    p_e = float((p_cat ** 2).sum())
    if np.isclose(p_e, 1.0):
        return float("nan")
    return float((p_bar - p_e) / (1.0 - p_e))


def percent_agreement(counts: np.ndarray) -> float:
    """Mean proportion of agreeing annotator pairs per item."""
    totals = counts.sum(axis=1)
    keep = totals >= 2
    counts, totals = counts[keep], totals[keep]
    if len(counts) == 0:
        return float("nan")
    agree = (counts * (counts - 1)).sum(axis=1)
    pairs = totals * (totals - 1)
    return float((agree / pairs).mean())


def load_answers(dataset: str) -> dict:
    """model -> DataFrame of binarised answers, aligned by row position."""
    out = {}
    for model in MODELS:
        try:
            df = TF.load_split(checklist_version_key(VERSION, model), dataset,
                               "test", CHECKLIST_ROOT)
        except FileNotFoundError:
            continue
        out[model] = TF.normalize_questions(df, QUESTIONS)
    return out


def analyse():
    agreement_rows, redundancy_rows = [], []

    for dataset in DATASETS:
        answers = load_answers(dataset)
        if len(answers) < 2:
            continue
        lengths = {len(df) for df in answers.values()}
        if len(lengths) > 1:
            print(f"  [{dataset}] answer files disagree in length {sorted(lengths)}; "
                  f"restricting to models matching the majority")
            common = max(lengths, key=lambda n: sum(len(d) == n for d in answers.values()))
            answers = {m: d for m, d in answers.items() if len(d) == common}

        # Labels must match across models for the examples to be the same ones.
        ref = None
        aligned = {}
        for model, df in answers.items():
            lab = df["label"].to_numpy()
            if ref is None:
                ref = lab
            if not np.array_equal(lab, ref):
                print(f"  [{dataset}] {model}: labels differ, excluded from agreement")
                continue
            aligned[model] = df
        if len(aligned) < 2:
            continue

        for q in QUESTIONS:
            votes = np.stack([df[q].to_numpy() for df in aligned.values()], axis=1)
            counts = np.stack([(votes == 0).sum(axis=1), (votes == 1).sum(axis=1)], axis=1)
            agreement_rows.append({
                "dataset": dataset, "question": q,
                "n_models": len(aligned), "n": votes.shape[0],
                "fleiss_kappa": fleiss_kappa(counts),
                "percent_agree": percent_agreement(counts),
                "positive_rate": float(votes.mean()),
            })

        # Redundancy among the mechanism questions, pooled over models.
        pooled = pd.concat([df[MECHANISMS] for df in aligned.values()], ignore_index=True)
        for i, a in enumerate(MECHANISMS):
            for b in MECHANISMS[i+1:]:
                both = float(((pooled[a] == 1) & (pooled[b] == 1)).mean())
                any_ = float(((pooled[a] == 1) | (pooled[b] == 1)).mean())
                redundancy_rows.append({
                    "dataset": dataset, "q_a": a, "q_b": b,
                    "p_both": both,
                    "jaccard": (both / any_) if any_ > 0 else float("nan"),
                    # P(b | a): how much a already tells you about b.
                    "p_b_given_a": (both / float((pooled[a] == 1).mean()))
                                   if (pooled[a] == 1).any() else float("nan"),
                    "phi": float(np.corrcoef(pooled[a], pooled[b])[0, 1])
                           if pooled[a].std() > 0 and pooled[b].std() > 0 else float("nan"),
                })

    return pd.DataFrame(agreement_rows), pd.DataFrame(redundancy_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    args = parser.parse_args()

    agreement, redundancy = analyse()
    os.makedirs(args.out_dir, exist_ok=True)
    for name, df in [("question_agreement", agreement),
                     ("question_redundancy", redundancy)]:
        path = os.path.join(args.out_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"wrote {path} ({len(df)} rows)")

    if agreement.empty:
        return
    print("\nFleiss' kappa per question, averaged over benchmarks "
          "(models treated as annotators):")
    summary = (agreement.groupby("question")
               .agg(kappa=("fleiss_kappa", "mean"),
                    agree=("percent_agree", "mean"),
                    pos=("positive_rate", "mean"))
               .reindex(QUESTIONS))
    for q, r in summary.iterrows():
        print(f"  {q:4} kappa={r.kappa:6.3f}   pairwise agreement={r.agree:.3f}   "
              f"positive rate={r.pos:.3f}")

    if not redundancy.empty:
        print("\nMost redundant mechanism pairs (mean over benchmarks):")
        top = (redundancy.groupby(["q_a", "q_b"])
               .agg(jaccard=("jaccard", "mean"), phi=("phi", "mean"))
               .sort_values("jaccard", ascending=False).head(6))
        for (a, b), r in top.iterrows():
            print(f"  {a}-{b}  Jaccard={r.jaccard:.3f}  phi={r.phi:.3f}")


if __name__ == "__main__":
    main()
