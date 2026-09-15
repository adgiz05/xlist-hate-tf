#!/usr/bin/env python3
"""Leave-one-dataset-out selection of the aggregation rule.

The four policies are hand-specified rather than fitted, but the *choice* among
them is still a decision, and reporting the best one per benchmark would require
labelled data from the target domain -- which a train-free method does not have.
This script measures what that choice is worth by never letting a benchmark
inform its own rule:

    for each held-out benchmark d
        score every rule by its mean F1 over the other four benchmarks
        select the argmax
        report that rule's F1 on d

Three quantities follow, per model-size group:

``lodo``    the average over held-out benchmarks of the selected rule's F1.
            This is what a deployment with no target-domain labels would obtain.
``oracle``  the average of the best rule per benchmark, chosen with knowledge of
            the answer. The gap to ``lodo`` is the advantage that per-benchmark
            selection would confer, i.e. the size of the concern.
``default`` the average of always using Common-Core, the paper's default. If this
            is close to ``lodo``, the selection step is not doing real work and
            the default policy can simply be recommended.

Reads ``group_metrics.csv`` from the bootstrap analysis and writes ``lodo.csv``.
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.paths import ANALYSIS_ROOT

GROUP_ORDER = ["small", "mid", "big"]
RULES = ["Common-Core", "Legal-Narrow", "Platform-Broad", "Severity-Override"]
DEFAULT_RULE = "Common-Core"


def lodo(groups: pd.DataFrame, rules=RULES, default=DEFAULT_RULE) -> pd.DataFrame:
    rows = []
    datasets = sorted(groups.dataset.unique())
    for group in GROUP_ORDER:
        sub = groups[(groups.model_group == group) & (groups.approach.isin(rules))]
        if sub.empty:
            continue
        table = sub.pivot_table(index="approach", columns="dataset", values="f1")
        available = [d for d in datasets if d in table.columns]
        if len(available) < 2:
            continue
        for held_out in available:
            others = [d for d in available if d != held_out]
            selection_score = table[others].mean(axis=1)
            selected = selection_score.idxmax()
            for rule in table.index:
                rows.append({
                    "model_group": group,
                    "held_out": held_out,
                    "rule": rule,
                    "score_on_others": float(selection_score[rule]),
                    "f1_held_out": float(table.loc[rule, held_out]),
                    "selected": bool(rule == selected),
                    "is_default": bool(rule == default),
                    "is_oracle": bool(rule == table[held_out].idxmax()),
                })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, sub in df.groupby("model_group"):
        sel = sub[sub.selected].set_index("held_out").f1_held_out
        orc = sub[sub.is_oracle].groupby("held_out").f1_held_out.max()
        dft = sub[sub.is_default].set_index("held_out").f1_held_out
        rows.append({
            "model_group": group,
            "n_held_out": int(sub.held_out.nunique()),
            "lodo": float(sel.mean()),
            "oracle": float(orc.mean()),
            "default": float(dft.mean()),
            "oracle_minus_lodo": float(orc.mean() - sel.mean()),
            "lodo_minus_default": float(sel.mean() - dft.mean()),
            "selected_rules": ";".join(
                f"{d}:{r}" for d, r in
                sub[sub.selected].set_index("held_out").rule.items()),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=ANALYSIS_ROOT)
    args = parser.parse_args()

    groups = pd.read_csv(os.path.join(args.results_dir, "group_metrics.csv"))
    df = lodo(groups)
    if df.empty:
        print("No rule metrics found.")
        return

    out = os.path.join(args.results_dir, "lodo.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)\n")

    summary = summarise(df)
    summary.to_csv(os.path.join(args.results_dir, "lodo_summary.csv"), index=False)

    print("Held-out F1 of the rule selected on the other four benchmarks:\n")
    for group, sub in df.groupby("model_group", sort=False):
        print(f"  [{group}]")
        for held_out, blk in sub.groupby("held_out"):
            sel = blk[blk.selected].iloc[0]
            orc = blk.loc[blk.f1_held_out.idxmax()]
            flag = "" if sel.rule == orc.rule else f"   (oracle: {orc.rule} {orc.f1_held_out:.3f})"
            print(f"    {held_out:22} selects {sel.rule:18} -> {sel.f1_held_out:.3f}{flag}")
    print()
    print(summary[["model_group", "lodo", "oracle", "default",
                   "oracle_minus_lodo", "lodo_minus_default"]].to_string(index=False))


if __name__ == "__main__":
    main()
