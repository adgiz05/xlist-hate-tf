#!/usr/bin/env python3
"""Source-to-target matrix for the supervised baselines.

Reviewer #3 asks how the cross-dataset supervised scores of the main results
table are constructed, and for in-domain upper bounds alongside them. Both come
from predictions already on disk: every fine-tuned adapter is evaluated on all
five benchmarks, including the one it was trained on, so the full matrix and its
diagonal are available without new training.

The main results table reports, for each evaluation benchmark, the mean over the
source datasets *other than* that benchmark -- the off-diagonal of a row. This
script makes that explicit and separates the two quantities the reviewer asks to
see apart:

``in_domain``      trained and evaluated on the same benchmark (the diagonal)
``out_of_domain``  trained elsewhere and evaluated here (the off-diagonal mean),
                   which is what the main table reports
``drop``           the difference, i.e. the degradation under domain shift

Writes ``source_target.csv`` (one row per source/target/model/seed) and
``source_target_groups.csv`` (aggregated by model-size group).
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

from src.utils.bootstrap import point_metrics
from src.utils.paths import (
    ANALYSIS_ROOT, REPORTED_SEEDS, DEFAULT_SEED, supervised_predictions,
)

_spec = importlib.util.spec_from_file_location(
    "_tf_eval", os.path.join(project_root, "scripts", "checklist",
                             "train_free_checklist_eval.py"))
TF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TF)

MODELS = list(TF.MODELS)
MODEL_TO_GROUP = dict(TF.MODEL_TO_GROUP)
GROUP_ORDER = list(TF.GROUP_ORDER)
SOURCES = list(TF.TRAIN_DATASETS)
TARGETS = ["ethos", "hatecheck", "hatexplain", "measuring_hate_speech", "stormfront"]


def collect(seeds) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        group = MODEL_TO_GROUP.get(model)
        if group is None:
            continue
        for seed in seeds:
            for source in SOURCES:
                for target in TARGETS:
                    path = supervised_predictions(model, source, target, seed)
                    if not os.path.isfile(path):
                        continue
                    df = pd.read_csv(path)
                    m = point_metrics(df["predictions"], df["labels"])
                    rows.append({
                        "model": model, "model_group": group, "seed": seed,
                        "source": source, "target": target,
                        "in_domain": source == target,
                        "n": len(df), **{k: m[k] for k in
                                         ("f1", "accuracy", "fpr", "fnr")},
                    })
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (group, target): the diagonal, the off-diagonal, and the drop."""
    rows = []
    for (group, target), sub in df.groupby(["model_group", "target"]):
        ind = sub[sub.in_domain]
        ood = sub[~sub.in_domain]
        row = {"model_group": group, "target": target,
               "n_models": int(sub.model.nunique()),
               "n_sources_ood": int(ood.source.nunique()),
               "out_of_domain": float(ood.f1.mean()) if len(ood) else np.nan,
               "in_domain": float(ind.f1.mean()) if len(ind) else np.nan}
        # ETHOS and HateCheck provide no training split, so they have no diagonal
        # and the drop is undefined for them rather than zero.
        row["drop"] = (row["in_domain"] - row["out_of_domain"]
                       if np.isfinite(row["in_domain"]) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    parser.add_argument("--seeds", type=str, default=str(DEFAULT_SEED),
                        help="Comma-separated training seeds to include. Defaults to "
                             f"{DEFAULT_SEED}; pass "
                             f"'{','.join(map(str, REPORTED_SEEDS))}' once the "
                             "replicates have been evaluated.")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    df = collect(seeds)
    if df.empty:
        print("No supervised predictions found.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, "source_target.csv"), index=False)
    groups = aggregate(df)
    groups.to_csv(os.path.join(args.out_dir, "source_target_groups.csv"), index=False)
    print(f"wrote source_target.csv ({len(df)} rows) and "
          f"source_target_groups.csv ({len(groups)} rows)\n")

    for group in GROUP_ORDER:
        sub = df[df.model_group == group]
        if sub.empty:
            continue
        print(f"[{group}] mean F1, rows = training source, columns = evaluation target")
        pivot = sub.pivot_table(index="source", columns="target", values="f1")
        header = "".join(f"{t[:11]:>13}" for t in TARGETS if t in pivot.columns)
        print(f"{'':24}{header}")
        for source in SOURCES:
            if source not in pivot.index:
                continue
            cells = []
            for t in TARGETS:
                if t not in pivot.columns:
                    continue
                v = pivot.loc[source, t]
                mark = "*" if source == t else " "
                cells.append(f"{v:12.3f}{mark}")
            print(f"  {source:22}" + "".join(cells))
        g = groups[groups.model_group == group].set_index("target")
        print(f"  {'in-domain (*)':22}" + "".join(
            f"{g.loc[t, 'in_domain']:13.3f}" if t in g.index and np.isfinite(g.loc[t, 'in_domain'])
            else f"{'--':>13}" for t in TARGETS))
        print(f"  {'out-of-domain':22}" + "".join(
            f"{g.loc[t, 'out_of_domain']:13.3f}" if t in g.index else f"{'--':>13}"
            for t in TARGETS))
        print()


if __name__ == "__main__":
    main()
