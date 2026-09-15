#!/usr/bin/env python3
"""Training-seed variance of the supervised classifiers, and its effect on the CIs.

The reviewers ask whether the reported differences survive the arbitrariness of
a single training run. Two quantities answer that, and they are not the same:

``seed_sd``     the spread of the point estimate across training seeds, holding
                the test set fixed. This is the component the replicate runs buy;
                with one seed it is unobservable.
``width_ratio`` how much wider the confidence interval becomes once seed choice
                is treated as a source of variance rather than as a constant.
                The single-seed interval reflects test sampling only, so it is
                optimistic by exactly this factor.

Both come from ``hierarchical_bootstrap_ci``, which draws a seed *and* a
resample of the examples in every replicate. With a single seed on disk it
degenerates to the ordinary percentile bootstrap, which is the right behaviour:
no seed variance is observable, so none is reported.

Only the supervised classifiers are reported. Everything else in the comparison
is a deterministic function of its inputs, so there is no seed variance to
measure: the rules are fixed decision procedures over the checklist answers, the
prompting baselines are generated once, and the aggregator is a decision tree
that was checked to return bit-identical predictions under different seeds --
its splits are chosen by exhaustive search, so the random state only breaks ties
that do not arise here. Fine-tuning is the one stochastic component, and hence
the one whose replication changes an interval.

Writes ``seed_variance.csv`` (one row per run) and ``seed_variance_groups.csv``
(aggregated by model-size group).
"""
import os
import sys
import json
import argparse
import importlib.util

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.bootstrap import bootstrap_ci, hierarchical_bootstrap_ci
from src.utils.paths import ANALYSIS_ROOT, REPORTED_SEEDS, DEFAULT_SEED

_spec = importlib.util.spec_from_file_location(
    "_bootstrap_analysis", os.path.join(project_root, "scripts", "checklist",
                                        "bootstrap_analysis.py"))
BA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BA)

# The only approach with a stochastic training procedure. `load_baseline_runs`
# also returns the aggregator and the prompting baseline; both are deterministic
# given their inputs, so a replicate of either reproduces it exactly.
SEEDED_APPROACHES = (BA.SUPERVISED,)


def collect(seeds, metric: str, n_boot: int, boot_seed: int, alpha: float,
            verbose: bool = True) -> pd.DataFrame:
    rows = []
    for model in BA.MODELS:
        group = BA.MODEL_TO_GROUP.get(model)
        if group is None:
            continue
        for target in BA.DATASETS:
            # Index the runs of every seed by the identity of the trained
            # object, so that the same classifier is compared across seeds.
            by_key = {}
            for seed in seeds:
                for run in BA.load_baseline_runs(model, target, seed):
                    if run["approach"] not in SEEDED_APPROACHES:
                        continue
                    key = (run["approach"], run["trained_on"])
                    by_key.setdefault(key, {})[seed] = run

            for (approach, trained_on), per_seed in sorted(
                    by_key.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
                present = [s for s in seeds if s in per_seed]
                runs = [per_seed[s] for s in present]

                # Every seed must be scored on the same examples for the two
                # levels to be separable; a truncated evaluation is reported
                # rather than silently averaged in.
                labels = runs[0]["label"]
                if any(len(r["label"]) != len(labels) or
                       not np.array_equal(r["label"], labels) for r in runs):
                    if verbose:
                        print(f"  ! skipping {approach}/{model}/{trained_on}->{target}: "
                              f"labels differ across seeds")
                    continue

                hier = hierarchical_bootstrap_ci(
                    [r["pred"] for r in runs], labels, metric=metric,
                    n_boot=n_boot, seed=boot_seed, alpha=alpha)
                # The hierarchical CI reports its bounds but not the half-width.
                hier_half = (hier["ci_high"] - hier["ci_low"]) / 2

                # The published interval: test sampling only, on the seed that
                # the first submission reported.
                ref_seed = DEFAULT_SEED if DEFAULT_SEED in per_seed else present[0]
                single = bootstrap_ci(
                    per_seed[ref_seed]["pred"], per_seed[ref_seed]["label"],
                    metric=metric, n_boot=n_boot, seed=boot_seed, alpha=alpha)

                row = {
                    "approach": approach, "model": model, "model_group": group,
                    "trained_on": trained_on, "target": target,
                    "n_seeds": len(present), "seeds": ",".join(map(str, present)),
                    "n": hier["n"],
                    "point_mean": hier["point"],
                    "seed_sd": hier["seed_sd"],
                    "seed_range": float(np.ptp(hier["per_seed"])) if len(present) > 1 else 0.0,
                    "single_seed": ref_seed,
                    "single_point": single["point"],
                    "single_half_width": single["half_width"],
                    "hier_half_width": hier_half,
                    "width_ratio": (hier_half / single["half_width"]
                                    if single["half_width"] else np.nan),
                    "hier_ci_low": hier["ci_low"], "hier_ci_high": hier["ci_high"],
                    "per_seed": json.dumps(
                        {str(s): p for s, p in zip(present, hier["per_seed"])}),
                }
                rows.append(row)
        if verbose:
            print(f"  {model:13} done")
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per model-size group.

    The averages are taken over runs, each of which contributes one seed_sd, so
    the result is the typical spread of a single classifier rather than the
    spread of the group mean -- the latter is smaller by construction and would
    understate what a reader reproducing one run would see.
    """
    rows = []
    for (approach, group), sub in df.groupby(["approach", "model_group"]):
        multi = sub[sub.n_seeds > 1]
        rows.append({
            "approach": approach, "model_group": group,
            "n_runs": len(sub), "n_runs_multiseed": len(multi),
            "min_seeds": int(sub.n_seeds.min()), "max_seeds": int(sub.n_seeds.max()),
            "mean_seed_sd": float(multi.seed_sd.mean()) if len(multi) else np.nan,
            "max_seed_sd": float(multi.seed_sd.max()) if len(multi) else np.nan,
            "mean_seed_range": float(multi.seed_range.mean()) if len(multi) else np.nan,
            "mean_single_half_width": float(sub.single_half_width.mean()),
            "mean_hier_half_width": float(sub.hier_half_width.mean()),
            "mean_width_ratio": float(sub.width_ratio.mean()),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    parser.add_argument("--seeds", type=str, default=",".join(map(str, REPORTED_SEEDS)))
    parser.add_argument("--metric", default="f1")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--boot-seed", type=int, default=12345)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(f"seeds: {seeds}, metric: {args.metric}, n_boot: {args.n_boot}\n")

    df = collect(seeds, args.metric, args.n_boot, args.boot_seed, args.alpha)
    if df.empty:
        print("No seeded runs found.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, "seed_variance.csv"), index=False)
    groups = aggregate(df)
    groups.to_csv(os.path.join(args.out_dir, "seed_variance_groups.csv"), index=False)
    print(f"\nwrote seed_variance.csv ({len(df)} rows) and "
          f"seed_variance_groups.csv ({len(groups)} rows)\n")

    for approach in SEEDED_APPROACHES:
        sub = groups[groups.approach == approach]
        if sub.empty:
            continue
        print(f"[{approach}]")
        print(f"{'group':14}{'runs':>6}{'seeds':>7}{'seed sd':>10}{'max sd':>9}"
              f"{'+/- 1 seed':>12}{'+/- hier':>10}{'ratio':>8}")
        for _, r in sub.iterrows():
            seeds_col = (f"{r.min_seeds}" if r.min_seeds == r.max_seeds
                         else f"{r.min_seeds}-{r.max_seeds}")
            print(f"{r.model_group:14}{r.n_runs:6}{seeds_col:>7}"
                  f"{r.mean_seed_sd:10.4f}{r.max_seed_sd:9.4f}"
                  f"{r.mean_single_half_width:12.4f}{r.mean_hier_half_width:10.4f}"
                  f"{r.mean_width_ratio:8.2f}")
        print()


if __name__ == "__main__":
    main()
