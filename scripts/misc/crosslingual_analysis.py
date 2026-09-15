#!/usr/bin/env python3
"""How far each approach carries to a language it was not built for.

Every approach in the paper is applied to the eleven Multilingual HateCheck
samples with nothing adapted: the same English prompts, the same English-trained
aggregator, the same English-trained classifiers. What is measured is the drop
from English, so adapting any part of it would measure something else.

The comparison is set up to separate two failure modes that a bare F1 would
merge:

``coverage``       the fraction of a run's outputs that parsed into a verdict at
                   all. A model that stops emitting the answer tag in Hindi
                   scores badly for a reason that has nothing to do with
                   understanding hate speech, and unparseable outputs count as
                   the negative class, so a coverage collapse looks exactly like
                   a recall collapse unless it is reported next to it.
``pred_prevalence`` the fraction predicted positive. A run that answers "no" to
                   everything gets a respectable accuracy at the prevalence of
                   these suites and an F1 that hides a degenerate classifier.

Grouping is by writing system as well as by language, because the interesting
question is whether the drop tracks distance from the training language rather
than merely "not English".

Writes ``crosslingual_cells.csv`` (one row per approach, model, language and
training source), ``crosslingual_languages.csv`` (aggregated per approach and
language, with the drop from English) and ``crosslingual_paired.csv`` (paired
bootstrap of the default rule against the single-call prompt, within language).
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

from src.utils.bootstrap import point_metrics, paired_bootstrap_diff
from src.utils.paths import (
    ANALYSIS_ROOT, DEFAULT_SEED, PROMPT_ABLATION_CONDITIONS,
    prompt_ablation_predictions, supervised_predictions, decision_tree_predictions,
)

_spec = importlib.util.spec_from_file_location(
    "_bootstrap_analysis", os.path.join(project_root, "scripts", "checklist",
                                        "bootstrap_analysis.py"))
BA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BA)

LANGUAGES = ["english", "arabic", "dutch", "french", "german", "hindi",
             "italian", "mandarin", "polish", "portuguese", "spanish"]
SCRIPT = {
    "english": "Latin", "dutch": "Latin", "french": "Latin", "german": "Latin",
    "italian": "Latin", "polish": "Latin", "portuguese": "Latin",
    "spanish": "Latin", "arabic": "Arabic", "hindi": "Devanagari",
    "mandarin": "Han",
}
REFERENCE = "english"

CONDITION_DISPLAY = {
    "zero_shot": "Zero-Shot", "few_shot": "Few-Shot",
    "few_shot_cot": "Few-Shot CoT", "policy": "Policy-Prompt",
}
DEFAULT_RULE = BA.DEFAULT_RULE
SINGLE_CALL = CONDITION_DISPLAY["few_shot_cot"]


def load_runs(model: str, language: str, seed: int) -> list:
    """Every approach's predictions for one (model, language)."""
    dataset = f"mhc_{language}"
    runs = []

    # Rules over the checklist answers. Their coverage is the share of answer
    # cells that actually parsed as yes or no: `normalize_questions` maps
    # anything else to 0.0, which is indistinguishable from a genuine "no", so
    # a model that stops answering in the target language would look like one
    # that answers "no" to everything. Measured on the raw answers before
    # normalisation, over all ten questions.
    try:
        raw = BA.TF.load_split(BA.checklist_version_key(BA.VERSION, model),
                               dataset, "test", BA.CHECKLIST_ROOT)
        cells = raw.reindex(columns=BA.QUESTION_COLS)
        parsed = cells.apply(
            lambda c: c.astype(str).str.strip().str.lower().isin(("yes", "no")))
        answer_coverage = float(parsed.to_numpy().mean())

        preds, y = BA.load_rule_predictions(model, dataset)
        for name, pred in preds.items():
            runs.append({"approach": name, "trained_on": None,
                         "pred": pred, "label": y,
                         "coverage": answer_coverage})
    except FileNotFoundError:
        pass

    # The aggregator, and the supervised classifiers: one run per source.
    for trained_on in BA.TRAIN_DATASETS:
        path = decision_tree_predictions(BA.VERSION, model, BA.CHECKLIST_METHOD,
                                         trained_on, dataset, seed)
        if os.path.isfile(path):
            pred, label, cov = BA._read_predictions(path, "prediction", "label")
            runs.append({"approach": BA.XLIST, "trained_on": trained_on,
                         "pred": pred, "label": label, "coverage": cov})
        path = supervised_predictions(model, trained_on, dataset, seed)
        if os.path.isfile(path):
            pred, label, cov = BA._read_predictions(path, "predictions", "labels")
            runs.append({"approach": BA.SUPERVISED, "trained_on": trained_on,
                         "pred": pred, "label": label, "coverage": cov})

    # The prompting conditions, one call each.
    for condition in PROMPT_ABLATION_CONDITIONS:
        path = prompt_ablation_predictions(condition, model, dataset)
        if os.path.isfile(path):
            pred, label, cov = BA._read_predictions(path, "prediction", "label")
            runs.append({"approach": CONDITION_DISPLAY[condition],
                         "trained_on": None, "pred": pred, "label": label,
                         "coverage": cov})
    return runs


def collect(models, languages, seed) -> pd.DataFrame:
    rows = []
    for model in models:
        group = BA.MODEL_TO_GROUP.get(model)
        for language in languages:
            for run in load_runs(model, language, seed):
                m = point_metrics(run["pred"], run["label"])
                rows.append({
                    "approach": run["approach"], "model": model,
                    "model_group": group, "language": language,
                    "script": SCRIPT[language], "trained_on": run["trained_on"],
                    "n": int(len(run["label"])),
                    "coverage": run["coverage"],
                    "pred_prevalence": float(np.mean(run["pred"])),
                    "label_prevalence": float(np.mean(run["label"])),
                    **{k: m[k] for k in ("f1", "accuracy", "fpr", "fnr",
                                         "recall_pos", "precision_pos")},
                })
        print(f"  {model:13} done")
    return pd.DataFrame(rows)


def by_language(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per (approach, language), with the drop from English.

    Averaging happens over models and training sources, which is how the main
    table already reports the trained baselines.
    """
    agg = (cells.groupby(["approach", "language", "script"])
           .agg(n_runs=("f1", "size"), n_models=("model", "nunique"),
                f1=("f1", "mean"), coverage=("coverage", "mean"),
                pred_prevalence=("pred_prevalence", "mean"),
                fnr=("fnr", "mean"), fpr=("fpr", "mean"))
           .reset_index())
    ref = (agg[agg.language == REFERENCE].set_index("approach").f1)
    agg["f1_english"] = agg.approach.map(ref)
    agg["drop"] = agg.f1_english - agg.f1
    return agg


def paired_within_language(models, languages, seed, n_boot, boot_seed,
                           alpha) -> pd.DataFrame:
    """Default rule vs the single-call prompt, on the same cases.

    Both are one run per (model, language), so they pair exactly. The trained
    approaches contribute three runs per model and are compared on point
    estimates instead, in ``crosslingual_languages.csv``.
    """
    rows = []
    for language in languages:
        for model in models:
            runs = {r["approach"]: r for r in load_runs(model, language, seed)
                    if r["approach"] in (DEFAULT_RULE, SINGLE_CALL)}
            if len(runs) < 2:
                continue
            a, b = runs[DEFAULT_RULE], runs[SINGLE_CALL]
            if len(a["label"]) != len(b["label"]):
                continue
            res = paired_bootstrap_diff(a["pred"], b["pred"], a["label"],
                                        metric="f1", n_boot=n_boot,
                                        seed=boot_seed, alpha=alpha)
            rows.append({"language": language, "script": SCRIPT[language],
                         "model": model,
                         "model_group": BA.MODEL_TO_GROUP.get(model),
                         "a": DEFAULT_RULE, "b": SINGLE_CALL,
                         "diff": res["diff"], "ci_low": res["ci_low"],
                         "ci_high": res["ci_high"], "p_value": res["p_value"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        # Correction within language: one family per language, across models.
        # Same step-down procedure as the main paired analysis.
        df["p_holm"] = np.nan
        for _, sub in df.groupby("language"):
            p = sub.p_value.to_numpy()
            order = np.argsort(p)
            k, running = len(p), 0.0
            adjusted = np.empty(k)
            for rank, i in enumerate(order):
                running = max(running, min(1.0, (k - rank) * p[i]))
                adjusted[i] = running
            df.loc[sub.index, "p_holm"] = adjusted
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(BA.MODELS))
    parser.add_argument("--languages", default=",".join(LANGUAGES))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--boot-seed", type=int, default=12345)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    parser.add_argument("--skip-paired", action="store_true")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    languages = [l.strip() for l in args.languages.split(",") if l.strip()]

    cells = collect(models, languages, args.seed)
    if cells.empty:
        print("No cross-lingual runs found.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    cells.to_csv(os.path.join(args.out_dir, "crosslingual_cells.csv"), index=False)
    langs = by_language(cells)
    langs.to_csv(os.path.join(args.out_dir, "crosslingual_languages.csv"),
                 index=False)
    print(f"\nwrote crosslingual_cells.csv ({len(cells)} rows) and "
          f"crosslingual_languages.csv ({len(langs)} rows)")

    order = [DEFAULT_RULE, "Legal-Narrow", "Platform-Broad", "Severity-Override",
             BA.XLIST, BA.SUPERVISED, "Zero-Shot", "Few-Shot", SINGLE_CALL,
             "Policy-Prompt"]
    order = [a for a in order if a in set(langs.approach)]

    print("\nF1 by language (mean over models and training sources)")
    header = "".join(f"{l[:8]:>9}" for l in languages)
    print(f"{'approach':20}{header}")
    for a in order:
        sub = langs[langs.approach == a].set_index("language")
        cells_txt = "".join(
            f"{sub.loc[l, 'f1']:>9.3f}" if l in sub.index else f"{'--':>9}"
            for l in languages)
        print(f"{a:20}{cells_txt}")

    print("\nMean drop from English, by writing system")
    scripts = ["Latin", "Arabic", "Devanagari", "Han"]
    print(f"{'approach':20}" + "".join(f"{s[:10]:>12}" for s in scripts))
    for a in order:
        sub = langs[(langs.approach == a) & (langs.language != REFERENCE)]
        row = ""
        for s in scripts:
            v = sub[sub.script == s]["drop"]
            row += f"{v.mean():>12.3f}" if len(v) else f"{'--':>12}"
        print(f"{a:20}{row}")

    print("\nControls: answer coverage and predicted prevalence "
          f"(label prevalence is {cells.label_prevalence.mean():.3f})")
    print(f"{'approach':20}{'cover en':>10}{'cover other':>13}"
          f"{'prev en':>10}{'prev other':>12}")
    for a in order:
        sub = langs[langs.approach == a]
        en = sub[sub.language == REFERENCE]
        ot = sub[sub.language != REFERENCE]
        print(f"{a:20}{en.coverage.mean():>10.3f}{ot.coverage.mean():>13.3f}"
              f"{en.pred_prevalence.mean():>10.3f}{ot.pred_prevalence.mean():>12.3f}")

    if not args.skip_paired:
        paired = paired_within_language(models, languages, args.seed,
                                        args.n_boot, args.boot_seed, args.alpha)
        if not paired.empty:
            paired.to_csv(os.path.join(args.out_dir, "crosslingual_paired.csv"),
                          index=False)
            print(f"\nwrote crosslingual_paired.csv ({len(paired)} rows)")
            print(f"\n{DEFAULT_RULE} minus {SINGLE_CALL}, paired within language")
            print(f"{'language':14}{'mean diff':>11}{'wins':>7}{'sig+':>6}{'sig-':>6}")
            for l in languages:
                sub = paired[paired.language == l]
                if sub.empty:
                    continue
                sig = sub[sub.p_holm < args.alpha]
                print(f"{l:14}{sub['diff'].mean():>11.3f}"
                      f"{int((sub['diff'] > 0).sum()):>4}/{len(sub):<2}"
                      f"{int((sig['diff'] > 0).sum()):>6}"
                      f"{int((sig['diff'] < 0).sum()):>6}")


if __name__ == "__main__":
    main()
