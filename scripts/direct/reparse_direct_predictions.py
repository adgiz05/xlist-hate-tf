#!/usr/bin/env python3
"""Recover verdicts from stored responses, without re-running generation.

``direct_prompt_eval.py`` originally accepted an answer only when it carried a
well-formed ``<a>Yes</a>`` tag. A model shown no exemplars very often answers
correctly but plainly -- the whole response is just ``Yes`` -- and those rows were
recorded as ``N/A`` and then scored as negatives. In the zero-shot condition that
affects the large majority of unanswered rows, so the condition ended up measuring
format compliance rather than classification.

Every response is already on disk in ``rationales.csv`` (when no tag matched, the
stored rationale *is* the full response), so the verdicts can be recovered by
re-parsing. This script rewrites ``predictions.csv`` in place, adding an
``answer_source`` column with one of:

    tag         the response carried a well-formed answer tag
    recovered   no tag, but the response reduced to a bare Yes/No
    refusal     the model declined the task ("I can't answer that")
    unreadable  neither a verdict nor a refusal could be identified

The original file is preserved as ``predictions_prereparse.csv`` and is never
overwritten once written, so re-running is safe.

``rationales.csv`` from earlier runs was written with an unquoted manual join, so
a rationale containing a comma or a newline spills over several lines. The reader
below re-joins those records; new runs use ``csv.writer`` and do not need it.
"""
import os
import sys
import csv
import argparse
import shutil

import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.direct_prompting.scoring import recover_verdict, is_refusal
from src.utils.paths import RESULTS_ROOT

BACKUP_NAME = "predictions_prereparse.csv"


def read_rationales(path: str) -> dict:
    """Map example_id -> full response text, tolerating the unquoted legacy format."""
    records, current, cid = {}, [], None
    with open(path, newline="") as f:
        first = f.readline()
        if not first:
            return {}
        # A well-formed file parses cleanly; fall back to line re-joining otherwise.
        try:
            f.seek(0)
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
            if list(df.columns[:2]) == ["example_id", "rationale"]:
                return dict(zip(df["example_id"], df["rationale"]))
        except pd.errors.ParserError:
            pass

    with open(path, newline="") as f:
        next(f)
        for line in f:
            head, _, rest = line.partition(",")
            # A new record begins when the line starts with a bare identifier.
            if _ and head and all(c.isalnum() or c in "-_." for c in head):
                if cid is not None:
                    records[cid] = "\n".join(current)
                cid, current = head, [rest.rstrip("\n")]
            else:
                current.append(line.rstrip("\n"))
    if cid is not None:
        records[cid] = "\n".join(current)
    return records


def classify(prediction: str, response: str) -> tuple:
    """Return (prediction, answer_source) for one row."""
    if prediction in ("Yes", "No"):
        return prediction, "tag"
    recovered = recover_verdict(response)
    if recovered is not None:
        return ("Yes" if recovered == 1 else "No"), "recovered"
    return "N/A", ("refusal" if is_refusal(response) else "unreadable")


def reparse_run(run_dir: str, apply: bool) -> dict:
    pred_path = os.path.join(run_dir, "predictions.csv")
    rat_path = os.path.join(run_dir, "rationales.csv")
    backup_path = os.path.join(run_dir, BACKUP_NAME)

    source_path = backup_path if os.path.isfile(backup_path) else pred_path
    df = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    rationales = read_rationales(rat_path) if os.path.isfile(rat_path) else {}

    predictions, sources = [], []
    for eid, prediction in zip(df["example_id"], df["prediction"]):
        new_pred, source = classify(prediction, rationales.get(str(eid), ""))
        predictions.append(new_pred)
        sources.append(source)

    counts = {k: sources.count(k) for k in ("tag", "recovered", "refusal", "unreadable")}
    counts["n"] = len(df)

    if apply:
        if not os.path.isfile(backup_path):
            shutil.copy2(pred_path, backup_path)
        out = df.copy()
        out["prediction"] = predictions
        out["answer_source"] = sources
        out.to_csv(pred_path, index=False, quoting=csv.QUOTE_MINIMAL)

    return counts


def find_runs(roots) -> list:
    runs = []
    for root in roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            if "predictions.csv" in filenames:
                runs.append(dirpath)
    return sorted(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+",
                        default=[os.path.join(RESULTS_ROOT, "direct_prompting_ablation")],
                        help="Directory trees to re-parse. Defaults to the ablation tree "
                             "only: the published direct_prompting/ results are left "
                             "untouched unless explicitly named.")
    parser.add_argument("--apply", action="store_true",
                        help="Rewrite predictions.csv. Without it, only report.")
    args = parser.parse_args()

    runs = find_runs(args.roots)
    if not runs:
        print("No runs found.")
        return

    print(f"{'run':52} {'n':>6} {'tag':>7} {'recov':>7} {'refus':>7} {'unread':>7}")
    totals = {k: 0 for k in ("n", "tag", "recovered", "refusal", "unreadable")}
    for run in runs:
        c = reparse_run(run, args.apply)
        for k in totals:
            totals[k] += c[k]
        label = run
        for root in args.roots:
            label = label.replace(root.rstrip("/") + "/", "")
        print(f"{label[:52]:52} {c['n']:6} {c['tag']:7} {c['recovered']:7} "
              f"{c['refusal']:7} {c['unreadable']:7}")

    n = max(totals["n"], 1)
    print(f"\n{len(runs)} runs, {totals['n']} rows: "
          f"{100*totals['tag']/n:.1f}% tagged, "
          f"{100*totals['recovered']/n:.1f}% recovered, "
          f"{100*totals['refusal']/n:.1f}% refusals, "
          f"{100*totals['unreadable']/n:.1f}% unreadable")
    if not args.apply:
        print("Nothing was changed. Re-run with --apply to rewrite predictions.csv.")


if __name__ == "__main__":
    main()
