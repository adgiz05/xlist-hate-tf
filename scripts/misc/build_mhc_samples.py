#!/usr/bin/env python3
"""Build the cross-lingual evaluation samples from Multilingual HateCheck.

Reviewers note that the paper reports no cross-lingual evaluation. Multilingual
HateCheck (MHC) is the right instrument for that gap: it is the same suite of
functional tests, adapted by native speakers into ten languages, with one
taxonomy and one label scheme throughout. That matters more than corpus size
here -- in a corpus assembled from a different source per language, a drop
cannot be attributed to the language rather than to a different annotation
scheme, and the confound sits exactly on the variable of interest.

The English side is ``Paul/hatecheck``, which is byte-identical in size and
prevalence to the HateCheck already used in the paper, so English is a member of
this family rather than an approximation of it.

Sampling
--------
Each language is subsampled to ``--n`` cases stratified by ``functionality``,
allocated proportionally to the strata of the full suite. Stratifying on the
functional test rather than on the label keeps every kind of case (slurs,
negation, counter-speech, reclaimed slurs, ...) present in the sample and lets
the per-functionality breakdown be computed later; class prevalence follows,
since the label is largely determined by the functionality.

Samples are drawn independently per language, because MHC cases are adaptations
rather than sentence-aligned translations and the languages differ in size. So
comparisons *between* languages are unpaired, whereas comparisons *between
approaches within* a language are paired on the same cases -- which is where the
paired bootstrap is applied.

Writes one dataset per language under ``<data>/mhc_<language>`` in the same
``{text, label, example_id}`` layout as the existing benchmarks, so the
generation and evaluation scripts need no special case. Also writes
``mhc_sample_composition.csv`` recording what was drawn.
"""
import os
import sys
import argparse

os.environ["HF_HUB_OFFLINE"] = "0"

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.paths import DATA_ROOT, ANALYSIS_ROOT

# English first: it is the reference the other languages are compared against.
LANGUAGES = [
    ("english", "Paul/hatecheck"),
    ("arabic", "Paul/hatecheck-arabic"),
    ("dutch", "Paul/hatecheck-dutch"),
    ("french", "Paul/hatecheck-french"),
    ("german", "Paul/hatecheck-german"),
    ("hindi", "Paul/hatecheck-hindi"),
    ("italian", "Paul/hatecheck-italian"),
    ("mandarin", "Paul/hatecheck-mandarin"),
    ("polish", "Paul/hatecheck-polish"),
    ("portuguese", "Paul/hatecheck-portuguese"),
    ("spanish", "Paul/hatecheck-spanish"),
]

# Writing system, so that degradation can be read against distance from the
# training language instead of against a bare "not English".
SCRIPT = {
    "english": "Latin", "dutch": "Latin", "french": "Latin", "german": "Latin",
    "italian": "Latin", "polish": "Latin", "portuguese": "Latin",
    "spanish": "Latin", "arabic": "Arabic", "hindi": "Devanagari",
    "mandarin": "Han",
}

LABEL_MAP = {"hateful": 1, "non-hateful": 0}
DEFAULT_N = 500
SAMPLE_SEED = 42


def allocate(strata_sizes: pd.Series, n: int) -> dict:
    """Proportional allocation of ``n`` across strata, largest-remainder.

    Every stratum present in the suite gets at least one case, so a rare
    functional test is not dropped by rounding; the remainder is distributed by
    largest fractional part, which keeps the allocation summing to ``n``.
    """
    total = int(strata_sizes.sum())
    n = min(n, total)
    exact = strata_sizes / total * n
    take = np.minimum(np.maximum(np.floor(exact), 1), strata_sizes).astype(int)

    # Reconcile with n: give out (or claw back) by largest fractional part.
    order = (exact - np.floor(exact)).sort_values(ascending=False).index
    while take.sum() < n:
        moved = False
        for s in order:
            if take[s] < strata_sizes[s]:
                take[s] += 1
                moved = True
                if take.sum() == n:
                    break
        if not moved:
            break
    while take.sum() > n:
        for s in reversed(list(order)):
            if take[s] > 1:
                take[s] -= 1
                if take.sum() == n:
                    break
    return take.to_dict()


def build(language: str, repo: str, n: int, seed: int):
    from datasets import load_dataset, Dataset, DatasetDict

    ds = load_dataset(repo)
    split = "test" if "test" in ds else list(ds.keys())[0]
    df = ds[split].to_pandas()

    unknown = set(df["label_gold"].unique()) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"{language}: unexpected label_gold values {unknown}")

    sizes = df.groupby("functionality").size()
    take = allocate(sizes, n)

    parts = []
    for functionality, k in take.items():
        stratum = df[df.functionality == functionality]
        parts.append(stratum.sample(n=k, random_state=seed))
    sample = pd.concat(parts)
    # Restore suite order so the sample reads like a shortened suite.
    id_col = "case_id" if "case_id" in sample.columns else "mhc_case_id"
    sample = sample.sort_values(id_col).reset_index(drop=True)

    out = pd.DataFrame({
        "text": sample["test_case"].astype(str).str.strip(),
        "label": sample["label_gold"].map(LABEL_MAP).astype(int),
        "example_id": np.arange(len(sample)),
    })

    # Kept for the analysis, not consumed by the generation scripts.
    meta = pd.DataFrame({
        "example_id": out["example_id"],
        "language": language,
        "script": SCRIPT[language],
        "functionality": sample["functionality"].values,
        "source_case_id": sample[id_col].astype(str).values,
        "target_ident": sample.get("target_ident", pd.Series([None] * len(sample))).values,
        # Only the non-English suites carry native-annotator agreement.
        "disagreement_in_case": (sample["disagreement_in_case"].values
                                 if "disagreement_in_case" in sample.columns
                                 else [None] * len(sample)),
    })
    return out, meta, len(df), int(sizes.size)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=DEFAULT_N,
                        help="Cases per language.")
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    parser.add_argument("--languages", type=str, default="",
                        help="Comma-separated subset; default is all eleven.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be written without writing it.")
    args = parser.parse_args()

    wanted = [l.strip() for l in args.languages.split(",") if l.strip()]
    langs = [(l, r) for l, r in LANGUAGES if not wanted or l in wanted]

    from datasets import Dataset, DatasetDict

    rows, metas = [], []
    print(f"{'language':13}{'script':12}{'suite':>7}{'func':>6}{'drawn':>7}"
          f"{'pos':>7}{'prev':>7}")
    for language, repo in langs:
        out, meta, suite_n, n_func = build(language, repo, args.n, args.seed)
        pos = int(out.label.sum())
        prev = pos / len(out)
        print(f"{language:13}{SCRIPT[language]:12}{suite_n:>7}{n_func:>6}"
              f"{len(out):>7}{pos:>7}{prev:>7.3f}")

        target = os.path.join(args.data_root, f"mhc_{language}")
        if not args.dry_run:
            DatasetDict({"test": Dataset.from_pandas(out, preserve_index=False)}
                        ).save_to_disk(target)
        rows.append({"language": language, "script": SCRIPT[language],
                     "repo": repo, "suite_n": suite_n, "n_functionalities": n_func,
                     "drawn": len(out), "positives": pos, "prevalence": prev,
                     "path": target})
        metas.append(meta)

    summary = pd.DataFrame(rows)
    if args.dry_run:
        print("\n(dry run: nothing written)")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    summary.to_csv(os.path.join(args.out_dir, "mhc_sample_composition.csv"),
                   index=False)
    pd.concat(metas).to_csv(os.path.join(args.out_dir, "mhc_sample_cases.csv"),
                            index=False)
    print(f"\nwrote {len(summary)} datasets under {args.data_root}/mhc_*")
    print(f"wrote mhc_sample_composition.csv and mhc_sample_cases.csv "
          f"in {args.out_dir}")
    print(f"\nprevalence range: {summary.prevalence.min():.3f}-"
          f"{summary.prevalence.max():.3f} "
          f"(English {summary[summary.language=='english'].prevalence.iloc[0]:.3f})")


if __name__ == "__main__":
    main()
