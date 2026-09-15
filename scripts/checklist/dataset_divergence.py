#!/usr/bin/env python3
"""Do the benchmarks label the same content differently, or hold different content?

Reviewer #1 objects that a low NMI does not establish that a corpus follows a
different definition of hate speech, and the objection is correct: NMI also
falls when labels are noisy, when a corpus is harder, or when the checklist
answers are less accurate on it. Low mutual information is compatible with an
identical definition applied to messier data.

The checklist makes a sharper test possible. Its ten answers characterise a text
independently of any corpus, so two benchmarks can be compared *at fixed answer
pattern*, which separates two things that a marginal comparison confounds:

``composition``  how differently the corpora are distributed over answer
                 patterns, i.e. what kind of content they contain. Two corpora
                 can differ arbitrarily here while applying the same criterion.
``criterion``    how differently they label the *same* answer pattern. This is
                 where a definition lives: if texts that the checklist describes
                 identically are hate in one corpus and not in another, the
                 corpora are not measuring the same thing.

Both are reported. The composition term is the Jensen-Shannon divergence between
the pattern distributions; the criterion term is the JS divergence between the
label distributions conditional on the pattern, averaged over shared patterns
and weighted by their mass. Jensen-Shannon rather than KL because states with a
pure label make KL infinite, and because a symmetric, bounded quantity is what a
table of pairwise comparisons needs.

The criterion term also needs a floor: with finitely many examples per pattern,
two samples of the *same* corpus already disagree. That floor is measured by
splitting each corpus in half at random and running the identical computation
between the halves. A pairwise value only means something above its own floor,
so the floor is reported on the diagonal of the same table.

Writes ``dataset_divergence.csv`` (one row per model and dataset pair) and
``dataset_divergence_null.csv`` (the split-half floors).
"""
import os
import sys
import argparse
import itertools
import importlib.util

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.paths import ANALYSIS_ROOT

_spec = importlib.util.spec_from_file_location(
    "_state_space", os.path.join(current_dir, "state_space_coverage.py"))
SS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SS)
BA = SS.BA

QUESTION_COLS = SS.QUESTION_COLS
DATASETS = ["ethos", "hatecheck", "hatexplain", "measuring_hate_speech", "stormfront"]
MIN_COUNT = 10        # examples of a pattern required in *each* corpus
N_SPLITS = 10         # random halvings per corpus for the sanity check
N_PERM = 500          # within-pattern label permutations per pair


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.where((p <= 0) | (p >= 1), 0.0, h)


def js_bernoulli(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence between Bernoulli(p) and Bernoulli(q), in bits.

    Bounded by 1, symmetric, and finite even when one side is a pure label --
    which KL is not, and pure states are common here.
    """
    m = (p + q) / 2
    return binary_entropy(m) - (binary_entropy(p) + binary_entropy(q)) / 2


def js_categorical(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two distributions over patterns."""
    m = (p + q) / 2
    keep = m > 0
    p, q, m = p[keep], q[keep], m[keep]
    def _kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())
    return (_kl(p, m) + _kl(q, m)) / 2


def load(model: str, dataset: str) -> pd.DataFrame:
    df = BA.TF.load_split(BA.checklist_version_key(BA.VERSION, model), dataset,
                          "test", BA.CHECKLIST_ROOT)
    df = BA.TF.normalize_questions(df, QUESTION_COLS)
    return pd.DataFrame({
        "state": SS.encode(df[QUESTION_COLS].to_numpy()),
        "y": df["label"].to_numpy().astype(int),
    })


def per_state(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("state").y.agg(["mean", "size"]).rename(
        columns={"mean": "p", "size": "n"})


def criterion_terms(a: pd.DataFrame, b: pd.DataFrame) -> tuple:
    """Per-pattern label rates and weights, over every pattern both corpora hold.

    No occupancy threshold: a pattern with two examples is kept, and the bias it
    introduces is removed afterwards by permutation rather than by discarding
    it. Patterns realised by only one corpus are necessarily out -- there is no
    conditional label rate on the other side to compare against, which is an
    absence of data rather than a shortage of it.

    Weights are each pattern's mass relative to its own corpus, averaged, so
    both corpora have an equal say in which patterns matter regardless of their
    sizes.
    """
    sa, sb = per_state(a), per_state(b)
    shared = sa.join(sb, how="inner", lsuffix="_a", rsuffix="_b")
    if shared.empty:
        return None
    w = (shared.n_a.to_numpy(dtype=float) / len(a)
         + shared.n_b.to_numpy(dtype=float) / len(b)) / 2
    w /= w.sum()
    return shared, w


def _divergence_from_rates(p_a: np.ndarray, p_b: np.ndarray,
                           w: np.ndarray) -> tuple:
    js = float((w * js_bernoulli(p_a, p_b)).sum())
    gap = float((w * np.abs(p_a - p_b)).sum())
    return js, gap


def criterion_divergence(a: pd.DataFrame, b: pd.DataFrame, n_perm: int,
                         seed: int) -> dict:
    """Divergence in P(Y | pattern), with its finite-sample bias removed.

    The plug-in divergence is badly biased upwards when bins are thin: a pattern
    with one example on each side has label rates of exactly 0 or 1, so the
    Jensen-Shannon term between them is maximal whether or not the corpora
    actually judge that pattern differently. Discarding thin bins costs a third
    of each corpus and biases what remains towards frequent patterns, so instead
    the bias is measured and subtracted.

    The null holds "the two corpora apply one criterion" while keeping
    everything else identical. It is obtained by permuting labels *within each
    pattern*, which preserves the pattern distribution of each corpus, the
    number of examples each contributes to every bin, and the pooled label rate
    of every bin -- so bins stay exactly as thin as they are -- while destroying
    any association between corpus and label at fixed pattern. Whatever
    divergence survives that is what thin bins manufacture.
    """
    terms = criterion_terms(a, b)
    if terms is None:
        return {"n_shared_states": 0, "coverage_a": 0.0, "coverage_b": 0.0,
                "criterion_js": np.nan, "expected_label_gap": np.nan,
                "criterion_js_null": np.nan, "expected_label_gap_null": np.nan,
                "criterion_js_excess": np.nan, "expected_label_gap_excess": np.nan,
                "criterion_z": np.nan}
    shared, w = terms
    obs_js, obs_gap = _divergence_from_rates(
        shared.p_a.to_numpy(), shared.p_b.to_numpy(), w)

    # Pool the two corpora over the shared patterns, keeping which side each
    # example came from, and index patterns 0..k-1 in the order of `shared`.
    keep = shared.index
    code = pd.Series(np.arange(len(keep)), index=keep)
    pa = a[a.state.isin(keep)]
    pb = b[b.state.isin(keep)]
    idx = np.concatenate([code.loc[pa.state].to_numpy(),
                          code.loc[pb.state].to_numpy()])
    y = np.concatenate([pa.y.to_numpy(), pb.y.to_numpy()]).astype(float)
    is_b = np.concatenate([np.zeros(len(pa), bool), np.ones(len(pb), bool)])

    # Sort the pool by pattern. The permutation below reorders labels within
    # blocks of equal `idx`, which only coincides with "within each pattern" if
    # the pool is grouped by pattern to begin with; otherwise labels move across
    # patterns, which destroys the pattern-label association as well and inflates
    # the null instead of isolating the thin-bin bias.
    grouped = np.argsort(idx, kind="stable")
    idx, y, is_b = idx[grouped], y[grouped], is_b[grouped]

    n_a_bin = shared.n_a.to_numpy(dtype=float)
    n_b_bin = shared.n_b.to_numpy(dtype=float)
    k = len(keep)

    rng = np.random.default_rng(seed)
    js_null = np.empty(n_perm)
    gap_null = np.empty(n_perm)
    for i in range(n_perm):
        # Sorting by (pattern, random) permutes labels within each pattern only.
        order = np.lexsort((rng.random(len(y)), idx))
        y_perm = y[order]
        # `idx` is unchanged, so bin membership and per-side counts are intact.
        sum_b = np.bincount(idx[is_b], weights=y_perm[is_b], minlength=k)
        sum_all = np.bincount(idx, weights=y_perm, minlength=k)
        js_null[i], gap_null[i] = _divergence_from_rates(
            (sum_all - sum_b) / n_a_bin, sum_b / n_b_bin, w)

    sd = js_null.std(ddof=1)
    return {
        "n_shared_states": int(k),
        "coverage_a": float(shared.n_a.sum() / len(a)),
        "coverage_b": float(shared.n_b.sum() / len(b)),
        "criterion_js": obs_js,
        "expected_label_gap": obs_gap,
        "criterion_js_null": float(js_null.mean()),
        "expected_label_gap_null": float(gap_null.mean()),
        "criterion_js_excess": obs_js - float(js_null.mean()),
        "expected_label_gap_excess": obs_gap - float(gap_null.mean()),
        "criterion_z": float((obs_js - js_null.mean()) / sd) if sd > 0 else np.nan,
    }


def exclusivity(a: pd.DataFrame, b: pd.DataFrame, min_count: int) -> dict:
    """Which patterns one corpus realises and the other does not.

    Two quantities, because they answer different questions: how many patterns
    are exclusive (a property of the repertoire) and how much of the corpus sits
    in them (whether that exclusivity matters). A corpus can hold many exclusive
    patterns that between them cover almost nothing.

    Patterns present in both but too thin to estimate are counted separately,
    since they are excluded from the criterion term for a different reason --
    lack of density rather than lack of overlap -- and they turn out to be the
    larger share.
    """
    sa, sb = per_state(a), per_state(b)
    only_a = sa.index.difference(sb.index)
    only_b = sb.index.difference(sa.index)
    both = sa.index.intersection(sb.index)
    thin = [s for s in both
            if sa.loc[s, "n"] < min_count or sb.loc[s, "n"] < min_count]
    return {
        "patterns_only_a": int(len(only_a)),
        "patterns_only_b": int(len(only_b)),
        "patterns_shared_any": int(len(both)),
        "mass_only_a": float(sa.loc[only_a, "n"].sum() / len(a)),
        "mass_only_b": float(sb.loc[only_b, "n"].sum() / len(b)),
        "mass_thin_a": float(sa.loc[thin, "n"].sum() / len(a)) if thin else 0.0,
        "mass_thin_b": float(sb.loc[thin, "n"].sum() / len(b)) if thin else 0.0,
    }


def frequency_divergence(a: pd.DataFrame, b: pd.DataFrame, n_perm: int,
                         seed: int) -> dict:
    """Divergence in how often each shared pattern occurs, with its bias removed.

    Restricted to the patterns both corpora realise and renormalised over them,
    so this is comparable with the criterion term: same support, same rows, and
    it isolates whether the two corpora *populate* that shared region in the
    same proportions. Two corpora can agree on the label of every shared pattern
    and still differ here, and that difference is part of what a supervised model
    fitted on one of them absorbs -- it is the distribution of inputs the
    classifier is optimised for.

    The plug-in Jensen-Shannon divergence between two multinomials is biased
    upwards when patterns are thinly populated, exactly as the criterion term
    was. The null keeps the pooled pattern distribution and both sample sizes
    and only reassigns which corpus each example belongs to, so what survives is
    what finite samples of one distribution produce on their own.
    """
    sa, sb = per_state(a), per_state(b)
    shared = sa.index.intersection(sb.index)
    if len(shared) < 2:
        return {"freq_js": np.nan, "freq_js_null": np.nan,
                "freq_js_excess": np.nan, "freq_z": np.nan}

    na = sa.loc[shared, "n"].to_numpy(dtype=float)
    nb = sb.loc[shared, "n"].to_numpy(dtype=float)
    obs = js_categorical(na / na.sum(), nb / nb.sum())

    # Pool of pattern indices, with the per-corpus totals to preserve.
    pool = np.repeat(np.arange(len(shared)), (na + nb).astype(int))
    size_a = int(na.sum())
    rng = np.random.default_rng(seed)
    vals = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(pool)
        ca = np.bincount(pool[:size_a], minlength=len(shared)).astype(float)
        cb = np.bincount(pool[size_a:], minlength=len(shared)).astype(float)
        vals[i] = js_categorical(ca / ca.sum(), cb / cb.sum())
    null = float(vals.mean())
    sd = float(vals.std(ddof=1))
    return {"freq_js": float(obs), "freq_js_null": null,
            "freq_js_excess": float(obs - null),
            "freq_z": float((obs - null) / sd) if sd > 0 else np.nan}


def composition_divergence(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Divergence in P(pattern): how differently the corpora are composed."""
    states = np.union1d(a.state.unique(), b.state.unique())
    pa = a.state.value_counts().reindex(states, fill_value=0).to_numpy(dtype=float)
    pb = b.state.value_counts().reindex(states, fill_value=0).to_numpy(dtype=float)
    return js_categorical(pa / pa.sum(), pb / pb.sum())


def split_half_control(df: pd.DataFrame, n_perm: int, n_splits: int,
                       seed: int) -> dict:
    """Sanity check: the corrected divergence between two halves of one corpus.

    The halves share a definition by construction, so a correct estimator must
    return an excess of approximately zero here. This is not the reference the
    pairwise comparisons are read against -- each pair has its own permutation
    null -- but a check that the correction does what it claims.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    excess_js, excess_gap, obs_js = [], [], []
    for _ in range(n_splits):
        rng.shuffle(idx)
        half = len(df) // 2
        r = criterion_divergence(df.iloc[idx[:half]], df.iloc[idx[half:]],
                                 n_perm, seed)
        if r["n_shared_states"]:
            excess_js.append(r["criterion_js_excess"])
            excess_gap.append(r["expected_label_gap_excess"])
            obs_js.append(r["criterion_js"])
    if not excess_js:
        return {"criterion_js": np.nan, "criterion_js_excess": np.nan,
                "expected_label_gap_excess": np.nan}
    return {"criterion_js": float(np.mean(obs_js)),
            "criterion_js_excess": float(np.mean(excess_js)),
            "expected_label_gap_excess": float(np.mean(excess_gap))}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--models", default=",".join(BA.MODELS))
    parser.add_argument("--min-count", type=int, default=MIN_COUNT,
                        help="Occupancy threshold for the exclusivity columns "
                             "only; the divergence itself uses every shared "
                             "pattern.")
    parser.add_argument("--n-perm", type=int, default=N_PERM,
                        help="Within-pattern label permutations per pair.")
    parser.add_argument("--n-perm-control", type=int, default=100,
                        help="Permutations for the split-half sanity check.")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    rows, nulls = [], []
    for model in models:
        loaded = {}
        for d in datasets:
            try:
                loaded[d] = load(model, d)
            except FileNotFoundError:
                pass
        if len(loaded) < 2:
            print(f"  ! {model}: fewer than two datasets available")
            continue

        for d, df in loaded.items():
            f = split_half_control(df, args.n_perm_control, args.n_splits,
                                   args.seed)
            nulls.append({"model": model, "model_group": BA.MODEL_TO_GROUP.get(model),
                          "dataset": d, "n": len(df), **f})

        for a, b in itertools.combinations(sorted(loaded), 2):
            r = criterion_divergence(loaded[a], loaded[b], args.n_perm,
                                     args.seed)
            rows.append({
                "model": model, "model_group": BA.MODEL_TO_GROUP.get(model),
                "dataset_a": a, "dataset_b": b,
                "n_a": len(loaded[a]), "n_b": len(loaded[b]),
                "prevalence_a": float(loaded[a].y.mean()),
                "prevalence_b": float(loaded[b].y.mean()),
                "composition_js": composition_divergence(loaded[a], loaded[b]),
                **r,
                **frequency_divergence(loaded[a], loaded[b], args.n_perm,
                                       args.seed),
                **exclusivity(loaded[a], loaded[b], args.min_count),
            })
        print(f"  {model:13} done")

    df = pd.DataFrame(rows)
    nl = pd.DataFrame(nulls)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, "dataset_divergence.csv"), index=False)
    nl.to_csv(os.path.join(args.out_dir, "dataset_divergence_null.csv"), index=False)
    print(f"\nwrote dataset_divergence.csv ({len(df)} rows) and "
          f"dataset_divergence_null.csv ({len(nl)} rows)\n")

    if df.empty:
        return

    # Averaged over models: the pairwise picture the table will show.
    print("Averaged over models. `gap` is the expected difference in P(hate) at "
          "equal checklist pattern.")
    print(f"{'pair':34}{'bins':>6}{'cover':>7}"
          f"{'freq':>7}{'fnull':>7}{'fexc':>7}{'fz':>7}"
          f"{'crit':>7}{'cnull':>7}{'cexc':>7}{'cz':>7}{'gapexc':>8}")
    rank = df.groupby(["dataset_a", "dataset_b"]).criterion_js_excess.mean(
        ).sort_values(ascending=False)
    for (a, b) in rank.index:
        sub = df[(df.dataset_a == a) & (df.dataset_b == b)]
        cov = (sub.coverage_a.mean() + sub.coverage_b.mean()) / 2
        print(f"{a[:15]+' / '+b[:15]:34}{sub.n_shared_states.mean():>6.0f}"
              f"{cov:>7.2f}"
              f"{sub.freq_js.mean():>7.3f}{sub.freq_js_null.mean():>7.3f}"
              f"{sub.freq_js_excess.mean():>7.3f}{sub.freq_z.mean():>7.1f}"
              f"{sub.criterion_js.mean():>7.3f}{sub.criterion_js_null.mean():>7.3f}"
              f"{sub.criterion_js_excess.mean():>7.3f}{sub.criterion_z.mean():>7.1f}"
              f"{sub.expected_label_gap_excess.mean():>8.3f}")

    print(f"\nSanity check: same corpus split in half (one definition by "
          f"construction, so the excess should be near zero)")
    print(f"{'dataset':24}{'crit':>8}{'excess':>9}{'gap excess':>12}")
    for d, sub in nl.groupby("dataset"):
        print(f"{d:24}{sub.criterion_js.mean():>8.3f}"
              f"{sub.criterion_js_excess.mean():>9.3f}"
              f"{sub.expected_label_gap_excess.mean():>12.3f}")


if __name__ == "__main__":
    main()
