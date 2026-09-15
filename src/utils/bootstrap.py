"""Bootstrap confidence intervals and paired significance tests over test-set predictions.

Why this exists
---------------
The reported metrics are single numbers computed on one test split.  Two
distinct questions need answering, and they need different machinery:

* *Would this number move if we had drawn a different test set?*  That is
  test-set sampling variance.  It is present even for a fully deterministic
  method (the train-free Boolean rules have no randomness at all), and it needs
  no extra experiment -- only the predictions already on disk.  This module
  answers it.
* *Would this number move if we retrained?*  That is seed variance, and it only
  exists for the trained baselines.  It requires re-running training; see
  :func:`hierarchical_bootstrap_ci` for combining the two once several seeds
  are available.

Pairing
-------
Every method is evaluated on the *same* test examples, so comparisons must
reuse the *same* resamples across methods (:func:`bootstrap_indices` is a pure
function of ``(n, n_boot, seed)``).  A paired bootstrap on the difference
cancels the variance the two methods share and is far more powerful than
checking whether two independent intervals overlap.

All metrics here are functions of the 2x2 confusion matrix only, and macro
averages follow scikit-learn's ``average="macro", zero_division=0`` convention
so that point estimates reproduce ``src.utils.compute_metrics`` exactly.
"""
import numpy as np

# Confusion-matrix cell encoding: cell = 2 * label + prediction
TN, FP, FN, TP = 0, 1, 2, 3
N_CELLS = 4

DEFAULT_N_BOOT = 10_000
DEFAULT_SEED = 12345
DEFAULT_ALPHA = 0.05


# ---------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------
def to_cells(y_pred, y_true) -> np.ndarray:
    """Encode per-example predictions as confusion-matrix cells.

    Returns an ``int8`` array with values in {TN, FP, FN, TP}.  Reducing each
    example to its cell is what lets every metric below be computed from
    counts alone.
    """
    y_pred = np.asarray(y_pred).astype(np.int64).ravel()
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    if y_pred.shape != y_true.shape:
        raise ValueError(f"Shape mismatch: preds {y_pred.shape} vs labels {y_true.shape}")
    if not np.isin(y_pred, (0, 1)).all() or not np.isin(y_true, (0, 1)).all():
        raise ValueError("Only binary 0/1 predictions and labels are supported")
    return (2 * y_true + y_pred).astype(np.int8)


def cell_counts(cells: np.ndarray) -> np.ndarray:
    """Total count per confusion cell, shape ``(4,)``."""
    return np.bincount(np.asarray(cells).ravel(), minlength=N_CELLS).astype(np.float64)


# ---------------------------------------------------------------------
# Metrics from confusion counts
# ---------------------------------------------------------------------
def _safe_div(num, den):
    """Elementwise division that yields 0 where the denominator is 0.

    Matches scikit-learn's ``zero_division=0``.
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.zeros(np.broadcast(num, den).shape, dtype=np.float64)
    np.divide(num, den, out=out, where=den != 0)
    return out


def metrics_from_counts(counts: np.ndarray) -> dict:
    """Compute every reported metric from confusion counts.

    ``counts`` has shape ``(..., 4)``, so this works both on a single
    confusion matrix and on a stack of bootstrap replicates.  Returns a dict of
    arrays shaped like ``counts[..., 0]``.

    `precision`, `recall` and `f1` are macro averages over both classes, which
    is what the paper reports.  The class-conditional error rates (FPR/FNR) and
    the prevalence gap are the quantities the reviewers asked to see separately.
    """
    counts = np.asarray(counts, dtype=np.float64)
    tn, fp, fn, tp = counts[..., TN], counts[..., FP], counts[..., FN], counts[..., TP]
    total = tn + fp + fn + tp

    # Positive class
    prec_1 = _safe_div(tp, tp + fp)
    rec_1 = _safe_div(tp, tp + fn)
    f1_1 = _safe_div(2 * prec_1 * rec_1, prec_1 + rec_1)
    # Negative class
    prec_0 = _safe_div(tn, tn + fn)
    rec_0 = _safe_div(tn, tn + fp)
    f1_0 = _safe_div(2 * prec_0 * rec_0, prec_0 + rec_0)

    pred_pos_rate = _safe_div(tp + fp, total)
    label_pos_rate = _safe_div(tp + fn, total)

    return {
        "accuracy": _safe_div(tp + tn, total),
        "precision": (prec_0 + prec_1) / 2.0,
        "recall": (rec_0 + rec_1) / 2.0,
        "f1": (f1_0 + f1_1) / 2.0,
        "precision_pos": prec_1,
        "recall_pos": rec_1,
        "f1_pos": f1_1,
        "fpr": _safe_div(fp, fp + tn),
        "fnr": _safe_div(fn, fn + tp),
        "pred_pos_rate": pred_pos_rate,
        "label_pos_rate": label_pos_rate,
        "prevalence_gap": np.abs(pred_pos_rate - label_pos_rate),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


METRIC_NAMES = (
    "f1", "accuracy", "precision", "recall",
    "precision_pos", "recall_pos", "f1_pos",
    "fpr", "fnr", "pred_pos_rate", "prevalence_gap",
)


def point_metrics(y_pred, y_true) -> dict:
    """Point estimates of every metric, with no resampling."""
    m = metrics_from_counts(cell_counts(to_cells(y_pred, y_true)))
    return {k: float(v) for k, v in m.items()}


# ---------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------
def bootstrap_indices(n: int, n_boot: int = DEFAULT_N_BOOT,
                      seed: int = DEFAULT_SEED) -> np.ndarray:
    """Resampling indices of shape ``(n_boot, n)``, drawn with replacement.

    A pure function of its arguments: calling it again with the same
    ``(n, n_boot, seed)`` reproduces the same resamples.  That is what makes
    comparisons across methods paired -- every method must be scored on these
    same rows.
    """
    rng = np.random.default_rng(seed)
    # int32 halves the footprint of the index matrix, which dominates memory
    # here (10k replicates x ~4k examples); test splits are far below 2**31.
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int32)


def _counts_over_resamples(cells: np.ndarray, indices: np.ndarray,
                           chunk_size: int = 512) -> np.ndarray:
    """Confusion counts per bootstrap replicate, shape ``(n_boot, 4)``.

    Processed in chunks of replicates so that peak memory stays bounded
    regardless of ``n_boot``.
    """
    cells = np.asarray(cells)
    n_boot = indices.shape[0]
    out = np.empty((n_boot, N_CELLS), dtype=np.float64)
    for start in range(0, n_boot, chunk_size):
        stop = min(start + chunk_size, n_boot)
        resampled = cells[indices[start:stop]]          # (chunk, n)
        for c in range(N_CELLS):
            out[start:stop, c] = (resampled == c).sum(axis=1)
    return out


def bootstrap_distribution(y_pred, y_true, metric: str = "f1",
                           n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                           indices: np.ndarray = None) -> np.ndarray:
    """Bootstrap replicates of one metric, shape ``(n_boot,)``."""
    cells = to_cells(y_pred, y_true)
    if indices is None:
        indices = bootstrap_indices(len(cells), n_boot, seed)
    counts = _counts_over_resamples(cells, indices)
    return metrics_from_counts(counts)[metric]


def bootstrap_ci(y_pred, y_true, metric: str = "f1", n_boot: int = DEFAULT_N_BOOT,
                 seed: int = DEFAULT_SEED, alpha: float = DEFAULT_ALPHA,
                 indices: np.ndarray = None) -> dict:
    """Percentile bootstrap CI for one metric on one set of predictions.

    Returns the point estimate, the CI bounds, the bootstrap standard error and
    the half-width, which is the "+/- x" most convenient to put in a table.
    """
    cells = to_cells(y_pred, y_true)
    if indices is None:
        indices = bootstrap_indices(len(cells), n_boot, seed)
    reps = metrics_from_counts(_counts_over_resamples(cells, indices))[metric]
    point = float(metrics_from_counts(cell_counts(cells))[metric])
    lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "metric": metric,
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(reps.std(ddof=1)),
        "half_width": float((hi - lo) / 2),
        "n": int(len(cells)),
        "n_boot": int(indices.shape[0]),
    }


# ---------------------------------------------------------------------
# Paired comparison between two methods
# ---------------------------------------------------------------------
def paired_bootstrap_diff(y_pred_a, y_pred_b, y_true, metric: str = "f1",
                          n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                          alpha: float = DEFAULT_ALPHA,
                          indices: np.ndarray = None) -> dict:
    """Paired bootstrap on ``metric(A) - metric(B)`` over shared resamples.

    Both methods are scored on identical resampled rows, so the shared
    test-set variance cancels.  ``significant`` is True when the CI for the
    difference excludes zero.  The p-value is the standard two-sided bootstrap
    proportion, floored at ``1/n_boot`` since it cannot resolve below its own
    resolution.
    """
    cells_a = to_cells(y_pred_a, y_true)
    cells_b = to_cells(y_pred_b, y_true)
    if len(cells_a) != len(cells_b):
        raise ValueError("Both methods must be scored on the same examples")
    if indices is None:
        indices = bootstrap_indices(len(cells_a), n_boot, seed)

    reps_a = metrics_from_counts(_counts_over_resamples(cells_a, indices))[metric]
    reps_b = metrics_from_counts(_counts_over_resamples(cells_b, indices))[metric]
    diff = reps_a - reps_b

    point_a = float(metrics_from_counts(cell_counts(cells_a))[metric])
    point_b = float(metrics_from_counts(cell_counts(cells_b))[metric])
    lo, hi = np.percentile(diff, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    n_boot_eff = len(diff)
    p_two_sided = 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())
    p_two_sided = min(1.0, max(p_two_sided, 1.0 / n_boot_eff))

    return {
        "metric": metric,
        "point_a": point_a,
        "point_b": point_b,
        "diff": point_a - point_b,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(diff.std(ddof=1)),
        "p_value": float(p_two_sided),
        "significant": bool(lo > 0 or hi < 0),
        "n": int(len(cells_a)),
        "n_boot": int(n_boot_eff),
    }


def mcnemar(y_pred_a, y_pred_b, y_true, exact: bool = True) -> dict:
    """McNemar's test on the discordant predictions of two methods.

    Complements the paired bootstrap: it tests whether the two methods'
    *error patterns* differ, using only the examples where exactly one of them
    is right, and it is exact rather than resampled.  It speaks about accuracy,
    not about F1, so report it alongside the bootstrap rather than instead.

    ``b`` counts examples where A is right and B is wrong; ``c`` the converse.
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    ok_a = np.asarray(y_pred_a).astype(np.int64).ravel() == y_true
    ok_b = np.asarray(y_pred_b).astype(np.int64).ravel() == y_true

    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    n_disc = b + c

    if n_disc == 0:
        return {"b": b, "c": c, "n_discordant": 0, "statistic": 0.0,
                "p_value": 1.0, "significant": False, "exact": exact}

    if exact:
        from scipy.stats import binomtest
        p = binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue
        stat = float(min(b, c))
    else:
        # Continuity-corrected chi-square approximation
        from scipy.stats import chi2
        stat = (abs(b - c) - 1.0) ** 2 / n_disc
        p = float(chi2.sf(stat, df=1))

    return {"b": b, "c": c, "n_discordant": n_disc, "statistic": float(stat),
            "p_value": float(p), "significant": bool(p < DEFAULT_ALPHA), "exact": exact}


# ---------------------------------------------------------------------
# Combining test-set and seed variance
# ---------------------------------------------------------------------
def hierarchical_bootstrap_ci(preds_per_seed, y_true, metric: str = "f1",
                              n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                              alpha: float = DEFAULT_ALPHA) -> dict:
    """CI that accounts for both test-set sampling and training-seed variance.

    ``preds_per_seed`` is one prediction vector per training seed, all on the
    same test examples.  Each bootstrap replicate draws a seed uniformly *and*
    resamples the examples, so the interval reflects both levels at once.

    With a single seed this degenerates to :func:`bootstrap_ci`, which is
    exactly the right behaviour: no seed variance is observable, so none is
    reported.  ``seed_sd`` is the between-seed spread of the point estimates,
    worth reporting on its own because it isolates the component that the extra
    training runs buy.
    """
    cells = [to_cells(p, y_true) for p in preds_per_seed]
    n_seeds = len(cells)
    if n_seeds == 0:
        raise ValueError("Need at least one seed")
    n = len(cells[0])
    if any(len(c) != n for c in cells):
        raise ValueError("All seeds must be scored on the same examples")

    indices = bootstrap_indices(n, n_boot, seed)
    rng = np.random.default_rng(seed + 1)
    which_seed = rng.integers(0, n_seeds, size=n_boot)

    reps = np.empty(n_boot, dtype=np.float64)
    for s in range(n_seeds):
        mask = which_seed == s
        if not mask.any():
            continue
        counts = _counts_over_resamples(cells[s], indices[mask])
        reps[mask] = metrics_from_counts(counts)[metric]

    per_seed_points = np.array(
        [float(metrics_from_counts(cell_counts(c))[metric]) for c in cells])
    lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "metric": metric,
        "point": float(per_seed_points.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(reps.std(ddof=1)),
        "seed_sd": float(per_seed_points.std(ddof=1)) if n_seeds > 1 else 0.0,
        "per_seed": per_seed_points.tolist(),
        "n_seeds": n_seeds,
        "n": int(n),
        "n_boot": int(n_boot),
    }
