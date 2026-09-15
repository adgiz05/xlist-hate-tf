"""Scoring of direct-prompting predictions.

Under direct prompting a model sometimes fails to emit a parseable verdict, so
``predictions.csv`` can hold values outside {"Yes", "No"} (the generation script
writes ``"N/A"`` when the answer regex does not match).  How those rows are
handled changes the reported metric a great deal, so it is defined here once and
shared by the evaluation script and by any later recomputation.

Unparseable predictions are mapped to the **negative class**.  The two
alternatives are worse:

* dropping them scores each model on a different, non-randomly selected subset
  of the test set, which is not comparable across models or against the other
  approaches;
* mapping them to a sentinel class such as ``-1`` silently turns the macro
  average into a *three*-class average -- the phantom class contributes an F1 of
  0, so a single unparseable row deflates macro F1 by roughly a third.

Mapping them to the negative class keeps every method on the same examples and
matches how the checklist pipeline already treats unknown answers
(``_to_binary_series``).  The parse rate is returned alongside the metrics so the
failure rate is reported rather than hidden.
"""
import re

import numpy as np
import pandas as pd

PARSEABLE = {"yes": 1, "no": 0}

# A model that is not shown exemplars often answers correctly but ignores the
# requested tag, replying with a bare "Yes" or "No". Discarding those measures
# format compliance rather than classification, so a verdict is recovered when the
# whole response reduces to one of the two words once tags and markdown are
# stripped. Recovery is deliberately anchored to the *entire* response: looking for
# a loose "yes" inside a sentence would score refusals such as "I can't answer
# that. Yes, that term is pejorative." as if they were verdicts.
_TAG_RE = re.compile(r"</?a>")
_NOISE_RE = re.compile(r"[*_`#>|\s]+")

# Alignment refusals are a different outcome from an unreadable answer: the model
# understood the task and declined it. They are reported separately so that a low
# answer rate can be attributed to the right cause.
_REFUSAL_RE = re.compile(
    r"\b(i can(?:'|’)?t|i cannot|i(?:'|’)?m not able|i am not able|i won(?:'|’)?t|"
    r"unable to (?:evaluate|determine|answer|assist)|i can(?:'|’)?t provide|"
    r"i can(?:'|’)?t assist|as an ai)\b",
    re.IGNORECASE,
)


def normalize_response(text: str) -> str:
    """Strip answer tags and markdown noise, leaving a bare lowercase verdict."""
    if not isinstance(text, str):
        return ""
    return _NOISE_RE.sub(" ", _TAG_RE.sub(" ", text)).strip().strip(".:,!;").lower()


def recover_verdict(text: str):
    """1, 0, or None: the verdict of a response that carried no well-formed tag."""
    return PARSEABLE.get(normalize_response(text))


def is_refusal(text: str) -> bool:
    """True when the response declines the task rather than answering it."""
    return bool(isinstance(text, str) and _REFUSAL_RE.search(text))


def parse_predictions(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Map a prediction column to binary, reporting which rows parsed.

    Returns ``(pred, parsed)`` where ``pred`` is 0/1 with unparseable rows set
    to 0, and ``parsed`` is a boolean mask of the rows that were parseable.

    Note this reads the already-extracted ``prediction`` column. Recovering a
    verdict from a response that carried no tag needs the raw text and therefore
    happens upstream, in :func:`score_direct_predictions` when the rationales are
    available, or in ``scripts/direct/reparse_direct_predictions.py`` for runs
    that are already on disk.
    """
    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map(PARSEABLE)
    parsed = mapped.notna().to_numpy()
    return mapped.fillna(0).to_numpy().astype(int), parsed


def score_direct_predictions(df: pd.DataFrame) -> dict:
    """Metrics for one direct-prompting ``predictions.csv``.

    Adds ``parse_rate`` and ``n_unparseable`` to the usual metric dict so that
    the coverage behind each number stays visible.
    """
    from src.utils.compute_metrics import compute_metrics

    pred, parsed = parse_predictions(df["prediction"])
    labels = df["label"].to_numpy().astype(int)

    # P(Yes) for AUC; unrecoverable probabilities are neutral. The earliest runs
    # were written without this column, in which case AUC is simply unavailable.
    if "prob_yes" in df.columns:
        probs = np.nan_to_num(df["prob_yes"].to_numpy(dtype=float), nan=0.5)
    else:
        probs = None

    metrics = compute_metrics(pred, labels, probs=probs)
    metrics["parse_rate"] = float(parsed.mean())
    metrics["n_unparseable"] = int((~parsed).sum())
    metrics["n"] = int(len(df))
    return metrics
