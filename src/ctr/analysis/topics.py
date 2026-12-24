"""Trending-term detection and NMF topic modelling."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import false_discovery_control, fisher_exact
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer

logger = logging.getLogger(__name__)

LATEX_STOP_WORDS = {
    "alpha",
    "approx",
    "beta",
    "begin",
    "cdot",
    "data",
    "df",
    "end",
    "exp",
    "family",
    "frac",
    "ge",
    "hat",
    "infty",
    "int",
    "intercept",
    "lambda",
    "ldots",
    "left",
    "le",
    "library",
    "log",
    "mathcal",
    "mathbb",
    "mathrm",
    "mathbf",
    "mu",
    "neq",
    "partial",
    "prime",
    "pr",
    "right",
    "sigma",
    "sqrt",
    "std",
    "sum",
    "summary",
    "text",
    "theta",
    "tilde",
    "times",
}
STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) | LATEX_STOP_WORDS)
COUNT_PARAMS: dict[str, Any] = {
    "stop_words": STOP_WORDS,
    "ngram_range": (1, 2),
    "min_df": 5,
    "token_pattern": r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
}
MAX_TOPIC_TERMS = 4000
MAX_TREND_TERMS = 3000
RANDOM_STARTS = 5
RANDOM_STATE = 42
MIN_TREND_COUNT = 5
MAX_FALSE_DISCOVERY_RATE = 0.05
TREND_COLUMNS = [
    "term",
    "kind",
    "current_count",
    "prior_count",
    "delta",
    "change",
    "z_score",
    "p_value",
    "q_value",
    "significant",
]
BOILERPLATE_TERMS = {
    "anyone",
    "approach",
    "based",
    "best",
    "calculate",
    "calculation",
    "case",
    "cases",
    "data",
    "difference",
    "different",
    "example",
    "examples",
    "explain",
    "false",
    "good",
    "help",
    "high",
    "interpret",
    "interpretation",
    "know",
    "like",
    "make",
    "many",
    "method",
    "methods",
    "much",
    "need",
    "one",
    "please",
    "point",
    "possible",
    "problem",
    "problems",
    "question",
    "questions",
    "result",
    "results",
    "someone",
    "still",
    "thank",
    "thanks",
    "three",
    "time",
    "times",
    "true",
    "two",
    "understand",
    "understanding",
    "use",
    "used",
    "using",
    "value",
    "values",
    "want",
    "way",
    "work",
    "works",
}


def _documents(df: pd.DataFrame) -> pd.Series:
    title = df.get("title", pd.Series("", index=df.index)).fillna("").astype(str)
    body = df.get("body_text", pd.Series("", index=df.index)).fillna("").astype(str)
    return (title + " " + body).str.strip()


def most_frequent_terms(
    vectorizer: CountVectorizer, documents: pd.Series, limit: int
) -> tuple[csr_matrix, np.ndarray]:
    """Count the ``limit`` most frequent terms, breaking ties alphabetically.

    The vectorizer's own ``max_features`` leaves ties to the sort order, which differs between
    CPUs. The same data then gave other terms, and so other topics, on another machine.
    """
    counts = vectorizer.fit_transform(documents)
    terms = np.asarray(vectorizer.get_feature_names_out())
    totals = np.asarray(counts.sum(axis=0)).ravel()
    kept = np.sort(np.lexsort((terms, -totals))[:limit])
    return counts[:, kept], terms[kept]


def _nmf(matrix: csr_matrix, k: int, init: str = "nndsvda", seed: int = RANDOM_STATE) -> NMF:
    return NMF(
        n_components=k, init=init, random_state=seed, max_iter=2000, tol=1e-5, solver="cd"
    ).fit(matrix)


def _error(model: NMF) -> float:
    """Return the reconstruction error, with rounding below zero read as a perfect fit."""
    error = float(model.reconstruction_err_)
    return 0.0 if math.isnan(error) else error


def _best_nmf(first: NMF, matrix: csr_matrix) -> tuple[NMF, int]:
    """Try random starts as well, because one start can stop at a worse solution.

    Returns the best model and how many starts reached it.
    """
    starts = [first] + [
        _nmf(matrix, first.n_components, "random", seed) for seed in range(RANDOM_STARTS)
    ]
    lowest = min(_error(model) for model in starts)
    reached = [model for model in starts if _error(model) <= lowest + 1e-3]
    return reached[0], len(reached)


def _utc_series(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["created_at"], utc=True, errors="coerce")


def complete_windows(
    dates: pd.Series, window_days: int = 7
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return ``(prior_start, current_start, end)`` for two adjacent windows of full days.

    Each window includes its start and excludes its end. The newest day in the data is
    usually only partly scraped, so ``end`` is the midnight that opens it.
    """
    known = dates.dropna()
    newest = known.max() if not known.empty else pd.Timestamp.now(tz="UTC")
    end = newest.normalize()
    current_start = end - pd.Timedelta(days=window_days)
    return current_start - pd.Timedelta(days=window_days), current_start, end


def window_masks(dates: pd.Series, window_days: int = 7) -> tuple[pd.Series, pd.Series]:
    """Mark the rows of the current window and of the one before it."""
    prior_start, current_start, end = complete_windows(dates, window_days)
    return (
        (dates >= current_start) & (dates < end),
        (dates >= prior_start) & (dates < current_start),
    )


def _two_proportion_z(current: float, prior: float, n_current: int, n_prior: int) -> float:
    if n_current <= 0 or n_prior <= 0:
        return 0.0
    p_current = current / n_current
    p_prior = prior / n_prior
    pooled = (current + prior) / (n_current + n_prior)
    variance = pooled * (1 - pooled) * (1 / n_current + 1 / n_prior)
    if variance <= 0:
        return 0.0
    return float((p_current - p_prior) / math.sqrt(variance))


def exact_p_value(current: int, prior: int, n_current: int, n_prior: int) -> float:
    """Two-sided Fisher exact p-value for a change in the share of posts.

    Weekly counts are far too small for the normal approximation behind a z-score.
    """
    if n_current <= 0 or n_prior <= 0:
        return 1.0
    table = [[current, n_current - current], [prior, n_prior - prior]]
    return float(fisher_exact(table)[1])


def change_label(current: int, prior: int) -> str:
    """Describe the change without a percentage when there is nothing to divide by."""
    if prior == 0:
        return "new" if current > 0 else "none"
    if current == 0:
        return "gone"
    return f"{(current - prior) / prior:+.0%}"


def _score_terms(counts: pd.DataFrame, n_current: int, n_prior: int) -> pd.DataFrame:
    result = counts.copy()
    pairs = list(zip(result["current_count"], result["prior_count"], strict=True))
    exact = {pair: exact_p_value(*pair, n_current, n_prior) for pair in set(pairs)}
    result["delta"] = result["current_count"] - result["prior_count"]
    result["change"] = [change_label(*pair) for pair in pairs]
    result["z_score"] = [_two_proportion_z(*pair, n_current, n_prior) for pair in pairs]
    result["p_value"] = [exact[pair] for pair in pairs]
    result["q_value"] = false_discovery_control(result["p_value"], method="bh")
    result["significant"] = result["q_value"] <= MAX_FALSE_DISCOVERY_RATE
    return result


def rank_trending(
    df: pd.DataFrame, window_days: int = 7, min_count: int = MIN_TREND_COUNT
) -> pd.DataFrame:
    """Rank tags and title/body keywords by how much their share of posts rose.

    A term needs ``min_count`` posts over both windows together. That total says nothing
    about the direction of the change, so the filter does not bias the test. All remaining
    terms form one Benjamini-Hochberg family.
    """
    if df.empty:
        return pd.DataFrame(columns=TREND_COLUMNS)
    dates = _utc_series(df)
    in_current, in_prior = window_masks(dates, window_days)
    n_current, n_prior = int(in_current.sum()), int(in_prior.sum())
    frames: list[pd.DataFrame] = []

    if "tags" in df.columns:
        current = df.loc[in_current, "tags"].explode().dropna().astype(str).value_counts()
        prior = df.loc[in_prior, "tags"].explode().dropna().astype(str).value_counts()
        terms = sorted(set(current.index) | set(prior.index))
        frames.append(
            pd.DataFrame(
                {
                    "term": terms,
                    "kind": "tag",
                    "current_count": [int(current.get(term, 0)) for term in terms],
                    "prior_count": [int(prior.get(term, 0)) for term in terms],
                }
            )
        )

    documents = _documents(df)
    if documents.str.len().sum() > 0:
        vectorizer = CountVectorizer(
            stop_words=STOP_WORDS,
            ngram_range=(1, 2),
            min_df=2,
            binary=True,
            token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        )
        matrix, terms = most_frequent_terms(vectorizer, documents, MAX_TREND_TERMS)
        keywords = pd.DataFrame(
            {
                "term": terms,
                "kind": "keyword",
                "current_count": np.asarray(matrix[in_current.to_numpy()].sum(axis=0)).ravel(),
                "prior_count": np.asarray(matrix[in_prior.to_numpy()].sum(axis=0)).ravel(),
            }
        )
        informative = keywords["term"].map(lambda term: BOILERPLATE_TERMS.isdisjoint(term.split()))
        frames.append(keywords[informative.astype(bool)])

    counts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not counts.empty:
        counts = counts[counts["current_count"] + counts["prior_count"] >= min_count]
    if counts.empty:
        return pd.DataFrame(columns=TREND_COLUMNS)
    result = _score_terms(counts, n_current, n_prior).sort_values(
        ["z_score", "current_count", "term", "kind"], ascending=[False, False, True, True]
    )
    result = result.reset_index(drop=True)[TREND_COLUMNS]
    result.attrs.update(posts_current=n_current, posts_prior=n_prior)
    return result


def _elbow_index(values: np.ndarray) -> int:
    if len(values) == 1:
        return 0
    x = np.linspace(0, 1, len(values))
    y = (values - values.min()) / max(values.max() - values.min(), 1e-12)
    start = np.array([x[0], y[0]])
    end = np.array([x[-1], y[-1]])
    line = end - start
    norm = np.linalg.norm(line) or 1.0
    distances = [
        abs(line[0] * (point_y - start[1]) - line[1] * (point_x - start[0])) / norm
        for point_x, point_y in zip(x, y, strict=False)
    ]
    return int(np.argmax(distances))


def topic_model(df: pd.DataFrame, k: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit NMF topics and return top terms and document-topic assignments.

    With ``k=None``, candidate counts from 6 through 14 are evaluated and the
    reconstruction-error elbow is selected. ``topics.attrs`` carries the
    chosen k and error curve for reporting.
    """
    documents = _documents(df)
    if documents.empty or documents.str.len().sum() == 0:
        return pd.DataFrame(columns=["topic", "rank", "term", "weight"]), pd.DataFrame(
            columns=["id", "topic", "weight"]
        )
    counts, terms = most_frequent_terms(CountVectorizer(**COUNT_PARAMS), documents, MAX_TOPIC_TERMS)
    matrix = TfidfTransformer(sublinear_tf=True).fit_transform(counts)
    if matrix.shape[1] < 2:
        return pd.DataFrame(columns=["topic", "rank", "term", "weight"]), pd.DataFrame(
            columns=["id", "topic", "weight"]
        )

    largest = min(14, matrix.shape[0] - 1, matrix.shape[1])
    candidates = (
        list(range(min(6, largest), largest + 1)) if k is None else [max(2, min(k, largest))]
    )
    fitted = {candidate: _nmf(matrix, candidate) for candidate in candidates}
    errors = {candidate: _error(model) for candidate, model in fitted.items()}
    chosen = candidates[_elbow_index(np.array([errors[c] for c in candidates]))]
    model, starts_at_best = _best_nmf(fitted[chosen], matrix)

    components = model.components_
    topic_rows = []
    for topic_index, component in enumerate(components):
        top_indices = np.argsort(component)[::-1][:10]
        for rank, term_index in enumerate(top_indices, start=1):
            topic_rows.append(
                {
                    "topic": topic_index,
                    "rank": rank,
                    "term": str(terms[term_index]),
                    "weight": float(component[term_index]),
                }
            )
    topics = pd.DataFrame(topic_rows)
    weights = model.transform(matrix)
    assignments = pd.DataFrame(
        {
            "id": df.get("id", pd.Series(range(len(df)))).to_numpy(),
            "topic": weights.argmax(axis=1),
            "weight": weights.max(axis=1),
        }
    )
    topics.attrs["k"] = chosen
    topics.attrs["reconstruction_error"] = _error(model)
    topics.attrs["starts_at_best"] = starts_at_best
    topics.attrs["starts"] = RANDOM_STARTS + 1
    topics.attrs["k_errors"] = errors
    logger.info("Chose NMF k=%d by reconstruction-error elbow", chosen)
    return topics, assignments
