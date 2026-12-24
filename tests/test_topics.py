"""Tests for trending-term ranking and NMF topic modelling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from ctr.analysis.topics import (
    TREND_COLUMNS,
    _error,
    change_label,
    most_frequent_terms,
    rank_trending,
    topic_model,
    window_masks,
)


def test_planted_spike_ranks_first() -> None:
    rows = []
    for index in range(8):
        rows.append(
            {
                "id": index,
                "title": f"Question {index}",
                "body_text": f"spike uniquecurrent{index}",
                "created_at": pd.Timestamp("2025-03-08", tz="UTC")
                + pd.Timedelta(days=index % 7),
                "tags": [],
            }
        )
        rows.append(
            {
                "id": 100 + index,
                "title": f"Older question {index}",
                "body_text": f"ordinary uniqueprior{index}",
                "created_at": pd.Timestamp("2025-03-01", tz="UTC")
                + pd.Timedelta(days=index % 7),
                "tags": [],
            }
        )
    rows.append(
        {
            "id": 999,
            "title": "Today only",
            "body_text": "today extra",
            "created_at": pd.Timestamp("2025-03-15", tz="UTC"),
            "tags": [],
        }
    )
    frame = pd.DataFrame(rows)
    trending = rank_trending(frame)
    assert trending.iloc[0]["term"] == "spike"
    assert trending.iloc[0]["current_count"] == 8
    assert trending.iloc[0]["prior_count"] == 0
    assert trending.iloc[0]["z_score"] > 0


def _weekly(counts: dict[str, tuple[int, int]], per_week: int) -> pd.DataFrame:
    """Two full weeks of posts, plus one post on the unfinished newest day."""
    rows = [{"created_at": pd.Timestamp("2025-03-15 08:00", tz="UTC"), "tags": ["today"]}]
    for week, start in enumerate(("2025-03-08", "2025-03-01")):
        for index in range(per_week):
            moment = pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=167.9 * index / per_week)
            tags = [tag for tag, count in counts.items() if index < count[week]]
            rows.append({"created_at": moment, "tags": tags})
    return pd.DataFrame(rows)


def test_windows_cover_every_hour_of_both_weeks() -> None:
    hours = pd.Series(pd.date_range("2025-02-20", "2025-03-15 09:00", freq="h", tz="UTC"))
    current, prior = window_masks(hours)
    assert current.sum() == prior.sum() == 7 * 24
    assert not (current & prior).any()
    assert hours[current].max() == pd.Timestamp("2025-03-14 23:00", tz="UTC")
    assert hours[prior].max() == pd.Timestamp("2025-03-07 23:00", tz="UTC")


def test_new_terms_have_no_percentage() -> None:
    assert change_label(4, 0) == "new"
    assert change_label(0, 4) == "gone"
    assert change_label(7, 1) == "+600%"
    trending = rank_trending(_weekly({"fresh": (9, 0)}, per_week=40)).set_index("term")
    assert trending.loc["fresh", "change"] == "new"


def test_small_terms_are_left_out() -> None:
    trending = rank_trending(_weekly({"rare": (3, 1), "kept": (4, 1)}, per_week=40))
    assert set(trending["term"]) == {"kept"}


def test_one_real_rise_survives_correction_and_noise_does_not() -> None:
    noise = {f"noise{index}": (7, 2) for index in range(40)}
    trending = rank_trending(_weekly({"real": (60, 5), **noise}, per_week=100)).set_index("term")
    assert trending.index[0] == "real"
    assert bool(trending.loc["real", "significant"])
    assert not trending.drop("real")["significant"].any()
    assert (trending["q_value"] >= trending["p_value"]).all()


def test_false_discoveries_stay_rare_without_any_trend() -> None:
    rng = np.random.default_rng(11)
    found = 0
    for _ in range(40):
        counts = {f"t{i}": tuple(rng.binomial(100, 0.08, 2)) for i in range(60)}
        found += bool(rank_trending(_weekly(counts, per_week=100))["significant"].any())
    assert found <= 5


def test_rank_trending_empty() -> None:
    result = rank_trending(pd.DataFrame())
    assert result.empty
    assert list(result.columns) == TREND_COLUMNS


def test_topic_model_returns_k_topics_with_ten_terms() -> None:
    themes = [
        "regression linear residual variance prediction",
        "survival hazard cox censoring treatment",
        "bayesian posterior prior likelihood sampling",
        "clustering distance centroid silhouette neighbors",
        "forecasting arima seasonal stationarity horizon",
        "neural network gradient embedding training",
    ]
    rows = []
    for index in range(120):
        theme = themes[index % len(themes)]
        rows.append(
            {
                "id": index,
                "title": f"{theme.split()[0]} question {index}",
                "body_text": f"{theme} example{index}",
                "created_at": pd.Timestamp("2025-01-01", tz="UTC")
                + pd.Timedelta(days=index),
                "tags": [],
            }
        )
    frame = pd.DataFrame(rows)
    topics, assignments = topic_model(frame, k=6)
    assert topics["topic"].nunique() == 6
    assert (topics.groupby("topic").size() == 10).all()
    assert len(assignments) == len(frame)
    assert assignments["topic"].between(0, 5).all()


def test_topic_model_empty_frame() -> None:
    topics, assignments = topic_model(pd.DataFrame(), k=3)
    assert topics.empty
    assert assignments.empty


def test_terms_are_cut_the_same_way_on_every_machine() -> None:
    # Thirty terms tie. Sorting on the count alone leaves the choice to the CPU's sort.
    words = [f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(30)]
    rng = np.random.default_rng(2)
    documents = pd.Series([" ".join(rng.permutation(["common", *words])) for _ in range(3)])
    counts, terms = most_frequent_terms(CountVectorizer(), documents, 11)
    assert terms.tolist() == sorted(["common", *words[:10]])
    assert counts.shape == (3, 11)


def test_a_perfect_fit_counts_as_zero_error() -> None:
    # The error is a square root, and rounding can put a perfect fit just below zero.
    models = [SimpleNamespace(reconstruction_err_=value) for value in (float("nan"), 0.5)]
    assert [_error(model) for model in models] == [0.0, 0.5]
