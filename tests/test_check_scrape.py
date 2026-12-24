"""Tests for the check that runs after the scheduled scrape."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from scripts.check_scrape import find_problems

NOW = datetime(2026, 12, 24, tzinfo=UTC)
GOOD = {
    "source": "api",
    "posts": 6498,
    "raw_pages": 65,
    "answers": 7828,
    "raw_answer_pages": 79,
    "date_max": "2026-12-23T18:00:00",
}


def test_a_complete_scrape_passes() -> None:
    assert find_problems(GOOD, now=NOW) == []


@pytest.mark.parametrize(
    "change",
    [
        {"source": "sample"},
        {"posts": 5000},
        {"answers": 7000},
        {"date_max": "2026-11-05T18:19:14"},
    ],
)
def test_partial_old_or_replayed_data_fails(change: dict) -> None:
    assert len(find_problems({**GOOD, **change}, now=NOW)) == 1
