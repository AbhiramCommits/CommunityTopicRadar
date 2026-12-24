"""Tests for the end-to-end ingestion pipeline."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

from sqlalchemy import func, select
from tests.conftest import SAMPLE_POSTS

from ctr.db import session_scope
from ctr.ingest import run_ingest
from ctr.models import Answer, Author, EngagementDaily, Post, PostTag, Tag
from ctr.scrape import StackExchangeClient


def test_ingest_sample_and_idempotence(settings, memory_engine) -> None:
    first = run_ingest(
        settings,
        offline=True,
        sample_path=SAMPLE_POSTS,
        engine=memory_engine,
        write_stats=False,
    )
    assert first["posts"] == 200
    assert first["answers"] == 184
    assert first["authors"] == 210
    assert first["tags"] == 282
    assert first["post_tags"] == 619
    assert first["engagement_daily"] == 63
    assert first["source"] == "sample"

    second = run_ingest(
        settings,
        offline=True,
        sample_path=SAMPLE_POSTS,
        engine=memory_engine,
        write_stats=False,
    )
    assert second["posts"] == first["posts"]
    assert second["authors"] == first["authors"]
    assert second["post_tags"] == first["post_tags"]
    with session_scope(memory_engine) as session:
        assert session.scalar(select(func.count()).select_from(Post)) == 200
        assert session.scalar(select(func.count()).select_from(Answer)) == 184
        assert session.scalar(select(func.count()).select_from(Author)) == 210
        assert session.scalar(select(func.count()).select_from(Tag)) == 282
        assert session.scalar(select(func.count()).select_from(PostTag)) == 619
        assert session.scalar(select(func.count()).select_from(EngagementDaily)) == 63


def test_ingest_offline_falls_back_to_sample(settings, memory_engine) -> None:
    sample_dir = settings.data_dir / "sample"
    sample_dir.mkdir(parents=True)
    for source in (SAMPLE_POSTS, SAMPLE_POSTS.with_name("answers_sample.json")):
        (sample_dir / source.name).write_bytes(source.read_bytes())
    stats = run_ingest(settings, offline=True, engine=memory_engine, write_stats=False)
    assert stats["source"] == "sample"
    assert stats["posts"] == 200


def test_ingest_writes_stats(settings, memory_engine) -> None:
    stats = run_ingest(
        settings,
        offline=True,
        sample_path=SAMPLE_POSTS,
        engine=memory_engine,
        write_stats=True,
    )
    output = Path(settings.reports_dir) / "ingest_stats.json"
    assert output.exists()
    assert stats["date_min"].startswith("2026-09-02")
    assert stats["source_site"] == "stats"
    assert stats["raw_pages"] == 0


def test_removed_tags_do_not_linger(settings, memory_engine, tmp_path) -> None:
    question = {"id": 1, "title": "Q", "body_text": "", "url": "", "created_at": "2025-01-01"}
    path = tmp_path / "posts_sample.json"
    for tags in (["old", "kept"], ["kept"]):
        path.write_text(json.dumps([{**question, "tags": tags}]))
        stats = run_ingest(settings, sample_path=path, engine=memory_engine, write_stats=False)
    assert stats["post_tags"] == 1


def test_live_ingest_reads_a_fixed_window(settings, memory_engine, monkeypatch) -> None:
    requests: list[tuple[str, dict]] = []

    def fake(self, base_url, params):
        requests.append((base_url, params))
        item = {"question_id": 1, "title": "Q", "creation_date": 1_735_700_000}
        if base_url.endswith("answers"):
            item["answer_id"] = 2
        return {"items": [item], "has_more": False}

    monkeypatch.setattr(StackExchangeClient, "_request", fake)
    window = replace(settings, from_date=date(2025, 1, 1), to_date=date(2025, 1, 31))
    stats = run_ingest(window, engine=memory_engine, write_stats=False)
    assert (stats["posts"], stats["answers"], stats["source"]) == (1, 1, "api")
    asked = requests[0][1]
    assert datetime.fromtimestamp(asked["fromdate"], UTC).isoformat() == "2025-01-01T00:00:00+00:00"
    assert datetime.fromtimestamp(asked["todate"], UTC).isoformat() == "2025-01-31T23:59:59+00:00"
    assert requests[1][1]["todate"] == asked["todate"]
