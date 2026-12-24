"""Tests for the committed dataset."""

from __future__ import annotations

import gzip
from datetime import UTC, datetime

import pytest
from tests.conftest import ROOT

from ctr.ingest import run_ingest
from ctr.snapshot import load_snapshot, write_snapshot


def _rows(count: int) -> list[dict]:
    return [
        {
            "id": index,
            "title": f"Zeile {index} \u2028 é",
            "created_at": datetime(2025, 1, 1 + index, tzinfo=UTC),
            "source_site": "stats",
        }
        for index in range(count)
    ]


def test_round_trip_is_exact_and_repeatable(tmp_path) -> None:
    rows = _rows(4)
    write_snapshot(tmp_path / "a", rows, rows[:1], "2025-02-01")
    write_snapshot(tmp_path / "b", [*reversed(rows), rows[0]], rows[:1], "2025-02-01")
    assert load_snapshot(tmp_path / "a") == (rows, rows[:1])
    for name in ("questions.jsonl.gz", "manifest.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_changed_data_is_refused(tmp_path) -> None:
    write_snapshot(tmp_path, _rows(2), _rows(1), "2025-02-01")
    (tmp_path / "answers.jsonl.gz").write_bytes(gzip.compress(b'{"id": 1}\n'))
    with pytest.raises(ValueError, match="checksum"):
        load_snapshot(tmp_path)


def test_committed_snapshot_loads(settings, memory_engine) -> None:
    (settings.data_dir).mkdir(parents=True)
    settings.snapshot_dir.symlink_to(ROOT / "data" / "snapshot")
    stats = run_ingest(settings, snapshot=True, engine=memory_engine, write_stats=False)
    assert (stats["posts"], stats["answers"], stats["authors"]) == (6500, 7828, 5025)
    assert (stats["source"], stats["source_site"]) == ("snapshot", "stats")
