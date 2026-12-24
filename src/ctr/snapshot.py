"""The committed dataset: every question and answer behind the published reports.

Votes, views and answers on the live site keep changing, so scraping the same dates again
gives slightly different numbers. The snapshot freezes them.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from ctr.config import Settings

logger = logging.getLogger(__name__)
FILES = {"questions": "questions.jsonl.gz", "answers": "answers.jsonl.gz"}
DATES = {"created_at"}


def _encode(rows: list[dict[str, Any]]) -> bytes:
    unique = {int(row["id"]): row for row in rows}
    lines = [
        json.dumps(
            {
                key: value.isoformat() if isinstance(value, datetime) else value
                for key, value in unique[identifier].items()
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        for identifier in sorted(unique)
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _decode(payload: bytes) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in payload.decode("utf-8").split("\n") if line]
    for row in rows:
        for key in DATES & row.keys():
            row[key] = datetime.fromisoformat(row[key])
    return rows


def write_snapshot(
    directory: Path, questions: list[dict[str, Any]], answers: list[dict[str, Any]], fetched: str
) -> dict[str, Any]:
    """Write both tables and a manifest with counts, dates and SHA-256 checksums."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "source": "https://api.stackexchange.com/2.3",
        "site": ", ".join(sorted({row["source_site"] for row in questions})),
        "fetched_at": fetched,
        "license": "CC BY-SA 4.0",
        "files": {},
    }
    for label, rows in (("questions", questions), ("answers", answers)):
        payload = _encode(rows)
        # mtime=0 keeps the archive byte-identical when the rows are.
        (directory / FILES[label]).write_bytes(gzip.compress(payload, 9, mtime=0))
        created = [row["created_at"] for row in rows]
        manifest["files"][label] = {
            "file": FILES[label],
            "rows": payload.count(b"\n"),
            "first": min(created).isoformat(),
            "last": max(created).isoformat(),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    return manifest


def load_snapshot(directory: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read both tables, refusing data that does not match the manifest."""
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    tables = []
    for label in ("questions", "answers"):
        entry = manifest["files"][label]
        payload = gzip.decompress((directory / entry["file"]).read_bytes())
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"{entry['file']} does not match its checksum in manifest.json")
        tables.append(_decode(payload))
    return tables[0], tables[1]


def snapshot_from_raw(settings: Settings) -> dict[str, Any]:
    """Build the snapshot from the raw API pages saved by the last scrape."""
    from ctr.scrape import StackExchangeClient, parse_answer, parse_question

    def client(namespace: str) -> StackExchangeClient:
        return StackExchangeClient(
            site=settings.site,
            cache_dir=settings.cache_dir,
            raw_dir=settings.raw_dir,
            offline=True,
            raw_namespace=namespace,
        )

    asked, answered = client(settings.site), client(f"{settings.site}_answers")
    pages = json.loads(answered._manifest_path.read_text("utf-8"))
    return write_snapshot(
        settings.snapshot_dir,
        [parse_question(row, settings.site) for row in asked.load_offline_questions()],
        [parse_answer(row, settings.site) for row in answered.load_offline_answers()],
        fetched=max(page["fetched_at"] for page in pages),
    )
