"""Fail unless reports/ingest_stats.json describes a complete, recent live scrape."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def find_problems(stats: dict, page_size: int = 100, now: datetime | None = None) -> list[str]:
    """Compare the row counts with the pages read, and the newest post with today."""
    problems = []
    if stats["source"] != "api":
        problems.append(f"the data came from {stats['source']}, not the live API")
    # Every page except the last one is full. Posts that arrive while pages are read push a
    # few rows onto the next page, where they are read twice and stored once.
    for table, pages in (("posts", stats["raw_pages"]), ("answers", stats["raw_answer_pages"])):
        low, high = (pages - 1) * page_size * 0.99, pages * page_size
        if not low <= stats[table] <= high:
            problems.append(f"{stats[table]:,} {table} from {pages} pages")
    newest = datetime.fromisoformat(stats["date_max"]).replace(tzinfo=UTC)
    if (now or datetime.now(UTC)) - newest > timedelta(days=3):
        problems.append(f"the newest post is from {newest:%Y-%m-%d}")
    return problems


def main() -> int:
    stats = json.loads((REPORTS / "ingest_stats.json").read_text(encoding="utf-8"))
    print(
        f"{stats['posts']:,} posts from {stats['raw_pages']} pages, {stats['answers']:,} answers "
        f"from {stats['raw_answer_pages']} pages, {stats['date_min']} to {stats['date_max']}"
    )
    problems = find_problems(stats)
    print("\n".join(problems) or "Complete and recent")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
