"""Rebuild every report from data/snapshot and compare it with the committed one.

    python scripts/verify_results.py
    python scripts/verify_results.py --postgres postgresql+psycopg2://user:pass@host/db

With --postgres the pipeline also runs on an empty PostgreSQL database, created from
sql/schema.sql, and its files must equal the SQLite ones byte for byte.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

from ctr.analysis.pipeline import run_analysis
from ctr.brief import run_briefs
from ctr.config import Settings, load_settings
from ctr.db import get_engine
from ctr.export import run_export
from ctr.ingest import run_ingest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("posts", "answers", "authors", "tags", "post_tags", "engagement_daily")
# These record when and where a run happened.
PER_RUN = {"run_info.json", "ingest_stats.json"}


def build(database_url: str, folder: Path) -> dict[str, Any]:
    """Run the whole pipeline into ``folder`` and return row counts and timings."""
    settings: Settings = replace(
        load_settings(),
        database_url=database_url,
        openai_api_key=None,
        openai_base_url=None,
        data_dir=folder / "data",
        reports_dir=folder / "reports",
        exports_dir=folder / "exports",
    )
    engine = get_engine(database_url)
    if engine.dialect.name == "postgresql":
        with engine.begin() as connection:
            connection.exec_driver_sql((ROOT / "sql" / "schema.sql").read_text("utf-8"))
            if connection.scalar(text("SELECT COUNT(*) FROM posts")):
                raise SystemExit("The PostgreSQL database already holds posts; use an empty one")
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "snapshot").symlink_to(ROOT / "data" / "snapshot")

    result: dict[str, Any] = {"seconds": {}}
    steps = {
        "ingest": lambda: run_ingest(settings, snapshot=True),
        "analyze": lambda: run_analysis(settings),
        "brief": lambda: run_briefs(settings),
        "export": lambda: run_export(settings),
    }
    for name, step in steps.items():
        started = time.perf_counter()
        step()
        result["seconds"][name] = round(time.perf_counter() - started, 2)
    with engine.connect() as connection:
        result["rows"] = {
            table: connection.scalar(text(f"SELECT COUNT(*) FROM {table}")) for table in TABLES
        }
    return result


def differences(expected: Any, actual: Any, where: str = "") -> list[str]:
    """Compare two JSON values. Floats may differ in the last digits between CPUs."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return [f"{where}: different keys {sorted(expected.keys() ^ actual.keys())}"]
        return [
            line
            for key in expected
            for line in differences(expected[key], actual[key], f"{where}/{key}")
        ]
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        pairs = enumerate(zip(expected, actual, strict=True))
        return [line for index, pair in pairs for line in differences(*pair, f"{where}/{index}")]
    if isinstance(expected, float) and isinstance(actual, float):
        same = math.isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-9)
    else:
        same = expected == actual
    return [] if same else [f"{where}: committed {expected!r}, rebuilt {actual!r}"]


def check_views(database_url: str, reports: Path) -> list[str]:
    """Create the SQL views and compare the backlog view with the Python result."""
    with get_engine(database_url).begin() as connection:
        connection.exec_driver_sql((ROOT / "sql" / "views.sql").read_text("utf-8"))
        view = pd.read_sql_query(
            text("SELECT topic, posts, gap_score FROM v_content_gap_backlog"), connection
        ).set_index("topic")
        for name in ("v_monthly_active_authors", "v_answer_rate", "v_topic_wow_growth"):
            if not connection.scalar(text(f"SELECT COUNT(*) FROM {name}")):
                return [f"{name} is empty"]
    return [
        f"v_content_gap_backlog differs from content_gaps.csv for {row.topic}"
        for row in pd.read_csv(reports / "content_gaps.csv").itertuples()
        if view.loc[row.topic, "posts"] != row.posts
        or not math.isclose(view.loc[row.topic, "gap_score"], row.gap_score, rel_tol=1e-9)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postgres", help="URL of an empty PostgreSQL database")
    parser.add_argument("--save", type=Path, help="write row counts and timings to this file")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        lite = Path(scratch) / "sqlite"
        lite.mkdir()
        runs = {"sqlite": build(f"sqlite:///{lite / 'community.db'}", lite)}
        committed = json.loads((ROOT / "reports" / "metrics.json").read_text("utf-8"))
        rebuilt = json.loads((lite / "reports" / "metrics.json").read_text("utf-8"))
        problems = differences(committed, rebuilt, "metrics.json")
        compared = 0
        if args.postgres:
            server = Path(scratch) / "postgres"
            server.mkdir()
            runs["postgresql"] = build(args.postgres, server)
            if runs["sqlite"]["rows"] != runs["postgresql"]["rows"]:
                problems.append("row counts differ between the databases")
            for path in sorted(lite.glob("reports/*")) + sorted(lite.glob("exports/*")):
                if path.name in PER_RUN:
                    continue
                compared += 1
                if path.read_bytes() != (server / path.relative_to(lite)).read_bytes():
                    problems.append(f"{path.relative_to(lite)} differs between the databases")
            problems += check_views(args.postgres, server / "reports")
    summary = {"databases": runs, "files_compared": compared, "problems": problems}
    print(json.dumps(summary, indent=2))
    if args.save:
        args.save.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
