"""Write the results table in README.md from the committed report files.

python scripts/readme_results.py           # rewrite the table
python scripts/readme_results.py --check   # fail if README.md is out of date
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"


def _json(name: str) -> dict:
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def table() -> str:
    m, databases = _json("metrics.json"), _json("database_comparison.json")
    week, month = m["trending"]["7_days"], m["trending"]["28_days"]
    gaps = ", ".join(
        f"{gap['topic']} ({gap['answer_rate']:.0%} answered)" for gap in m["content_gaps_top"][:3]
    )
    sizes = ", ".join(f"{count:,} {name}" for name, count in m["segment_sizes"].items())
    briefs = json.loads((ROOT / "reports" / "topic_briefs.json").read_text(encoding="utf-8"))
    by_model = [brief for brief in briefs if brief["model_prose"]]
    seconds = {
        name: sum(run["seconds"].values()) for name, run in databases["databases"].items()
    }
    top = week["top"][0]
    rows = [
        (
            "Data",
            f"{m['posts_analyzed']:,} questions, {m['answers_analyzed']:,} answers, "
            f"{m['authors_analyzed']:,} authors, {m['tags_analyzed']:,} tags, "
            f"{m['date_min'][:10]} to {m['date_max'][:10]}",
        ),
        (
            "Rising or falling terms, week over week",
            f"{week['significant']} of {week['terms_tested']} after correction "
            f"({week['posts_prior']} posts, then {week['posts_current']}). The largest rise, "
            f"“{top['term']}”, went from {top['prior_count']} to {top['current_count']} posts: "
            f"p = {top['p_value']:.3f}, corrected q = {top['q_value']:.2f}",
        ),
        (
            "The same over 28 days",
            f"{month['significant']} of {month['terms_tested']} after correction "
            f"({month['posts_prior']} posts, then {month['posts_current']})",
        ),
        ("Largest content gaps", gaps),
        (
            "NMF topics",
            f"{m['nmf_k']}; {m['nmf_starts_at_best']} of {m['nmf_starts']} starting points gave "
            "this same solution, the best found",
        ),
        (
            "K-Means silhouette",
            f"{m['kmeans_silhouette']:.3f} with {m['kmeans_k']} clusters on every author; "
            f"{m['kmeans_silhouette_clustered_points']:.3f} without DBSCAN's noise points",
        ),
        (
            "DBSCAN silhouette",
            f"{m['dbscan_silhouette_all_points']:.3f} with {m['dbscan_clusters']} clusters on "
            f"every author; {m['dbscan_silhouette_clustered_points']:.3f} without its "
            f"{m['dbscan_noise']} noise points ({m['dbscan_noise_share']:.1%})",
        ),
        ("Author segments", sizes),
        (
            "Unusual days",
            f"{m['robust_z_days']} by robust z-score, {m['isolation_forest_days']} by "
            f"IsolationForest, {m['flagged_by_both_days']} by both "
            f"({m['flag_agreement']:.0%} agreement)",
        ),
        (
            "Topic briefs",
            f"{len(by_model)} of {len(briefs)} written by "
            f"{', '.join(sorted({brief['written_by'] for brief in by_model})) or 'no model'}",
        ),
        (
            "SQLite and PostgreSQL",
            f"{databases['files_compared']} output files compared, "
            f"{len(databases['problems'])} differences; whole pipeline "
            f"{seconds['sqlite']:.1f} s and {seconds['postgresql']:.1f} s",
        ),
    ]
    return "\n".join(["| | Result |", "|---|---|", *(f"| {a} | {b} |" for a, b in rows)])


def main() -> int:
    path = ROOT / "README.md"
    page = path.read_text(encoding="utf-8")
    before, rest = page.split(START)
    after = rest.split(END)[1]
    updated = f"{before}{START}\n{table()}\n{END}{after}"
    if "--check" in sys.argv[1:]:
        if updated != page:
            print("README.md is out of date: run python scripts/readme_results.py")
            return 1
        print("README.md matches the report files")
        return 0
    path.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
