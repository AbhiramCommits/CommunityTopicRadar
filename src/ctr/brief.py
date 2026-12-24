"""Plain-language topic briefs: prose from a language model, figures from the data.

A model that is handed the right numbers still attaches them to the wrong thing: one draft
said that 3 of 485 posts were answered, when 3 was the week's posts. So the model writes only
what a topic is about and what to do, with no figures allowed, and the sentence with the
figures is filled in from reports/topic_stats.csv. Without a model, or when no draft passes, a
fixed template is used, and the report says so for each brief.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI

from ctr.analysis.pipeline import load_analysis_data
from ctr.config import Settings, load_settings
from ctr.db import get_engine

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 4
TEMPLATE = "template"
SYSTEM_PROMPT = (
    "You help a non-technical community program manager. Write exactly two plain sentences "
    "about a topic in a statistics question-and-answer community. Sentence one: what people "
    "ask about, and why it matters to them. Sentence two: one concrete action for the program "
    "manager, starting with a verb. No jargon, headings or lists. Do not use any number or "
    "amount and do not say whether interest is rising or falling: the figures are added by a "
    "program between your two sentences."
)
QUANTITY = re.compile(
    r"\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozens?|hundreds?"
    r"|thousands?|percent|half|thirds?|quarters?|twice|doubled?|tripled?|majority|most of)\b",
    re.IGNORECASE,
)
TREND = re.compile(
    r"\b(?:rose|risen|rising|grew|grown|growing|increased|increasing|increasingly|surged?"
    r"|surging|fell|fallen|falling|declin\w+|decreas\w+|dropped|dropping|shrinking|trending)\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends that are followed by a capital letter."""
    return [part for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip()) if part]


def find_problems(prose: str) -> list[str]:
    """List what a model draft contains that it may not."""
    problems = [f"'{match.group()}' is an amount" for match in QUANTITY.finditer(prose)]
    problems += [f"'{match.group()}' claims a trend" for match in TREND.finditer(prose)]
    count = len(split_sentences(prose))
    if count != 2:
        problems.append(f"there are {count} sentences instead of two")
    return problems


def figures(topic: dict[str, Any]) -> str:
    """Write the one sentence with numbers, straight from the topic's facts."""
    current, prior = int(topic["current_count"]), int(topic["prior_count"])
    clear = "a clear change" if _is_clear(topic) else "too few to call a trend"
    return (
        f"This topic has {int(topic['posts']):,} posts, {float(topic['answer_rate']):.0%} of them "
        f"answered, and the typical post has {float(topic['median_views']):.0f} views; the "
        f"latest full week had {current} and the week before {prior}, {clear}."
    )


def compose(prose: str, topic: dict[str, Any]) -> str:
    """Put the figures between the model's two sentences."""
    about, action = split_sentences(prose)
    return f"{about} {figures(topic)} {action}"


def _is_clear(topic: dict[str, Any]) -> bool:
    return float(topic["p_value"]) <= 0.05


def template_brief(topic: dict[str, Any]) -> str:
    """Return the brief used without a model."""
    return (
        f"People ask about {', '.join(str(topic['terms']).split(', ')[:5])}. {figures(topic)} "
        f"Program owners should {suggested_action(topic)}."
    )


def suggested_action(topic: dict[str, Any]) -> str:
    """Pick an action from fixed thresholds on the gap score and answer rate."""
    if float(topic["gap_score"]) >= 0.3 or float(topic["answer_rate"]) < 0.45:
        return "commission a short explainer and ask experienced volunteers to watch new questions"
    if float(topic["answer_rate"]) < 0.7:
        return "route new questions to the most experienced volunteers"
    return "keep monitoring it"


def build_prompt(topic: dict[str, Any]) -> str:
    """Assemble what the model needs to describe the topic and choose an action."""
    titles = "\n".join(f"- {title}" for title in topic.get("examples", [])) or "- none"
    supply = "are often left without an answer" if topic["answer_rate"] < 0.6 else "get answers"
    return (
        f"Frequent terms: {topic['terms']}\n"
        f"Questions on this topic {supply}.\n"
        f"Titles of unanswered questions:\n{titles}"
    )


def _cache_path(settings: Settings) -> Path:
    return settings.cache_dir / "briefs.json"


def _load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed brief cache at %s", path)
        return {}
    return payload if isinstance(payload, dict) else {}


def summarize_topic(
    topic: dict[str, Any],
    client: Any | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Return the brief with its author, token counts and rejected attempts.

    Only model prose that passed the check is cached, under a key that includes the model and
    the whole prompt, so a template can never come back as model output.
    """
    settings = settings or load_settings()
    if client is None and (settings.openai_api_key or settings.openai_base_url):
        client = OpenAI(
            api_key=settings.openai_api_key or "unused", base_url=settings.openai_base_url
        )
    record: dict[str, Any] = {
        "topic": topic.get("topic"),
        "label": topic["label"],
        "written_by": TEMPLATE,
        "model_prose": None,
        "text": template_brief(topic),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "rejected": [],
    }
    if client is None:
        return record

    prompt = build_prompt(topic)
    path = _cache_path(settings)
    cache = _load_cache(path)
    key = hashlib.sha256(
        "\0".join((settings.openai_model, SYSTEM_PROMPT, prompt)).encode("utf-8")
    ).hexdigest()
    if key in cache and not find_problems(cache[key]["model_prose"]):
        prose = cache[key]["model_prose"]
        return {**record, **cache[key], "text": compose(prose, topic)}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(
                model=settings.openai_model, messages=messages, max_tokens=220, temperature=0.3
            )
        except Exception:
            logger.warning("Brief attempt %d failed", attempt, exc_info=True)
            continue
        if response.usage:
            record["prompt_tokens"] += response.usage.prompt_tokens
            record["completion_tokens"] += response.usage.completion_tokens
        prose = " ".join((response.choices[0].message.content or "").split())
        problems = find_problems(prose)
        if not problems:
            record.update(
                written_by=settings.openai_model, model_prose=prose, text=compose(prose, topic)
            )
            saved = ("written_by", "model_prose", "prompt_tokens", "completion_tokens", "rejected")
            cache[key] = {name: record[name] for name in saved}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
            return record
        record["rejected"].append({"model_prose": prose, "problems": problems})
        messages = messages[:2] + [
            {"role": "assistant", "content": prose},
            {"role": "user", "content": f"Rewrite it. Problems: {'; '.join(problems)}."},
        ]
    logger.warning("No brief for %s passed the check; using the template", topic["label"])
    return record


def load_topics(settings: Settings) -> list[dict[str, Any]]:
    """Read the facts of every topic, largest first."""
    path = settings.reports_dir / "topic_stats.csv"
    if not path.exists():
        raise FileNotFoundError("Run `python -m ctr.cli analyze` before generating briefs")
    records = pd.read_csv(path).to_dict("records")
    return sorted(records, key=lambda record: (-record["posts"], record["topic"]))


def _add_examples(settings: Settings, topics: list[dict[str, Any]]) -> None:
    assignments = pd.read_csv(settings.reports_dir / "topic_assignments.csv")
    posts = load_analysis_data(get_engine(settings.database_url)).posts
    posts = posts.merge(assignments[["id", "topic"]], on="id")
    posts = posts.sort_values(
        ["is_answered", "view_count", "score", "id"], ascending=[True, False, False, True]
    )
    for topic in topics:
        top = posts[posts["topic"] == topic["topic"]].head(5)
        topic["examples"] = top["title"].astype(str).tolist()
        topic["urls"] = top["url"].astype(str).tolist()


def check_briefs(settings: Settings) -> list[str]:
    """Check the committed briefs against the committed facts."""
    briefs = json.loads((settings.reports_dir / "topic_briefs.json").read_text(encoding="utf-8"))
    topics = {topic["topic"]: topic for topic in load_topics(settings)}
    page = (settings.reports_dir / "topic_briefs.md").read_text(encoding="utf-8")
    problems = []
    if {brief["topic"] for brief in briefs} != set(topics):
        problems.append("the briefs and topic_stats.csv cover different topics")
    for brief in briefs:
        topic = topics.get(brief["topic"])
        if topic is None:
            continue
        prose = brief["model_prose"]
        found = find_problems(prose) if prose else []
        expected = compose(prose, topic) if prose and not found else template_brief(topic)
        if brief["text"] != expected:
            found.append("the figures differ from topic_stats.csv")
        if (prose is None) != (brief["written_by"] == TEMPLATE):
            found.append("the named author is wrong")
        if brief["text"] not in page:
            found.append("the text differs between topic_briefs.json and topic_briefs.md")
        problems += [f"{topic['label']}: {problem}" for problem in found]
    return problems


def _header(records: list[dict[str, Any]]) -> list[str]:
    authors = sorted({record["written_by"] for record in records} - {TEMPLATE})
    written = sum(record["written_by"] != TEMPLATE for record in records)
    if not authors:
        return ["Written by a fixed template. No language model was used."]
    rejected = sum(len(record["rejected"]) for record in records)
    return [
        f"{written} of {len(records)} briefs were written by `{', '.join(authors)}`; "
        f"{len(records) - written} by the fixed template. The sentence with the figures always "
        "comes from `topic_stats.csv`, never from the model.",
        "",
        f"Tokens: {sum(record['prompt_tokens'] for record in records):,} prompt, "
        f"{sum(record['completion_tokens'] for record in records):,} completion. "
        f"Drafts rejected for containing an amount or a trend, or for their length: {rejected}.",
    ]


def run_briefs(settings: Settings, client: Any | None = None) -> Path:
    """Write reports/topic_briefs.md and its JSON record for every NMF topic."""
    topics = load_topics(settings)
    _add_examples(settings, topics)
    records = [summarize_topic(topic, client=client, settings=settings) for topic in topics]
    lines = ["# Topic briefs", "", *_header(records), ""]
    for topic, record in zip(topics, records, strict=True):
        lines += [
            f"## {topic['label']}",
            "",
            record["text"],
            "",
            f"*Written by: {record['written_by']}*",
            "",
            "| fact | value |",
            "|---|---|",
            f"| posts | {topic['posts']} |",
            f"| latest full week, week before | {topic['current_count']}, "
            f"{topic['prior_count']} (p = {topic['p_value']:.2f}) |",
            f"| answer rate | {topic['answer_rate']:.1%} |",
            f"| median views | {topic['median_views']:.0f} |",
            f"| gap score | {topic['gap_score']:.3f} |",
            f"| action from fixed thresholds | {suggested_action(topic)} |",
            "",
            "Most viewed posts without an accepted or upvoted answer:",
            "",
            *(
                f"- [{title}]({url})"
                for title, url in zip(topic["examples"], topic["urls"], strict=True)
            ),
            "",
        ]
    output = settings.reports_dir / "topic_briefs.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    (settings.reports_dir / "topic_briefs.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Wrote %d topic briefs to %s", len(topics), output)
    return output
