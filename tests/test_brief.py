"""Tests for topic briefs: the number check, provenance and caching."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from ctr import brief

TOPIC = {
    "topic": 3,
    "label": "lasso / regularization",
    "terms": "lasso, regularization, penalty",
    "posts": 1289,
    "current_count": 10,
    "prior_count": 5,
    "change": "+100%",
    "p_value": 0.3,
    "answer_rate": 0.404,
    "median_views": 170.0,
    "gap_score": 0.4,
    "examples": ["A", "B", "C"],
    "urls": ["u1", "u2", "u3"],
}
GOOD = "People ask how to keep a model simple and trustworthy. Ask volunteers to cover it."
BAD = GOOD.replace("simple", "within 90% of simple")


def _client(texts: list[str], calls: list[dict]) -> SimpleNamespace:
    def create(**kwargs):
        calls.append(kwargs)
        text = texts[min(len(calls), len(texts)) - 1]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_figures_come_from_the_facts() -> None:
    text = brief.compose(GOOD, TOPIC)
    assert text.startswith("People ask") and text.endswith("cover it.")
    assert "1,289 posts, 40% of them answered, and the typical post has 170 views" in text
    assert "had 10 and the week before 5, too few to call a trend." in text
    assert "5, a clear change." in brief.compose(GOOD, {**TOPIC, "p_value": 0.01})


@pytest.mark.parametrize(
    "prose",
    [
        "Only 3 out of 485 posts were answered. Write a guide.",
        "Half of the posts have no answer. Write a guide.",
        "Most of the posts have no answer. Write a guide.",
        "Interest is growing. Write a guide.",
        "Interest has declined. Write a guide.",
        "People ask about fit. It matters. Write a guide.",
        "Write a guide.",
        "",
    ],
)
def test_drafts_with_amounts_trends_or_the_wrong_length_are_rejected(prose: str) -> None:
    assert brief.find_problems(prose)
    assert not brief.find_problems(GOOD)


def test_prompt_gives_the_model_no_figures_to_misuse() -> None:
    prompt = brief.build_prompt(TOPIC)
    assert "lasso, regularization" in prompt
    assert "often left without an answer" in prompt
    assert not any(character.isdigit() for character in prompt)


def test_model_brief_records_its_author_and_is_cached(settings) -> None:
    calls: list[dict] = []
    first = brief.summarize_topic(TOPIC, client=_client([GOOD], calls), settings=settings)
    assert first["model_prose"] == GOOD
    assert first["text"] == brief.compose(GOOD, TOPIC)
    assert first["written_by"] == settings.openai_model
    assert (first["prompt_tokens"], first["completion_tokens"]) == (100, 20)
    assert brief.summarize_topic(TOPIC, _client([GOOD], calls), settings) == first
    changed = {**TOPIC, "posts": 1290}
    assert "1,290" in brief.summarize_topic(changed, _client([GOOD], calls), settings)["text"]
    assert len(calls) == 1


def test_rejected_drafts_are_sent_back(settings) -> None:
    calls: list[dict] = []
    client = _client([BAD, GOOD], calls)
    record = brief.summarize_topic(TOPIC, client=client, settings=settings)
    assert record["model_prose"] == GOOD
    assert record["prompt_tokens"] == 200
    assert "'9' is an amount" in record["rejected"][0]["problems"]
    assert "'9' is an amount" in calls[1]["messages"][-1]["content"]


def test_template_is_never_reported_or_cached_as_model_output(settings) -> None:
    calls: list[dict] = []
    client = _client([BAD], calls)
    record = brief.summarize_topic(TOPIC, client=client, settings=settings)
    assert len(calls) == brief.MAX_ATTEMPTS
    assert record["written_by"] == brief.TEMPLATE
    assert record["text"] == brief.template_brief(TOPIC)
    assert not (settings.cache_dir / "briefs.json").exists()


def test_failed_requests_fall_back_to_the_template(settings) -> None:
    def fail(**kwargs):
        raise RuntimeError("temporary")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
    assert brief.summarize_topic(TOPIC, client, settings)["written_by"] == brief.TEMPLATE


def _write_facts(settings, monkeypatch) -> None:
    settings.reports_dir.mkdir(parents=True)
    facts = {key: value for key, value in TOPIC.items() if key not in {"examples", "urls"}}
    pd.DataFrame([facts]).to_csv(settings.reports_dir / "topic_stats.csv", index=False)
    monkeypatch.setattr(
        brief,
        "_add_examples",
        lambda active, topics: [topic.update(examples=["A"], urls=["u1"]) for topic in topics],
    )


def test_report_names_the_author_and_passes_its_own_check(settings, monkeypatch) -> None:
    _write_facts(settings, monkeypatch)
    page = brief.run_briefs(settings).read_text(encoding="utf-8")
    assert "No language model was used" in page
    assert brief.check_briefs(settings) == []

    page = brief.run_briefs(settings, client=_client([GOOD], [])).read_text(encoding="utf-8")
    assert f"1 of 1 briefs were written by `{settings.openai_model}`" in page
    assert "Tokens: 100 prompt, 20 completion" in page
    assert brief.check_briefs(settings) == []


def test_check_finds_an_edited_brief(settings, monkeypatch) -> None:
    _write_facts(settings, monkeypatch)
    brief.run_briefs(settings, client=_client([GOOD], []))
    path = settings.reports_dir / "topic_briefs.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    records[0]["text"] = records[0]["text"].replace("40%", "45%")
    path.write_text(json.dumps(records), encoding="utf-8")
    assert len(brief.check_briefs(settings)) == 2
