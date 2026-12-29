"""The memory rules, the command line, and the model path with a fake model."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from sgam_demo.cli import SAMPLE, main
from sgam_demo.evaluation import DEADLINE, run_checks, text_search
from sgam_demo.extraction import extract_candidates
from sgam_demo.llm import PROMPT, llm_extractor
from sgam_demo.models import Episode, MemoryFact, utc
from sgam_demo.store import MemoryStore, load_episodes


def message(day: str, episode_id: str = "e1", tenant_id: str = "acme") -> Episode:
    return Episode(episode_id, tenant_id, utc(f"2026-{day}T09:00:00Z"), "text")


def deadline(value: str, **more: object) -> dict[str, object]:
    return {"subject": "mira", "attribute": "passport_deadline", "value": value, **more}


def remember(store: MemoryStore, day: str, value: str, episode_id: str) -> None:
    store.ingest([message(day, episode_id)], lambda _: [deadline(value)])


def spans(store: MemoryStore) -> list[tuple[str, str, str | None]]:
    return [
        (row["value"], row["valid_from"][5:10], row["valid_to"] and row["valid_to"][5:10])
        for row in store.history()
    ]


def fake_model(answer: str, requests: list[dict] | None = None):
    def completion(**request):
        if requests is not None:
            requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    return completion


def test_all_checks_pass_for_the_sample() -> None:
    episodes = load_episodes(SAMPLE)
    store = MemoryStore()
    store.ingest(episodes)
    results = run_checks(store, episodes, extract_candidates)
    assert len(results) == 7
    assert [sentence for sentence, passed in results if not passed] == []


def test_checks_fail_when_the_extractor_finds_nothing() -> None:
    episodes = load_episodes(SAMPLE)
    store = MemoryStore()
    store.ingest(episodes, lambda _: [])
    passed = [sentence for sentence, ok in run_checks(store, episodes, lambda _: []) if ok]
    assert passed == ["the messages give the same rows in reverse order"]


def test_text_search_finds_both_deadlines() -> None:
    counts = text_search(load_episodes(SAMPLE), "acme", "Mira passport deadline")
    assert (counts["e1"], counts["e2"]) == (3, 3)
    assert "e5" not in counts


def test_late_message_gets_a_closed_row() -> None:
    store = MemoryStore()
    remember(store, "06-01", "2026-07-15", "e1")
    remember(store, "06-03", "2026-06-30", "e2")
    remember(store, "05-30", "2026-08-01", "e0")
    remember(store, "06-02", "2026-07-20", "e1b")
    assert spans(store) == [
        ("2026-08-01", "05-30", "06-01"),
        ("2026-07-15", "06-01", "06-02"),
        ("2026-07-20", "06-02", "06-03"),
        ("2026-06-30", "06-03", None),
    ]
    assert store.current_fact(**DEADLINE)["source_episode_id"] == "e2"


def test_same_value_again_changes_nothing() -> None:
    store = MemoryStore()
    remember(store, "06-01", "2026-07-15", "e1")
    remember(store, "06-03", "2026-07-15", "e2")
    assert spans(store) == [("2026-07-15", "06-01", None)]


def test_two_values_with_the_same_start_are_a_conflict() -> None:
    store = MemoryStore()
    remember(store, "06-01", "2026-07-15", "e1")
    remember(store, "06-01", "2026-06-30", "e2")
    assert spans(store) == [("2026-07-15", "06-01", None)]
    assert "same time: 2026-07-15" in store.rejected_writes()[0]["reason"]


def test_database_refuses_a_second_current_value() -> None:
    store = MemoryStore()
    remember(store, "06-01", "2026-07-15", "e1")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        store.db.execute(
            """
            insert into memory_facts (tenant_id, subject, attribute, value, memory_type,
                                      valid_from, source_episode_id, confidence)
            select tenant_id, subject, attribute, 'other', memory_type,
                   '2026-06-09T00:00:00Z', source_episode_id, confidence
            from memory_facts
            """
        )


def test_memory_stays_in_a_file(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    remember(MemoryStore(path), "06-01", "2026-07-15", "e1")
    store = MemoryStore(path)
    remember(store, "06-03", "2026-06-30", "e2")
    assert store.current_fact(**DEADLINE)["value"] == "2026-06-30"
    before = store.point_in_time_fact(**DEADLINE, at="2026-06-02T12:00:00Z")
    assert before["value"] == "2026-07-15"
    assert before["source_text"] == "text"


def test_times_with_other_zones_are_compared_as_utc() -> None:
    store = MemoryStore()
    candidate = deadline("2026-07-15", valid_from="2026-06-01T12:00:00+05:00")
    store.ingest([message("06-05")], lambda _: [candidate])
    assert store.history()[0]["valid_from"] == "2026-06-01T07:00:00Z"
    assert store.point_in_time_fact(**DEADLINE, at="2026-06-01T08:00:00Z")
    with pytest.raises(LookupError):
        store.point_in_time_fact(**DEADLINE, at="2026-06-01T08:00:00+05:00")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"subject": " "}, "subject is missing"),
        ({"value": None}, "value is missing"),
        ({"attribute": "passport_renewal_deadline"}, "unknown attribute"),
        ({"confidence": "high"}, "confidence is not a number: 'high'"),
        ({"confidence": 1.4}, "between 0 and 1, got 1.4"),
        ({"valid_from": "2026-06-03"}, "time without a zone"),
        ({"valid_from": "last week"}, "not a time"),
    ],
)
def test_bad_candidate_is_rejected_with_a_reason(change: dict, reason: str) -> None:
    store = MemoryStore()
    store.ingest([message("06-01")], lambda _: [deadline("2026-07-15") | change])
    [rejected] = store.rejected_writes()
    assert reason in rejected["reason"]
    assert json.loads(rejected["candidate_json"]) == deadline("2026-07-15") | change
    assert store.history() == []


def test_candidate_cannot_choose_the_tenant_or_the_source() -> None:
    other = {"tenant_id": "globex", "source_episode_id": "g1"}
    fact = MemoryFact.from_candidate(deadline("2026-07-15", **other), message("06-01"))
    assert (fact.tenant_id, fact.source_episode_id) == ("acme", "e1")


def test_model_does_not_see_the_tenant() -> None:
    requests: list[dict] = []
    answer = json.dumps({"facts": [deadline("2026-07-15", confidence=0.9)]})
    store = MemoryStore()
    store.ingest([message("06-01")], llm_extractor(fake_model(answer, requests)))
    assert store.current_fact(**DEADLINE)["confidence"] == 0.9
    [request] = requests
    assert json.loads(request["messages"][1]["content"]) == {
        "sent_at": "2026-06-01T09:00:00Z",
        "text": "text",
    }


@pytest.mark.parametrize(
    "answer", ["", "Sorry, no.", "[]", '{"facts": "none"}', '{"facts": ["x"]}']
)
def test_answer_without_facts_is_kept_and_the_run_goes_on(answer: str) -> None:
    store = MemoryStore()
    store.ingest([message("06-01"), message("06-02", "e2")], llm_extractor(fake_model(answer)))
    assert [row["source_episode_id"] for row in store.rejected_writes()] == ["e1", "e2"]
    assert json.loads(store.rejected_writes()[0]["candidate_json"]) == answer


def test_prompt_has_no_answers_of_the_sample() -> None:
    for word in ("mira", "jon", "globex", "sqlite", "concise", "2026", "invoice"):
        assert word not in PROMPT.lower()


def test_demo_prints_the_rows_and_the_reads(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    output = capsys.readouterr().out
    assert "2026-07-15  2026-06-01  2026-06-03  e1" in output
    assert "2026-06-30, from e2" in output
    assert "no fact for acme: jon.passport_deadline" in output


def test_demo_reads_your_own_messages(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "mine.json"
    item = {
        "episode_id": "m1",
        "tenant_id": "home",
        "observed_at": "2026-12-01T10:00:00+01:00",
        "text": "Priya prefers short answers.",
    }
    path.write_text(json.dumps([item]))
    assert main(["--episodes", str(path)]) == 0
    assert "priya.answer_style" in capsys.readouterr().out
    path.write_text(json.dumps([item, item]))
    assert main(["--episodes", str(path)]) == 1
    path.write_text(json.dumps([{"text": "no id"}]))
    assert main(["--episodes", str(path)]) == 1
    assert "message without episode_id, tenant_id, observed_at" in capsys.readouterr().err


def test_failed_check_gives_exit_code_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--eval"]) == 0
    monkeypatch.setattr("sgam_demo.cli.llm_extractor", lambda: lambda _: [])
    assert main(["--eval", "--extractor", "llm"]) == 1
    assert "1 of 7 checks passed" in capsys.readouterr().out


def test_model_error_is_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_network(**_):
        raise TimeoutError("no network")

    monkeypatch.setattr("sgam_demo.cli.llm_extractor", lambda: llm_extractor(no_network))
    assert main(["--extractor", "llm"]) == 1
    assert "did not answer: no network" in capsys.readouterr().err
