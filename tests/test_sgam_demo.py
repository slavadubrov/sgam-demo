from __future__ import annotations

import json
from pathlib import Path

import pytest

from sgam_demo.cli import DEFAULT_EPISODES_PATH, build_extractor, naive_text_search
from sgam_demo.env import load_env_file
from sgam_demo.evaluation import build_store, run_checks
from sgam_demo.llm import DEFAULT_MODEL, LLMConfig, LLMExtractor
from sgam_demo.models import Episode, MemoryFact
from sgam_demo.store import MemoryStore


def test_reverse_order_keeps_current_fact():
    _, episodes = build_store(DEFAULT_EPISODES_PATH)
    store = MemoryStore.in_memory()
    report = store.ingest([Episode(**item) for item in reversed(episodes[:2])])
    assert report.rejected_facts == 1
    current = store.current_fact(
        tenant_id="acme",
        subject="mira",
        attribute="passport_deadline",
        memory_type="task_state",
    )
    assert current["source_episode_id"] == "e2"


def test_current_fact_supersedes_stale_note() -> None:
    store, _ = build_store(DEFAULT_EPISODES_PATH)

    active = store.current_fact(
        tenant_id="acme",
        subject="mira",
        attribute="passport_deadline",
        memory_type="task_state",
    )
    earlier = store.point_in_time_fact(
        tenant_id="acme",
        subject="mira",
        attribute="passport_deadline",
        memory_type="task_state",
        at="2026-06-02T12:00:00Z",
    )

    assert active["value"] == "2026-06-30"
    assert active["source_episode_id"] == "e2"
    assert active["supersedes"] is not None
    assert earlier["value"] == "2026-07-15"


def test_naive_text_search_can_return_stale_episode() -> None:
    _, episodes = build_store(DEFAULT_EPISODES_PATH)

    stale = naive_text_search(episodes, "acme", "Mira passport deadline")

    assert stale["episode_id"] == "e1"
    assert "2026-07-15" in stale["text"]


def test_validation_rejects_malformed_candidate() -> None:
    store, _ = build_store(DEFAULT_EPISODES_PATH)

    rejected = store.rejected_writes(tenant_id="acme")

    assert len(rejected) == 1
    assert rejected[0]["source_episode_id"] == "e4"
    assert "confidence must be between 0 and 1" in rejected[0]["reason"]
    with pytest.raises(LookupError):
        store.current_fact(
            tenant_id="acme",
            subject="mira",
            attribute="reminder_channel",
            memory_type="preference",
        )


def test_memory_type_filter_and_tenant_scope() -> None:
    store, _ = build_store(DEFAULT_EPISODES_PATH)

    decisions = store.current_facts(tenant_id="acme", memory_type="project_decision")
    globex = store.current_fact(
        tenant_id="globex",
        subject="jon",
        attribute="passport_deadline",
        memory_type="task_state",
    )

    assert [decision["subject"] for decision in decisions] == ["invoice_parser"]
    assert decisions[0]["value"] == "SQLite"
    assert globex["value"] == "2026-09-20"
    with pytest.raises(LookupError):
        store.current_fact(
            tenant_id="acme",
            subject="jon",
            attribute="passport_deadline",
            memory_type="task_state",
        )


def test_article_aligned_evaluation_checks_pass() -> None:
    checks = run_checks(Path(DEFAULT_EPISODES_PATH))

    assert all(check.passed for check in checks)
    assert {check.name for check in checks} == {
        "schema validation",
        "stale invalidation",
        "temporal lookup",
        "provenance grounding",
        "tenant scope",
        "memory-type filter",
    }


def test_memory_fact_validation_is_strict() -> None:
    malformed = MemoryFact(
        tenant_id="acme",
        subject="mira",
        attribute="answer_style",
        value="concise",
        memory_type="preference",
        valid_from="2026-06-01T09:00:00Z",
        source_episode_id="e1",
        confidence=1.1,
    )

    with pytest.raises(ValueError, match="confidence"):
        malformed.validate()


def test_env_loader_keeps_real_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "SGAM_LLM_MODEL=deepseek/deepseek-v4-flash",
                "SGAM_LLM_API_KEY=file-key",
                "export SGAM_LLM_TIMEOUT_SECONDS=5",
            ]
        )
    )
    monkeypatch.setenv("SGAM_LLM_API_KEY", "real-key")

    load_env_file(env_file)

    assert LLMConfig.from_env().api_key == "real-key"
    assert LLMConfig.from_env().model == "deepseek/deepseek-v4-flash"
    assert LLMConfig.from_env().timeout_seconds == 5.0


def test_llm_config_defaults_to_deepseek(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SGAM_LLM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("SGAM_LLM_API_KEY_ENV", "CUSTOM_PROVIDER_KEY")
    monkeypatch.setenv("CUSTOM_PROVIDER_KEY", "custom-key")

    config = LLMConfig.from_env()

    assert config.api_key == "custom-key"
    assert config.api_base is None
    assert config.model == DEFAULT_MODEL


def test_llm_extractor_uses_litellm_json_response() -> None:
    captured: dict[str, object] = {}

    def fake_completion(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "facts": [
                                    {
                                        "subject": "mira",
                                        "attribute": "answer_style",
                                        "value": "concise",
                                        "memory_type": "preference",
                                        "confidence": 0.91,
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        }

    episode = Episode(
        episode_id="e1",
        tenant_id="acme",
        observed_at="2026-06-01T09:00:00Z",
        text="Mira prefers concise answers.",
    )
    extractor = LLMExtractor(
        LLMConfig(
            api_key="test-key",
            api_base="https://provider.example/v1",
            model="openai/provider-model",
        ),
        completion_fn=fake_completion,
    )

    facts = extractor.extract(episode)

    assert captured["model"] == "openai/provider-model"
    assert captured["api_key"] == "test-key"
    assert captured["api_base"] == "https://provider.example/v1"
    assert captured["response_format"] == {"type": "json_object"}
    assert facts[0].tenant_id == "acme"
    assert facts[0].source_episode_id == "e1"
    assert facts[0].confidence == 0.91


def test_build_extractor_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="extractor must"):
        build_extractor("unknown")
