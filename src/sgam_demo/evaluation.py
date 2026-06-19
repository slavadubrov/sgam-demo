from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sgam_demo.extraction import Extractor, extract_candidate_facts
from sgam_demo.store import MemoryStore, load_episodes


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def build_store(
    episodes_path: Path,
    extractor: Extractor = extract_candidate_facts,
) -> tuple[MemoryStore, list[dict[str, str]]]:
    episodes = load_episodes(episodes_path)
    store = MemoryStore.in_memory()
    store.ingest(episodes, extractor=extractor)
    raw_episodes = [
        {
            "episode_id": episode.episode_id,
            "tenant_id": episode.tenant_id,
            "observed_at": episode.observed_at,
            "text": episode.text,
        }
        for episode in episodes
    ]
    return store, raw_episodes


def run_checks(
    episodes_path: Path,
    extractor: Extractor = extract_candidate_facts,
) -> list[CheckResult]:
    store, _ = build_store(episodes_path, extractor=extractor)
    return [
        _check_schema_validation(store),
        _check_stale_invalidation(store),
        _check_temporal_lookup(store),
        _check_provenance_grounding(store),
        _check_tenant_scope(store),
        _check_memory_type_filter(store),
    ]


def _check_schema_validation(store: MemoryStore) -> CheckResult:
    rejected = store.rejected_writes(tenant_id="acme")
    passed = len(rejected) == 1 and "confidence" in rejected[0]["reason"]
    return CheckResult(
        name="schema validation",
        passed=passed,
        detail="malformed confidence=1.4 candidate was rejected",
    )


def _check_stale_invalidation(store: MemoryStore) -> CheckResult:
    active = store.current_fact(
        tenant_id="acme",
        subject="mira",
        attribute="passport_deadline",
        memory_type="task_state",
    )
    passed = active["value"] == "2026-06-30" and active["supersedes"] is not None
    return CheckResult(
        name="stale invalidation",
        passed=passed,
        detail="new passport deadline supersedes the earlier deadline",
    )


def _check_temporal_lookup(store: MemoryStore) -> CheckResult:
    earlier = store.point_in_time_fact(
        tenant_id="acme",
        subject="mira",
        attribute="passport_deadline",
        memory_type="task_state",
        at="2026-06-02T12:00:00Z",
    )
    passed = earlier["value"] == "2026-07-15"
    return CheckResult(
        name="temporal lookup",
        passed=passed,
        detail="point-in-time query still sees the original value",
    )


def _check_provenance_grounding(store: MemoryStore) -> CheckResult:
    active = store.current_fact(
        tenant_id="acme",
        subject="mira",
        attribute="passport_deadline",
        memory_type="task_state",
    )
    passed = (
        active["source_episode_id"] == "e2"
        and "deadline to 2026-06-30" in active["source_text"]
    )
    return CheckResult(
        name="provenance grounding",
        passed=passed,
        detail="current fact cites the episode that changed the value",
    )


def _check_tenant_scope(store: MemoryStore) -> CheckResult:
    globex = store.current_fact(
        tenant_id="globex",
        subject="jon",
        attribute="passport_deadline",
        memory_type="task_state",
    )
    try:
        store.current_fact(
            tenant_id="acme",
            subject="jon",
            attribute="passport_deadline",
            memory_type="task_state",
        )
    except LookupError:
        no_cross_tenant_match = True
    else:
        no_cross_tenant_match = False

    passed = globex["value"] == "2026-09-20" and no_cross_tenant_match
    return CheckResult(
        name="tenant scope",
        passed=passed,
        detail="Globex state is unavailable from the Acme tenant scope",
    )


def _check_memory_type_filter(store: MemoryStore) -> CheckResult:
    decisions = store.current_facts(tenant_id="acme", memory_type="project_decision")
    passed = len(decisions) == 1 and decisions[0]["subject"] == "invoice_parser"
    return CheckResult(
        name="memory-type filter",
        passed=passed,
        detail="structured reads can ask only for project decisions",
    )
