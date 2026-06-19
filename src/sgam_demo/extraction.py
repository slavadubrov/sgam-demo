from __future__ import annotations

import re
from collections.abc import Callable

from sgam_demo.models import Episode, MemoryFact

Extractor = Callable[[Episode], list[MemoryFact]]


def extract_candidate_facts(episode: Episode) -> list[MemoryFact]:
    """Deterministic stand-in for an LLM structured-output extraction call."""
    text = episode.text
    facts: list[MemoryFact] = []

    if "prefers concise answers" in text:
        facts.append(
            MemoryFact(
                tenant_id=episode.tenant_id,
                subject="mira",
                attribute="answer_style",
                value="concise",
                memory_type="preference",
                valid_from=episode.observed_at,
                source_episode_id=episode.episode_id,
            )
        )

    passport_match = re.search(
        r"passport .* deadline (?:is|to) (\d{4}-\d{2}-\d{2})", text
    )
    if passport_match:
        subject = "jon" if "Jon from Globex" in text else "mira"
        facts.append(
            MemoryFact(
                tenant_id=episode.tenant_id,
                subject=subject,
                attribute="passport_deadline",
                value=passport_match.group(1),
                memory_type="task_state",
                valid_from=episode.observed_at,
                source_episode_id=episode.episode_id,
            )
        )

    if "chose SQLite" in text:
        facts.append(
            MemoryFact(
                tenant_id=episode.tenant_id,
                subject="invoice_parser",
                attribute="local_store",
                value="SQLite",
                memory_type="project_decision",
                valid_from=episode.observed_at,
                source_episode_id=episode.episode_id,
            )
        )

    if "confidence score is 1.4" in text:
        facts.append(
            MemoryFact(
                tenant_id=episode.tenant_id,
                subject="mira",
                attribute="reminder_channel",
                value="email",
                memory_type="preference",
                valid_from=episode.observed_at,
                source_episode_id=episode.episode_id,
                confidence=1.4,
            )
        )

    return facts
