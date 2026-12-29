"""Seven checks of the memory itself: which rows it stores and what each read returns."""

import re
from collections.abc import Callable, Iterable

from sgam_demo.extraction import Extractor
from sgam_demo.models import Episode
from sgam_demo.store import MemoryStore

DEADLINE = {"tenant_id": "acme", "subject": "mira", "attribute": "passport_deadline"}
JON = {"subject": "jon", "attribute": "passport_deadline"}


def run_checks(
    store: MemoryStore, episodes: list[Episode], extractor: Extractor
) -> list[tuple[str, bool]]:
    """Return a sentence and a result for each check. They fit only the sample messages."""
    checks: list[tuple[str, Callable[[], bool]]] = [
        (
            "a fact with confidence 1.4 is rejected and kept with the reason",
            lambda: [r["source_episode_id"] for r in store.rejected_writes()] == ["e4"],
        ),
        (
            "the new deadline closes the old one",
            lambda: store.current_fact(**DEADLINE)["value"] == "2026-06-30",
        ),
        (
            "the old deadline is still the answer for June 2",
            lambda: (
                store.point_in_time_fact(**DEADLINE, at="2026-06-02T12:00:00Z")["value"]
                == "2026-07-15"
            ),
        ),
        (
            "the current deadline names the message that it comes from",
            lambda: store.current_fact(**DEADLINE)["source_episode_id"] == "e2",
        ),
        (
            "Jon's deadline exists for globex and not for acme",
            lambda: (
                store.current_fact(tenant_id="globex", **JON)["value"] == "2026-09-20"
                and not store.current_facts(tenant_id="acme", subject="jon")
            ),
        ),
        (
            "a read can ask only for project decisions",
            lambda: (
                [
                    row["value"]
                    for row in store.current_facts(tenant_id="acme", memory_type="project_decision")
                ]
                == ["SQLite"]
            ),
        ),
        (
            "the messages give the same rows in reverse order",
            lambda: _rows(episodes, extractor) == _rows(reversed(episodes), extractor),
        ),
    ]
    return [(sentence, _passes(check)) for sentence, check in checks]


def _passes(check: Callable[[], bool]) -> bool:
    try:
        return check()
    except LookupError:
        return False


def _rows(episodes: Iterable[Episode], extractor: Extractor) -> list[tuple[str, ...]]:
    store = MemoryStore()
    store.ingest(episodes, extractor)
    columns = ("tenant_id", "subject", "attribute", "value", "valid_from", "valid_to")
    return [tuple(row[column] for column in columns) for row in store.history()]


def text_search(episodes: list[Episode], tenant_id: str, query: str) -> dict[str, int]:
    """Count the words of the query in each message, as a simple text memory would."""
    words = re.findall(r"\w+", query.lower())
    counts = {
        episode.episode_id: sum(word in episode.text.lower() for word in words)
        for episode in episodes
        if episode.tenant_id == tenant_id
    }
    return dict(sorted(counts.items(), key=lambda item: -item[1]))
