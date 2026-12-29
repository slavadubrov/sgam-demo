"""The schema: what a message is, what a fact is, and which facts may be stored."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Self


@dataclass(frozen=True)
class Attribute:
    memory_type: str
    description: str  # The model reads this text.


# The memory knows only these attributes. The list goes into the prompt, and every write is checked
# against it. With two names for one attribute, an old value would stay open under the other name.
ATTRIBUTES = {
    "passport_deadline": Attribute(
        "task_state", "the date until which a person must renew a passport, as YYYY-MM-DD"
    ),
    "answer_style": Attribute(
        "preference", "how a person wants answers to be written, in one or two words"
    ),
    "reminder_channel": Attribute(
        "preference", "how a person wants to be reminded, for example email"
    ),
    "local_store": Attribute(
        "project_decision", "the database that a project uses on a developer's computer"
    ),
}


def utc(value: object) -> str:
    """Write a time as UTC in one format, because SQLite compares times as text."""
    try:
        time = datetime.fromisoformat(str(value))
    except ValueError:
        raise ValueError(f"not a time: {value!r}") from None
    if time.tzinfo is None:
        raise ValueError(f"time without a zone: {value!r}")
    return time.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Episode:
    """One message as it came in."""

    episode_id: str
    tenant_id: str
    observed_at: str
    text: str

    @classmethod
    def from_json(cls, item: Mapping[str, Any]) -> Self:
        fields = ("episode_id", "tenant_id", "observed_at", "text")
        if missing := [name for name in fields if not item.get(name)]:
            raise ValueError(f"message without {', '.join(missing)}: {item}")
        return cls(
            episode_id=str(item["episode_id"]),
            tenant_id=str(item["tenant_id"]),
            observed_at=utc(item["observed_at"]),
            text=str(item["text"]),
        )


@dataclass(frozen=True)
class MemoryFact:
    """A checked fact. Only `from_candidate` makes one, so every stored fact passed the checks."""

    tenant_id: str
    source_episode_id: str
    subject: str
    attribute: str
    value: str
    valid_from: str
    confidence: float

    @property
    def memory_type(self) -> str:
        return ATTRIBUTES[self.attribute].memory_type

    @classmethod
    def from_candidate(cls, candidate: Mapping[str, Any], episode: Episode) -> Self:
        """Check a proposed fact. Raise ValueError with the reason if it must not be stored.

        The tenant and the source come from the message. A candidate cannot change them.
        """
        for name in ("subject", "attribute", "value"):
            if not isinstance(candidate.get(name), str) or not candidate[name].strip():
                raise ValueError(f"{name} is missing")
        if candidate["attribute"] not in ATTRIBUTES:
            raise ValueError(f"unknown attribute: {candidate['attribute']}")
        confidence = candidate.get("confidence", 1.0)
        if isinstance(confidence, bool) or not isinstance(confidence, int | float):
            raise ValueError(f"confidence is not a number: {confidence!r}")
        if not 0 <= confidence <= 1:
            raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
        return cls(
            tenant_id=episode.tenant_id,
            source_episode_id=episode.episode_id,
            subject=candidate["subject"].strip(),
            attribute=candidate["attribute"],
            value=candidate["value"].strip(),
            valid_from=utc(candidate.get("valid_from") or episode.observed_at),
            confidence=float(confidence),
        )
