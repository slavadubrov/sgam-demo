from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal

MemoryType = Literal["preference", "task_state", "project_decision"]

ALLOWED_MEMORY_TYPES: set[str] = {"preference", "task_state", "project_decision"}


@dataclass(frozen=True)
class Episode:
    episode_id: str
    tenant_id: str
    observed_at: str
    text: str

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> Episode:
        required = ("episode_id", "tenant_id", "observed_at", "text")
        missing = [field for field in required if not payload.get(field)]
        if missing:
            raise ValueError(f"episode is missing required field(s): {missing}")
        parse_timestamp(str(payload["observed_at"]))
        return cls(
            episode_id=str(payload["episode_id"]),
            tenant_id=str(payload["tenant_id"]),
            observed_at=str(payload["observed_at"]),
            text=str(payload["text"]),
        )


@dataclass(frozen=True)
class MemoryFact:
    tenant_id: str
    subject: str
    attribute: str
    value: str
    memory_type: MemoryType
    valid_from: str
    source_episode_id: str
    confidence: float = 1.0
    schema_version: int = 1

    def validate(self) -> None:
        missing = [
            field
            for field in ("tenant_id", "subject", "attribute", "value")
            if not getattr(self, field)
        ]
        if missing:
            raise ValueError(f"memory fact is missing required field(s): {missing}")
        if self.memory_type not in ALLOWED_MEMORY_TYPES:
            raise ValueError(f"unknown memory_type: {self.memory_type}")
        if self.schema_version != 1:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        parse_timestamp(self.valid_from)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RejectedWrite:
    source_episode_id: str
    tenant_id: str
    reason: str
    candidate: dict[str, Any]


@dataclass(frozen=True)
class IngestReport:
    episodes: int = 0
    accepted_facts: int = 0
    rejected_facts: int = 0


def parse_timestamp(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"invalid RFC3339 timestamp: {value}") from exc
