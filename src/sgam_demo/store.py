"""The memory in SQLite: messages, facts with a start and an end, and rejected writes."""

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from sgam_demo.extraction import BadAnswer, Extractor, extract_candidates
from sgam_demo.models import Episode, MemoryFact, utc

SCHEMA = """
create table if not exists episodes (
    episode_id text primary key,
    tenant_id text not null,
    observed_at text not null,
    text text not null
);

create table if not exists memory_facts (
    fact_id integer primary key,
    tenant_id text not null,
    subject text not null,
    attribute text not null,
    value text not null,
    memory_type text not null,
    valid_from text not null,
    valid_to text,  -- null: the value is current
    supersedes integer references memory_facts (fact_id),
    source_episode_id text not null references episodes (episode_id),
    confidence real not null,
    check (valid_to is null or valid_from < valid_to)
);

-- The database itself refuses a second current value for the same attribute.
create unique index if not exists one_current_value
on memory_facts (tenant_id, subject, attribute)
where valid_to is null;

create table if not exists rejected_writes (
    rejected_id integer primary key,
    tenant_id text not null,
    source_episode_id text not null references episodes (episode_id),
    reason text not null,
    candidate_json text not null
);
"""

# A null parameter switches its filter off. Without :at the query returns the current facts.
READ = """
select f.*, e.text as source_text
from memory_facts f
join episodes e on e.episode_id = f.source_episode_id
where f.tenant_id = :tenant_id
  and (:subject is null or f.subject = :subject)
  and (:attribute is null or f.attribute = :attribute)
  and (:memory_type is null or f.memory_type = :memory_type)
  and case
        when :at is null then f.valid_to is null
        else f.valid_from <= :at and (f.valid_to is null or f.valid_to > :at)
      end
order by f.memory_type, f.subject, f.attribute
"""


class MemoryStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma foreign_keys = on")
        self.db.executescript(SCHEMA)

    def ingest(
        self, episodes: Iterable[Episode], extractor: Extractor = extract_candidates
    ) -> None:
        """Save every message, then the facts that the extractor finds in it."""
        for episode in episodes:
            self._add_episode(episode)
            try:
                candidates = extractor(episode)
            except BadAnswer as error:
                with self.db:
                    self._reject(episode, error.answer, str(error))
                continue
            for candidate in candidates:
                self._write(episode, candidate)

    def _add_episode(self, episode: Episode) -> None:
        with self.db:
            self.db.execute(
                "insert into episodes values (?, ?, ?, ?)",
                (episode.episode_id, episode.tenant_id, episode.observed_at, episode.text),
            )

    def _write(self, episode: Episode, candidate: Any) -> None:
        with self.db:
            # Take the write lock before reading, so that two writers cannot close the same row.
            self.db.execute("begin immediate")
            try:
                self._insert(MemoryFact.from_candidate(candidate, episode))
            except ValueError as error:
                self._reject(episode, candidate, str(error))

    def _insert(self, fact: MemoryFact) -> None:
        """Put the fact between its neighbours in time, also when its message arrives late."""
        key = (fact.tenant_id, fact.subject, fact.attribute, fact.valid_from)
        earlier = self.db.execute(
            """
            select fact_id, value, valid_from from memory_facts
            where tenant_id = ? and subject = ? and attribute = ? and valid_from <= ?
            order by valid_from desc limit 1
            """,
            key,
        ).fetchone()
        later = self.db.execute(
            """
            select valid_from from memory_facts
            where tenant_id = ? and subject = ? and attribute = ? and valid_from > ?
            order by valid_from limit 1
            """,
            key,
        ).fetchone()
        if earlier and earlier["value"] == fact.value:
            return  # Nothing changed.
        if earlier and earlier["valid_from"] == fact.valid_from:
            raise ValueError(f"another value starts at the same time: {earlier['value']}")
        if earlier:
            self.db.execute(
                "update memory_facts set valid_to = ? where fact_id = ?",
                (fact.valid_from, earlier["fact_id"]),
            )
        self.db.execute(
            """
            insert into memory_facts (
                tenant_id, subject, attribute, value, memory_type,
                valid_from, valid_to, supersedes, source_episode_id, confidence
            ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fact.tenant_id,
                fact.subject,
                fact.attribute,
                fact.value,
                fact.memory_type,
                fact.valid_from,
                later["valid_from"] if later else None,
                earlier["fact_id"] if earlier else None,
                fact.source_episode_id,
                fact.confidence,
            ),
        )

    def _reject(self, episode: Episode, candidate: Any, reason: str) -> None:
        self.db.execute(
            """
            insert into rejected_writes (tenant_id, source_episode_id, reason, candidate_json)
            values (?, ?, ?, ?)
            """,
            (episode.tenant_id, episode.episode_id, reason, json.dumps(candidate)),
        )

    def current_fact(self, *, tenant_id: str, subject: str, attribute: str) -> sqlite3.Row:
        """The value that is true now. LookupError if this tenant has none."""
        return self._one(tenant_id, subject, attribute, at=None)

    def point_in_time_fact(
        self, *, tenant_id: str, subject: str, attribute: str, at: str
    ) -> sqlite3.Row:
        """The value that was true at this time. LookupError if this tenant had none."""
        return self._one(tenant_id, subject, attribute, at=utc(at))

    def current_facts(
        self,
        *,
        tenant_id: str,
        subject: str | None = None,
        memory_type: str | None = None,
    ) -> list[sqlite3.Row]:
        """All values that are true now for one tenant, optionally of one subject or type."""
        return self._read(tenant_id=tenant_id, subject=subject, memory_type=memory_type)

    def _one(self, tenant_id: str, subject: str, attribute: str, at: str | None) -> sqlite3.Row:
        rows = self._read(tenant_id=tenant_id, subject=subject, attribute=attribute, at=at)
        if not rows:
            when = f" at {at}" if at else ""
            raise LookupError(f"no fact for {tenant_id}: {subject}.{attribute}{when}")
        return rows[0]

    def _read(self, **filters: str | None) -> list[sqlite3.Row]:
        unused = dict.fromkeys(("subject", "attribute", "memory_type", "at"))
        return self.db.execute(READ, unused | filters).fetchall()

    def history(self) -> list[sqlite3.Row]:
        """Every stored row of every tenant, for the output of the demo."""
        return self.db.execute(
            "select * from memory_facts order by tenant_id, subject, attribute, valid_from"
        ).fetchall()

    def rejected_writes(self) -> list[sqlite3.Row]:
        return self.db.execute("select * from rejected_writes order by rejected_id").fetchall()


def load_episodes(path: Path) -> list[Episode]:
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{path} must hold a JSON list of messages")
    return [Episode.from_json(item) for item in items]
