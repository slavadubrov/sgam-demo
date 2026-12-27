from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from sgam_demo.extraction import Extractor, extract_candidate_facts
from sgam_demo.models import (
    Episode,
    IngestReport,
    MemoryFact,
    RejectedWrite,
    parse_timestamp,
)


class MemoryStore:
    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self.db.row_factory = sqlite3.Row

    @classmethod
    def in_memory(cls) -> MemoryStore:
        db = sqlite3.connect(":memory:")
        store = cls(db)
        store.create_schema()
        return store

    def create_schema(self) -> None:
        self.db.executescript(
            """
            create table episodes (
                episode_id text primary key,
                tenant_id text not null,
                observed_at text not null,
                text text not null
            );

            create table memory_facts (
                fact_id integer primary key autoincrement,
                tenant_id text not null,
                subject text not null,
                attribute text not null,
                value text not null,
                memory_type text not null,
                schema_version integer not null,
                valid_from text not null,
                valid_to text,
                supersedes integer,
                source_episode_id text not null,
                confidence real not null,
                foreign key(source_episode_id) references episodes(episode_id),
                foreign key(supersedes) references memory_facts(fact_id)
            );

            create table rejected_writes (
                rejected_id integer primary key autoincrement,
                source_episode_id text not null,
                tenant_id text not null,
                reason text not null,
                candidate_json text not null,
                foreign key(source_episode_id) references episodes(episode_id)
            );

            create index memory_facts_current_idx
                on memory_facts (
                    tenant_id, memory_type, subject, attribute, valid_to
                );

            create index memory_facts_temporal_idx
                on memory_facts (
                    tenant_id, memory_type, subject, attribute, valid_from, valid_to
                );
            """
        )

    def ingest(
        self,
        episodes: Iterable[Episode],
        extractor: Extractor = extract_candidate_facts,
    ) -> IngestReport:
        accepted = 0
        rejected = 0
        episode_count = 0

        for episode in episodes:
            episode_count += 1
            self.add_episode(episode)
            for fact in extractor(episode):
                try:
                    fact.validate()
                    self.insert_fact(fact)
                except ValueError as exc:
                    self.reject_fact(
                        RejectedWrite(
                            source_episode_id=episode.episode_id,
                            tenant_id=episode.tenant_id,
                            reason=str(exc),
                            candidate=fact.to_json(),
                        )
                    )
                    rejected += 1
                    continue

                accepted += 1

        self.db.commit()
        return IngestReport(
            episodes=episode_count,
            accepted_facts=accepted,
            rejected_facts=rejected,
        )

    def add_episode(self, episode: Episode) -> None:
        self.db.execute(
            """
            insert into episodes (episode_id, tenant_id, observed_at, text)
            values (?, ?, ?, ?)
            """,
            (episode.episode_id, episode.tenant_id, episode.observed_at, episode.text),
        )

    def insert_fact(self, fact: MemoryFact) -> None:
        supersedes = self.close_previous_fact(fact)
        self.db.execute(
            """
            insert into memory_facts (
                tenant_id, subject, attribute, value, memory_type, schema_version,
                valid_from, valid_to, supersedes, source_episode_id, confidence
            )
            values (?, ?, ?, ?, ?, ?, ?, null, ?, ?, ?)
            """,
            (
                fact.tenant_id,
                fact.subject,
                fact.attribute,
                fact.value,
                fact.memory_type,
                fact.schema_version,
                fact.valid_from,
                supersedes,
                fact.source_episode_id,
                fact.confidence,
            ),
        )

    def close_previous_fact(self, fact: MemoryFact) -> int | None:
        row = self.db.execute(
            """
            select fact_id, valid_from
            from memory_facts
            where tenant_id = ?
              and memory_type = ?
              and subject = ?
              and attribute = ?
              and valid_to is null
            order by valid_from desc
            limit 1
            """,
            (fact.tenant_id, fact.memory_type, fact.subject, fact.attribute),
        ).fetchone()
        if row is None:
            return None

        if parse_timestamp(fact.valid_from) < parse_timestamp(row["valid_from"]):
            raise ValueError("Fact predates the current fact")

        self.db.execute(
            "update memory_facts set valid_to = ? where fact_id = ?",
            (fact.valid_from, row["fact_id"]),
        )
        return int(row["fact_id"])

    def reject_fact(self, rejected: RejectedWrite) -> None:
        self.db.execute(
            """
            insert into rejected_writes (
                source_episode_id, tenant_id, reason, candidate_json
            )
            values (?, ?, ?, ?)
            """,
            (
                rejected.source_episode_id,
                rejected.tenant_id,
                rejected.reason,
                json.dumps(rejected.candidate, sort_keys=True),
            ),
        )

    def current_fact(
        self,
        *,
        tenant_id: str,
        subject: str,
        attribute: str,
        memory_type: str | None = None,
    ) -> sqlite3.Row:
        rows = self.current_facts(
            tenant_id=tenant_id,
            subject=subject,
            attribute=attribute,
            memory_type=memory_type,
        )
        if not rows:
            raise LookupError(f"no active fact for {tenant_id}/{subject}/{attribute}")
        return rows[0]

    def current_facts(
        self,
        *,
        tenant_id: str,
        subject: str | None = None,
        attribute: str | None = None,
        memory_type: str | None = None,
    ) -> list[sqlite3.Row]:
        filters = ["f.tenant_id = ?", "f.valid_to is null"]
        params: list[str] = [tenant_id]
        if memory_type is not None:
            filters.append("f.memory_type = ?")
            params.append(memory_type)
        if subject is not None:
            filters.append("f.subject = ?")
            params.append(subject)
        if attribute is not None:
            filters.append("f.attribute = ?")
            params.append(attribute)

        where_clause = " and ".join(filters)
        return list(
            self.db.execute(
                f"""
                select f.*, e.text as source_text
                from memory_facts f
                join episodes e on e.episode_id = f.source_episode_id
                where {where_clause}
                order by f.memory_type, f.subject, f.attribute
                """,
                params,
            )
        )

    def point_in_time_fact(
        self,
        *,
        tenant_id: str,
        subject: str,
        attribute: str,
        at: str,
        memory_type: str | None = None,
    ) -> sqlite3.Row:
        filters = [
            "tenant_id = ?",
            "subject = ?",
            "attribute = ?",
            "valid_from <= ?",
            "(valid_to is null or valid_to > ?)",
        ]
        params = [tenant_id, subject, attribute, at, at]
        if memory_type is not None:
            filters.append("memory_type = ?")
            params.append(memory_type)

        where_clause = " and ".join(filters)
        row = self.db.execute(
            f"""
            select *
            from memory_facts
            where {where_clause}
            order by valid_from desc
            limit 1
            """,
            params,
        ).fetchone()
        if row is None:
            raise LookupError(f"no fact for {tenant_id}/{subject}/{attribute} at {at}")
        return row

    def rejected_writes(self, *, tenant_id: str | None = None) -> list[sqlite3.Row]:
        if tenant_id is None:
            return list(
                self.db.execute(
                    """
                    select *
                    from rejected_writes
                    order by rejected_id
                    """
                )
            )
        return list(
            self.db.execute(
                """
                select *
                from rejected_writes
                where tenant_id = ?
                order by rejected_id
                """,
                (tenant_id,),
            )
        )


def load_episodes(path: Path) -> list[Episode]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, list):
        raise ValueError("episode file must contain a JSON list")
    return [Episode.from_json(item) for item in payload]
