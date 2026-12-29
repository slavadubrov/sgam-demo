"""Read messages into the memory, then print the rows and ask five questions."""

import argparse
import sqlite3
import sys
from pathlib import Path

from sgam_demo.evaluation import DEADLINE, JON, run_checks, text_search
from sgam_demo.extraction import Extractor, extract_candidates
from sgam_demo.llm import llm_extractor
from sgam_demo.models import Episode
from sgam_demo.store import MemoryStore, load_episodes

SAMPLE = Path(__file__).resolve().parents[2] / "sample_episodes.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="demo.py", description=__doc__)
    parser.add_argument("--episodes", type=Path, default=SAMPLE, help="your own messages (JSON)")
    parser.add_argument(
        "--extractor",
        choices=["deterministic", "llm"],
        default="deterministic",
        help="fixed patterns for the sample messages, or one model call for each message",
    )
    parser.add_argument(
        "--eval", action="store_true", help="check the memory with the sample messages"
    )
    args = parser.parse_args(argv)
    if args.eval and args.episodes != SAMPLE:
        parser.error("--eval works only with the sample messages")
    try:
        extractor = llm_extractor() if args.extractor == "llm" else extract_candidates
        episodes = load_episodes(args.episodes)
        store = MemoryStore()
        store.ingest(episodes, extractor)
        if args.eval:
            return print_checks(store, episodes, extractor)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        print(f"demo.py: {error}", file=sys.stderr)
        return 1
    print_rows(store)
    if args.episodes == SAMPLE:
        print_reads(store, episodes)
    return 0


def print_rows(store: MemoryStore) -> None:
    print("Facts")
    rows = [("tenant", "fact", "value", "from", "to", "source")]
    for row in store.history():
        fact = f"{row['subject']}.{row['attribute']}"
        end = row["valid_to"][:10] if row["valid_to"] else "open"
        start = row["valid_from"][:10]
        rows.append((row["tenant_id"], fact, row["value"], start, end, row["source_episode_id"]))
    _print_table(rows)
    print("\nRejected writes")
    for row in store.rejected_writes():
        print(f"  {row['source_episode_id']}  {row['reason']}")
        print(f"      {row['candidate_json']}")


def print_reads(store: MemoryStore, episodes: list[Episode]) -> None:
    query = "Mira passport deadline"
    found = [f"{name} has {n} of 3" for name, n in text_search(episodes, "acme", query).items()]
    now = store.current_fact(**DEADLINE)
    before = store.point_in_time_fact(**DEADLINE, at="2026-06-02T12:00:00Z")
    decisions = store.current_facts(tenant_id="acme", memory_type="project_decision")
    names = [f"{row['subject']}.{row['attribute']} = {row['value']}" for row in decisions]
    try:
        other = store.current_fact(tenant_id="acme", **JON)["value"]
    except LookupError as error:
        other = str(error)
    print("\nReads")
    _print_table(
        [
            (f'text search "{query}"', "words found: " + ", ".join(found[:2])),
            ("Mira's deadline now", f"{now['value']}, from {now['source_episode_id']}"),
            ("Mira's deadline on June 2", f"{before['value']}, from {before['source_episode_id']}"),
            ("project decisions of acme", ", ".join(names)),
            ("Jon's deadline, asked by acme", other),
        ]
    )


def print_checks(store: MemoryStore, episodes: list[Episode], extractor: Extractor) -> int:
    results = run_checks(store, episodes, extractor)
    for sentence, passed in results:
        print(f"{'PASS' if passed else 'FAIL'}  {sentence}")
    passed_count = sum(passed for _, passed in results)
    print(f"\n{passed_count} of {len(results)} checks passed")
    return 0 if passed_count == len(results) else 1


def _print_table(rows: list[tuple[str, ...]]) -> None:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        cells = (cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        print(("  " + "  ".join(cells)).rstrip())
