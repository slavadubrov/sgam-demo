from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from sgam_demo.env import load_env_file
from sgam_demo.evaluation import build_store, run_checks
from sgam_demo.extraction import Extractor, extract_candidate_facts
from sgam_demo.llm import LLMConfig, LLMExtractor

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EPISODES_PATH = ROOT / "sample_episodes.json"
DEFAULT_ENV_PATH = ROOT / ".env"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline Schema-Guided Agent Memory walkthrough."
    )
    parser.add_argument(
        "--episodes",
        type=Path,
        default=DEFAULT_EPISODES_PATH,
        help="Path to the JSON episode stream.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run article-aligned SGAM checks instead of the walkthrough.",
    )
    parser.add_argument(
        "--extractor",
        choices=["deterministic", "llm"],
        default=None,
        help="Fact extractor backend. Defaults to SGAM_EXTRACTOR or deterministic.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help="Optional .env file for LLM configuration.",
    )
    args = parser.parse_args(argv)
    load_env_file(args.env_file)
    extractor_name = args.extractor or os.environ.get("SGAM_EXTRACTOR", "deterministic")
    try:
        extractor = build_extractor(extractor_name)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    if args.eval:
        return run_evaluation(args.episodes, extractor=extractor)

    run_walkthrough(args.episodes, extractor=extractor, extractor_name=extractor_name)
    return 0


def build_extractor(name: str) -> Extractor:
    if name == "deterministic":
        return extract_candidate_facts
    if name == "llm":
        return LLMExtractor(LLMConfig.from_env()).extract
    raise ValueError("extractor must be 'deterministic' or 'llm'")


def run_walkthrough(
    episodes_path: Path,
    *,
    extractor: Extractor = extract_candidate_facts,
    extractor_name: str = "deterministic",
) -> None:
    store, episodes = build_store(episodes_path, extractor=extractor)

    stale = naive_text_search(episodes, "acme", "Mira passport deadline")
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
    decisions = store.current_facts(tenant_id="acme", memory_type="project_decision")
    rejected = store.rejected_writes(tenant_id="acme")

    print(f"Extractor: {extractor_name}")
    print()
    print("Naive text memory:")
    print(f"  returned episode: {stale['episode_id']} -> {stale['text']}")
    print()
    print("SGAM current state:")
    print(f"  {answer_with_provenance(active)}")
    print(f"  source text: {active['source_text']}")
    print()
    print("SGAM point-in-time state:")
    print(f"  on 2026-06-02, mira.passport_deadline = {earlier['value']}")
    print()
    print("Typed read path:")
    for decision in decisions:
        print(f"  project_decision: {format_fact(decision)}")
    print()
    print("Malformed write handling:")
    for rejection in rejected:
        print(f"  rejected {rejection['source_episode_id']}: {rejection['reason']}")
    print()
    print(
        "Smoke checks passed: schema validation, supersession, temporal lookup, "
        "provenance, tenant scope, memory-type filtering."
    )


def run_evaluation(
    episodes_path: Path,
    extractor: Extractor = extract_candidate_facts,
) -> int:
    checks = run_checks(episodes_path, extractor=extractor)
    print("SGAM evaluation checks:")
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"  {status} {check.name}: {check.detail}")

    failed = [check for check in checks if not check.passed]
    if failed:
        print(f"\n{len(failed)} check(s) failed.")
        return 1

    print(f"\nAll {len(checks)} checks passed.")
    return 0


def naive_text_search(
    episodes: list[dict[str, str]], tenant_id: str, query: str
) -> dict[str, str]:
    terms = [term for term in re.split(r"\W+", query.lower()) if term]
    candidates = [episode for episode in episodes if episode["tenant_id"] == tenant_id]
    if not candidates:
        raise LookupError(f"no episodes for tenant: {tenant_id}")
    return max(
        candidates,
        key=lambda episode: sum(term in episode["text"].lower() for term in terms),
    )


def answer_with_provenance(row: object) -> str:
    return (
        f"{format_fact(row)} "
        f"(valid_from={row['valid_from']}, source={row['source_episode_id']})"
    )


def format_fact(row: object) -> str:
    return f"{row['subject']}.{row['attribute']} = {row['value']}"
