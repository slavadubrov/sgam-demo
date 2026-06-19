from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Mapping, cast

from sgam_demo.models import Episode, MemoryFact, MemoryType

DEFAULT_MODEL = "deepseek/deepseek-v4-flash"

CompletionFn = Callable[..., Any]


@dataclass(frozen=True)
class LLMConfig:
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    api_base: str | None = None
    max_tokens: int = 1000
    timeout_seconds: float = 30.0
    temperature: float = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMConfig:
        values = os.environ if env is None else env
        return cls(
            model=values.get("SGAM_LLM_MODEL", DEFAULT_MODEL),
            api_key=_resolve_api_key(values),
            api_base=(
                values.get("SGAM_LLM_API_BASE") or values.get("SGAM_LLM_BASE_URL")
            ),
            max_tokens=int(values.get("SGAM_LLM_MAX_TOKENS", "1000")),
            timeout_seconds=float(values.get("SGAM_LLM_TIMEOUT_SECONDS", "30")),
            temperature=float(values.get("SGAM_LLM_TEMPERATURE", "0")),
        )


class LLMExtractor:
    def __init__(
        self,
        config: LLMConfig,
        completion_fn: CompletionFn | None = None,
    ) -> None:
        self.config = config
        self.completion_fn = completion_fn or _load_litellm_completion()

    def extract(self, episode: Episode) -> list[MemoryFact]:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "episode_id": episode.episode_id,
                            "tenant_id": episode.tenant_id,
                            "observed_at": episode.observed_at,
                            "text": episode.text,
                        },
                        sort_keys=True,
                    ),
                },
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "timeout": self.config.timeout_seconds,
            "stream": False,
        }
        if self.config.api_key:
            kwargs["api_key"] = self.config.api_key
        if self.config.api_base:
            kwargs["api_base"] = self.config.api_base

        try:
            response = self.completion_fn(**kwargs)
        except Exception as exc:
            raise RuntimeError(f"LiteLLM extraction request failed: {exc}") from exc

        content = _response_content(response)
        decoded = json.loads(content)
        return _facts_from_json(decoded, episode)


def _load_litellm_completion() -> CompletionFn:
    try:
        from litellm import completion
    except ImportError as exc:
        raise RuntimeError(
            "LLM extraction requires the optional LiteLLM dependency. "
            "Run: uv run --extra llm demo.py --extractor llm"
        ) from exc
    return completion


def _resolve_api_key(env: Mapping[str, str]) -> str | None:
    key_env_name = env.get("SGAM_LLM_API_KEY_ENV")
    if key_env_name and env.get(key_env_name):
        return env[key_env_name]
    return env.get("SGAM_LLM_API_KEY")


def _response_content(response: Any) -> str:
    if isinstance(response, dict):
        return str(response["choices"][0]["message"]["content"])
    return str(response.choices[0].message.content)


def _facts_from_json(payload: dict[str, Any], episode: Episode) -> list[MemoryFact]:
    raw_facts = payload.get("facts", [])
    if not isinstance(raw_facts, list):
        raise ValueError("LLM response must contain a JSON list at key 'facts'")

    facts: list[MemoryFact] = []
    for item in raw_facts:
        if not isinstance(item, dict):
            raise ValueError("each LLM fact must be a JSON object")
        facts.append(
            MemoryFact(
                tenant_id=str(item.get("tenant_id") or episode.tenant_id),
                subject=str(item.get("subject") or ""),
                attribute=str(item.get("attribute") or ""),
                value=str(item.get("value") or ""),
                memory_type=cast(MemoryType, str(item.get("memory_type") or "")),
                valid_from=str(item.get("valid_from") or episode.observed_at),
                source_episode_id=str(
                    item.get("source_episode_id") or episode.episode_id
                ),
                confidence=float(item.get("confidence", 1.0)),
                schema_version=int(item.get("schema_version", 1)),
            )
        )
    return facts


SYSTEM_PROMPT = """
You extract durable agent-memory facts from one episode.

Return strict json with this shape:
{
  "facts": [
    {
      "tenant_id": "same tenant_id as the input episode unless explicitly different",
      "subject": "lowercase entity or project id",
      "attribute": "snake_case attribute name",
      "value": "string value",
      "memory_type": "preference | task_state | project_decision",
      "valid_from": "same observed_at as the input episode unless explicitly different",
      "source_episode_id": "same episode_id as the input episode",
      "confidence": 0.0,
      "schema_version": 1
    }
  ]
}

Extract only durable memory useful across future turns. Do not invent facts.
For preferences, use memory_type preference. For deadlines or mutable task
state, use task_state. For durable project choices, use project_decision.
If the source text states an invalid confidence such as 1.4, preserve that
number exactly so downstream schema validation can reject it.
If there are no durable facts, return {"facts": []}.
""".strip()
