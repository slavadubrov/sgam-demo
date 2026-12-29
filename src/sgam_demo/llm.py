"""Find candidate facts with a model through LiteLLM. One call for each message."""

import json
import os
from collections.abc import Callable
from typing import Any

from sgam_demo.extraction import BadAnswer, Extractor
from sgam_demo.models import ATTRIBUTES, Episode

DEFAULT_MODEL = "deepseek/deepseek-flash"

# The examples must not contain names or values of sample_episodes.json. Otherwise the model could
# copy the right answers from the prompt, and --eval would test nothing.
PROMPT = """
You read one message and return the facts in it that will still matter in later conversations.

Return JSON with this shape:
{{"facts": [{{"subject": "...", "attribute": "...", "value": "...", "valid_from": null, "confidence": 0.9}}]}}

subject: the person or project that the fact is about. A person is the first name in lower case,
a project is its name in snake_case.
attribute: one of these names, and no other:
{attributes}
valid_from: the start as an ISO time with a zone, only if the text states one. Otherwise null.
confidence: a number from 0 to 1. If the text itself states a confidence score, copy it unchanged.

Examples:
"Priya likes answers as bullet points." -> subject "priya", attribute "answer_style", value "bullet points"
"The warehouse sync project will use DuckDB on laptops." -> subject "warehouse_sync", attribute "local_store", value "DuckDB"
"Thanks, see you on Monday!" -> {{"facts": []}}
""".strip().format(
    attributes="\n".join(f"- {name}: {a.description}" for name, a in ATTRIBUTES.items())
)


def llm_extractor(completion: Callable[..., Any] | None = None) -> Extractor:
    """Return an extractor that asks the model in SGAM_LLM_MODEL."""
    model = os.environ.get("SGAM_LLM_MODEL", DEFAULT_MODEL)
    api_base = os.environ.get("SGAM_LLM_API_BASE")
    completion = completion or _litellm_completion(model, api_base)

    def extract(episode: Episode) -> list[Any]:
        # The model does not get the tenant or the message ID, because it must not choose them.
        message = {"sent_at": episode.observed_at, "text": episode.text}
        try:
            response = completion(
                model=model,
                messages=[
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": json.dumps(message)},
                ],
                response_format={"type": "json_object"},
                max_tokens=4000,  # Some models use a part of it to think.
                temperature=0,
                drop_params=True,  # Some models do not accept a temperature.
                timeout=60,
                api_base=api_base,
            )
        except Exception as error:  # LiteLLM has a different class for each kind of failure.
            raise RuntimeError(f"{model} did not answer: {error}") from error
        return _facts(response.choices[0].message.content or "")

    return extract


def _facts(answer: str) -> list[Any]:
    try:
        facts = json.loads(answer)["facts"]
    except (ValueError, KeyError, TypeError):
        raise BadAnswer("the answer is not a JSON object with facts", answer) from None
    if not isinstance(facts, list) or not all(isinstance(fact, dict) for fact in facts):
        raise BadAnswer("facts is not a list of objects", answer)
    return facts


def _litellm_completion(model: str, api_base: str | None) -> Callable[..., Any]:
    try:
        import litellm
    except ImportError:
        raise RuntimeError("LiteLLM is not installed. Use `make demo-llm`.") from None
    litellm.suppress_debug_info = True
    # Without this check LiteLLM would send the message to the provider without a key.
    keys = [k for k in litellm.validate_environment(model)["missing_keys"] if "KEY" in k]
    if keys and not api_base:
        raise RuntimeError(f"Set {' or '.join(keys)} in .env to use {model}.")
    return litellm.completion
