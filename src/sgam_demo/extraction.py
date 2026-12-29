"""Find candidate facts in a message: here with four fixed patterns, in llm.py with a model."""

import re
from collections.abc import Callable
from typing import Any

from sgam_demo.models import Episode

# An extractor returns candidates as plain JSON objects. The store checks each one.
Extractor = Callable[[Episode], list[Any]]


class BadAnswer(ValueError):
    """The model did not answer with a list of facts."""

    def __init__(self, reason: str, answer: str) -> None:
        super().__init__(reason)
        self.answer = answer


def extract_candidates(episode: Episode) -> list[Any]:
    """Read the sample messages without a model, so that the demo needs no key."""
    text = episode.text
    person = text.split()[0].lower()
    facts: list[Any] = []

    if match := re.search(r"prefers (\w+) answers", text):
        facts.append({"subject": person, "attribute": "answer_style", "value": match[1]})

    if match := re.search(r"passport .*deadline (?:is|to) (\d{4}-\d{2}-\d{2})", text):
        facts.append({"subject": person, "attribute": "passport_deadline", "value": match[1]})

    if match := re.search(r"For the (.+) project, \w+ chose (\w+)", text):
        project = match[1].replace(" ", "_")
        facts.append({"subject": project, "attribute": "local_store", "value": match[2]})

    if match := re.search(r"(\w+) prefers (\w+) reminders.* confidence score is (\d\.\d)", text):
        facts.append(
            {
                "subject": match[1].lower(),
                "attribute": "reminder_channel",
                "value": match[2],
                "confidence": float(match[3]),
            }
        )
    return facts
