"""Schema-constrained output with independent validation (synthetic demonstration).

Ollama 0.40.17 accepts a JSON Schema in the chat ``format`` field and constrains
decoding to it. The result is still checked here: a schema request is a hint to the
model, not proof of a correct answer. Labels from this demo are never written to
the database or used to build SQL.
"""

import json
from dataclasses import dataclass
from typing import Any

from src.llm.client import OllamaClient
from src.llm.errors import LLMResponseError
from src.llm.messages import ChatMessage, GenerationSettings

ISSUES = (
    "missing_value",
    "negative_value",
    "timestamp_order",
    "non_positive_distance",
    "none",
)
FIELDS = (
    "passenger_count",
    "fare_amount",
    "trip_distance",
    "pickup_time",
    "dropoff_time",
    "none",
)
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "issue": {"type": "string", "enum": list(ISSUES)},
        "field": {"type": "string", "enum": list(FIELDS)},
        "explanation": {"type": "string"},
    },
    "required": ["issue", "field", "explanation"],
    "additionalProperties": False,
}
SYSTEM = (
    "You label short notes about taxi trip records. Choose the single issue the note "
    "describes and the field it concerns. Use 'none' when the note describes no data "
    "problem. Keep the explanation to one sentence. Reply only with JSON."
)
MAX_EXPLANATION = 300


class StructuredOutputError(LLMResponseError):
    """The model's JSON did not match the expected structure."""


@dataclass(frozen=True)
class QualityNoteLabel:
    issue: str
    field: str
    explanation: str


def parse_quality_label(text: str) -> QualityNoteLabel:
    """Validate the model's JSON independently of the schema it was given."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        raise StructuredOutputError("The model did not return valid JSON.") from None
    if not isinstance(data, dict):
        raise StructuredOutputError("The model returned JSON that is not an object.")
    expected = {"issue", "field", "explanation"}
    if set(data) != expected:
        raise StructuredOutputError("The JSON has missing or unexpected fields.")
    if data["issue"] not in ISSUES:
        raise StructuredOutputError("The issue is not one of the allowed labels.")
    if data["field"] not in FIELDS:
        raise StructuredOutputError("The field is not one of the allowed names.")
    explanation = data["explanation"]
    if (
        type(explanation) is not str
        or not explanation.strip()
        or len(explanation) > MAX_EXPLANATION
    ):
        raise StructuredOutputError(
            "The explanation must be a short, non-empty sentence."
        )
    return QualityNoteLabel(data["issue"], data["field"], explanation.strip())


def classify_quality_note(client: OllamaClient, note: str) -> QualityNoteLabel:
    """Ask the local model to label one synthetic note, then validate the result."""
    response = client.chat(
        (ChatMessage("system", SYSTEM), ChatMessage("user", note)),
        GenerationSettings(temperature=0.0, max_output_tokens=200, think=False),
        response_format=SCHEMA,
    )
    return parse_quality_label(response.text)
