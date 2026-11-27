"""Check the local Ollama service and approved model without sending any prompt.

Run: .venv/bin/python -m src.llm.diagnostics
The report contains versions, model metadata and memory use. It never contains
prompts, answers or credentials.
"""

import json
from dataclasses import asdict
from typing import Any

from src.llm.client import OllamaClient
from src.llm.config import APPROVED_MODELS, LLMSettings
from src.llm.errors import LLMError


def diagnose(client: OllamaClient) -> dict[str, Any]:
    report: dict[str, Any] = {
        "endpoint": client.settings.base_url,
        "configured_model": client.settings.model,
        "approved_models": sorted(APPROVED_MODELS),
        "service": "unavailable",
    }
    try:
        report["ollama_version"] = client.version()
        report["service"] = "reachable"
        info = client.ensure_ready()
        report["model"] = {**asdict(info), "capabilities": sorted(info.capabilities)}
        report["model_ready"] = True
        report["loaded_models"] = [asdict(m) for m in client.loaded_models()]
    except LLMError as error:
        report["model_ready"] = False
        report["problem"] = str(error)
    return report


def main() -> None:
    try:
        client = OllamaClient(LLMSettings.from_environment())
    except LLMError as error:
        raise SystemExit(f"Configuration problem: {error}") from None
    report = diagnose(client)
    print(json.dumps(report, indent=2))
    if not report.get("model_ready"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
