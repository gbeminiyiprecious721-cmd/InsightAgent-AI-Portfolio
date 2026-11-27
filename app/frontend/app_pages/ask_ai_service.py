"""Connect the dashboard to the existing local RAG result contract."""

import os

from src.llm.client import OllamaClient
from src.llm.config import LLMConfigError, LLMSettings
from src.rag.contract import AskResult, Outcome, ask
from src.rag.embeddings import EmbeddingClient, EmbeddingError, EmbeddingSettings


def ask_question(question: str) -> AskResult:
    """Use the configured local clients and the registered answering defaults."""
    if os.environ.get("INSIGHTAGENT_PORTFOLIO_DASHBOARD_ONLY") == "1":
        return AskResult(
            Outcome.DEPENDENCY_UNAVAILABLE,
            "Live inference is disabled in the synthetic dashboard demo.",
        )
    try:
        encoder = EmbeddingClient(EmbeddingSettings.from_environment())
        llm = OllamaClient(LLMSettings.from_environment())
    except (LLMConfigError, EmbeddingError):
        return AskResult(
            Outcome.DEPENDENCY_UNAVAILABLE,
            "The local AI configuration is unavailable. Check the development setup.",
        )
    return ask(question, encoder=encoder, llm=llm)
