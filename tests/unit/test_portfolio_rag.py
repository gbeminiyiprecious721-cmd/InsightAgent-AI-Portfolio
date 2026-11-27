"""Isolated retrieval, citation and abstention with synthetic model responses."""

import json

import numpy as np

from src.llm.messages import parse_chat_response
from src.rag.contract import Outcome, ask
from src.rag.embeddings import DIMENSIONS, MODEL, EmbeddingBatch, ModelIdentity
from src.rag.ingest import DEFAULT_POLICY, prepare_release
from src.rag.retrieval import build_index, check_index


class SyntheticEncoder:
    def identity(self):
        return ModelIdentity(MODEL, "a" * 64)

    def embed(self, texts, purpose):
        vectors = np.zeros((len(texts), DIMENSIONS))
        vectors[:, 0] = 1
        return EmbeddingBatch(vectors)


class SyntheticModel:
    def chat(self, messages, generation, *, response_format=None, model=None):
        quote = "strictly positive recorded mileage"
        content = {
            "status": "answered",
            "claims": [
                {
                    "text": "Distance needs strictly positive mileage.",
                    "source": "E1",
                    "quote": quote,
                }
            ],
            "evidence": [{"source": "E1", "quote": quote}],
            "unknowns": [],
        }
        return parse_chat_response(
            {
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
                "done_reason": "stop",
            },
            1.0,
        )


def test_synthetic_retrieval_citations_and_abstention(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "demo.md").write_text(
        "# Synthetic eligibility guide\n\n"
        "Distance metrics require finite, strictly positive recorded mileage.\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "sources.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sources": [{"path": "docs/demo.md", "reason": "Synthetic fixture"}],
            }
        ),
        encoding="utf-8",
    )
    release = prepare_release(tmp_path, manifest, DEFAULT_POLICY)
    corpus = tmp_path / "corpus"
    bundle = corpus / "releases" / release.corpus_id
    bundle.mkdir(parents=True)
    # Seed a test-only bundle. The production publication API retains its review gate.
    for name, data in release.files.items():
        (bundle / name).write_bytes(data)
    (corpus / "CURRENT").write_text(release.corpus_id + "\n", encoding="ascii")
    index = tmp_path / "retrieval" / "index.json"
    index.parent.mkdir()
    encoder = SyntheticEncoder()
    build_index(corpus, index, encoder)
    check_index(corpus, index, encoder)

    def query(question):
        return ask(
            question,
            encoder=encoder,
            llm=SyntheticModel(),
            corpus_dir=corpus,
            index_path=index,
        )

    answer = query("Are zero-mileage distances eligible?")
    assert answer.outcome is Outcome.ANSWERED, answer.reason
    (citation,) = answer.citations
    assert citation.document == "docs/demo.md"
    assert citation.quote == "strictly positive recorded mileage"
    declined = query("How many Uber trips were there in January 2025?")
    assert declined.outcome is Outcome.INSUFFICIENT_EVIDENCE
    assert not declined.citations


def test_dashboard_only_mode_does_not_start_model_clients(monkeypatch):
    from app.frontend.app_pages import ask_ai_service

    def unexpected(*args, **kwargs):
        raise AssertionError("The synthetic dashboard must never start a model client")

    monkeypatch.setenv("INSIGHTAGENT_PORTFOLIO_DASHBOARD_ONLY", "1")
    monkeypatch.setattr(ask_ai_service, "EmbeddingClient", unexpected)
    monkeypatch.setattr(ask_ai_service, "OllamaClient", unexpected)
    assert (
        ask_ai_service.ask_question("Are zero-mileage distances eligible?").outcome
        is Outcome.DEPENDENCY_UNAVAILABLE
    )
