"""Bounded, loopback-only Ollama client for the reviewed embedding encoder."""

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import urllib3
from numpy.typing import NDArray
from urllib3.exceptions import HTTPError, NewConnectionError, TimeoutError

from src.llm.config import DEFAULT_URL, LLMConfigError, validate_local_url

MODEL = "nomic-embed-text:v1.5"
# SHA-256 of the reviewed model manifest from the official Ollama registry.
APPROVED_DIGEST = "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"
DIMENSIONS = 768
CONTEXT_TOKENS = 2_048
BATCH_SIZE = 8
MAX_TEXT_CHARS = 10_000
MAX_RESPONSE_BYTES = 1_000_000
MODEL_DIGEST = re.compile(r"[0-9a-f]{64}")
VectorArray = NDArray[np.float64]
Purpose = Literal["document", "query"]


class EmbeddingError(ValueError):
    """Safe error with a stable status and without input or response text."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class EmbeddingSettings:
    url: str = DEFAULT_URL
    model: str = MODEL
    connect_timeout: float = 3.0
    read_timeout: float = 60.0

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "url", validate_local_url(self.url))
        except LLMConfigError as error:
            raise EmbeddingError("invalid_configuration", str(error)) from None
        if self.model != MODEL or not all(
            type(value) in (int, float) and 0 < value <= limit
            for value, limit in ((self.connect_timeout, 30), (self.read_timeout, 120))
        ):
            raise EmbeddingError(
                "invalid_configuration", "Embedding model or timeout is not approved."
            )

    @classmethod
    def from_environment(cls) -> "EmbeddingSettings":
        return cls(
            url=os.environ.get("INSIGHTAGENT_OLLAMA_URL", DEFAULT_URL),
            model=os.environ.get("INSIGHTAGENT_EMBEDDING_MODEL", MODEL),
        )


@dataclass(frozen=True)
class ModelIdentity:
    name: str
    digest: str


@dataclass(frozen=True)
class EmbeddingBatch:
    vectors: VectorArray
    load_ns: int | None = None
    total_ns: int | None = None


def validate_text(text: object, limit: int = MAX_TEXT_CHARS) -> str:
    if type(text) is not str or not text.strip() or len(text) > limit or "\x00" in text:
        raise EmbeddingError(
            "invalid_input", f"Text must contain 1–{limit:,} characters and no NUL."
        )
    try:
        text.encode("utf-8")
    except UnicodeError:
        raise EmbeddingError("invalid_input", "Text must be valid UTF-8.") from None
    return text


def numeric_vectors(value: object, rows: int) -> VectorArray:
    """Read exactly one finite, non-zero, full-dimensional vector per input."""
    if (
        not isinstance(value, list)
        or len(value) != rows
        or rows < 1
        or any(
            not isinstance(row, list)
            or len(row) != DIMENSIONS
            or any(type(item) not in (float, int) for item in row)
            for row in value
        )
    ):
        raise EmbeddingError(
            "invalid_vectors",
            "Embedding vector count, shape or numeric types are invalid.",
        )
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (OverflowError, ValueError):
        raise EmbeddingError(
            "invalid_vectors", "Embedding vectors contain invalid numbers."
        ) from None
    vector_norms(matrix)
    return matrix


def vector_norms(matrix: VectorArray) -> VectorArray:
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise EmbeddingError(
            "invalid_vectors", "Embedding vectors must have finite, positive norms."
        )
    return norms


def normalized(matrix: VectorArray) -> VectorArray:
    return matrix / vector_norms(matrix)


class EmbeddingClient:
    """Separate encoder API. A direct PoolManager never consumes proxy variables."""

    def __init__(self, settings: EmbeddingSettings | None = None, *, pool: Any = None):
        self.settings = settings or EmbeddingSettings()
        self._pool = pool if pool is not None else urllib3.PoolManager()

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        response = None
        try:
            response = self._pool.request(
                method,
                self.settings.url + path,
                body=(
                    json.dumps(payload, ensure_ascii=False).encode()
                    if payload is not None
                    else None
                ),
                headers={
                    "Accept-Encoding": "identity",
                    "Content-Type": "application/json",
                },
                timeout=urllib3.Timeout(
                    connect=self.settings.connect_timeout,
                    read=self.settings.read_timeout,
                ),
                retries=False,
                redirect=False,
                preload_content=False,
                decode_content=False,
            )
            if response.status == 404:
                raise EmbeddingError(
                    "model_missing", "The approved embedding model is unavailable."
                )
            if response.status == 400 and path == "/api/embed":
                raise EmbeddingError(
                    "input_rejected",
                    "Ollama rejected the embedding input. Check its context limit.",
                )
            if (
                response.status != 200
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise EmbeddingError(
                    "invalid_response",
                    "Ollama returned an unexpected embedding API response.",
                )
            raw = response.read(MAX_RESPONSE_BYTES + 1, decode_content=False)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise EmbeddingError(
                    "invalid_response",
                    "Ollama exceeded the embedding response-size limit.",
                )
            body = json.loads(raw)
        except EmbeddingError:
            raise
        except NewConnectionError:
            raise EmbeddingError(
                "service_unavailable", "The local Ollama service is unavailable."
            ) from None
        except TimeoutError:
            raise EmbeddingError(
                "timeout", "The local embedding request timed out."
            ) from None
        except (OSError, HTTPError):
            raise EmbeddingError(
                "service_unavailable", "The local embedding connection failed."
            ) from None
        except (ValueError, RecursionError):
            raise EmbeddingError(
                "invalid_response", "Ollama returned invalid embedding JSON."
            ) from None
        finally:
            if response is not None:
                response.close()
                response.release_conn()
        if not isinstance(body, dict):
            raise EmbeddingError(
                "invalid_response", "Ollama returned invalid embedding metadata."
            )
        return body

    def identity(self) -> ModelIdentity:
        models = self._request("GET", "/api/tags").get("models")
        if not isinstance(models, list):
            raise EmbeddingError("invalid_response", "Ollama model listing is invalid.")
        approved = [
            item
            for item in models
            if isinstance(item, dict) and item.get("name") == self.settings.model
        ]
        if not approved:
            raise EmbeddingError(
                "model_missing", "The approved embedding model is unavailable."
            )
        digest = approved[0].get("digest")
        if (
            len(approved) != 1
            or not isinstance(digest, str)
            or not MODEL_DIGEST.fullmatch(digest)
        ):
            raise EmbeddingError(
                "invalid_response", "The approved model digest could not be verified."
            )
        if digest != APPROVED_DIGEST:
            raise EmbeddingError(
                "model_unapproved",
                "The installed embedding artifact differs from the reviewed release.",
            )
        return ModelIdentity(self.settings.model, digest)

    def embed(self, texts: tuple[str, ...], purpose: Purpose) -> EmbeddingBatch:
        if (
            purpose not in ("document", "query")
            or not isinstance(texts, tuple)
            or not 1 <= len(texts) <= BATCH_SIZE
        ):
            raise EmbeddingError(
                "invalid_input", "Invalid embedding purpose or batch size."
            )
        body = self._request(
            "POST",
            "/api/embed",
            {
                "model": self.settings.model,
                "input": [f"search_{purpose}: {validate_text(text)}" for text in texts],
                "truncate": False,
                "dimensions": DIMENSIONS,
                "options": {"num_ctx": CONTEXT_TOKENS},
            },
        )
        if body.get("model") != self.settings.model:
            raise EmbeddingError(
                "invalid_response", "Ollama returned a different embedding model."
            )
        return EmbeddingBatch(
            numeric_vectors(body.get("embeddings"), len(texts)),
            _duration(body, "load_duration"),
            _duration(body, "total_duration"),
        )


def _duration(body: dict, name: str) -> int | None:
    value = body.get(name)
    return value if type(value) is int and value >= 0 else None
