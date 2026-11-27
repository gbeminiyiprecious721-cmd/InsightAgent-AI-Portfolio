"""HTTP client for the local Ollama API (non-streaming), verified against Ollama 0.40.17.

Endpoints used: GET /api/version, GET /api/tags, GET /api/ps and POST /api/chat.
The client sends nothing but the request it is given, keeps no conversation files,
ignores proxy environment variables, refuses redirects and caps response size.
"""

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import requests
from urllib3.exceptions import MaxRetryError, NewConnectionError, ReadTimeoutError

from src.llm.config import (
    APPROVED_MODELS,
    MAX_RESPONSE_BYTES,
    MAX_SCHEMA_BYTES,
    LLMSettings,
)
from src.llm.errors import (
    LLMRequestError,
    LLMResponseError,
    LLMTimeout,
    LLMUnavailable,
    ModelNotAvailable,
)
from src.llm.messages import (
    ChatMessage,
    ChatResponse,
    GenerationSettings,
    parse_chat_response,
    validate_conversation,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelInfo:
    name: str
    digest: str | None
    parameter_size: str | None
    quantization: str | None
    context_length: int | None
    capabilities: frozenset[str]


@dataclass(frozen=True)
class LoadedModel:
    name: str
    size_bytes: int | None
    gpu_bytes: int | None
    context_length: int | None
    expires_at: str | None


class _LocalSession(requests.Session):
    def get_redirect_target(self, resp: requests.Response) -> None:
        # Requests otherwise consumes the body to prepare the next request,
        # even with allow_redirects=False and before our response-size check.
        return None


def _new_session() -> requests.Session:
    session = _LocalSession()
    # Ignore HTTP(S)_PROXY and similar settings: local requests must stay local.
    session.trust_env = False
    return session


class OllamaClient:
    def __init__(
        self,
        settings: LLMSettings | None = None,
        *,
        session: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.settings = settings or LLMSettings()
        self._session = session if session is not None else _new_session()
        self._sleep = sleep
        self._clock = clock

    # Transport -----------------------------------------------------------

    def _send(self, method: str, path: str, payload: Mapping[str, Any] | None) -> Any:
        """One HTTP exchange; returns the decoded JSON body or raises an LLMError."""
        try:
            response = self._session.request(
                method,
                self.settings.base_url + path,
                json=payload,
                timeout=(self.settings.connect_timeout_s, self.settings.read_timeout_s),
                allow_redirects=False,
                stream=True,
            )
        except requests.Timeout:
            raise LLMTimeout(
                f"The local model service did not answer within "
                f"{self.settings.read_timeout_s:g} s."
            ) from None
        except requests.ConnectionError as error:
            reason = error.args[0] if error.args else None
            if isinstance(reason, MaxRetryError) and isinstance(
                reason.reason, NewConnectionError
            ):
                raise LLMUnavailable(
                    "The local model service is not reachable. Check that Ollama is running."
                ) from None
            raise LLMResponseError(
                "The connection to the model service was lost."
            ) from None
        except requests.RequestException:
            raise LLMResponseError("The local HTTP request failed.") from None
        try:
            status = response.status_code
            if 300 <= status < 400:
                raise LLMResponseError("The local model service returned a redirect.")
            raw = bytearray()
            for chunk in response.iter_content(65_536):
                raw += chunk
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise LLMResponseError("The model service response was too large.")
        except requests.Timeout:
            raise LLMTimeout("The local model service stopped responding.") from None
        except requests.RequestException as error:
            # Requests wraps a timeout during body iteration in ConnectionError.
            if error.args and isinstance(error.args[0], ReadTimeoutError):
                raise LLMTimeout(
                    "The local model service stopped responding."
                ) from None
            raise LLMResponseError(
                "The connection to the model service was lost."
            ) from None
        finally:
            response.close()
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise LLMResponseError(
                f"The model service returned invalid JSON (HTTP {status})."
            ) from None
        if (
            status == 404
            and isinstance(body, dict)
            and "not found" in str(body.get("error"))
        ):
            raise ModelNotAvailable("The requested model is not installed in Ollama.")
        if status != 200:
            # The server's error text is not repeated: it can echo request content.
            raise LLMResponseError(
                f"The model service rejected the request (HTTP {status})."
            )
        return body

    def _call(
        self, method: str, path: str, payload: Mapping[str, Any] | None = None
    ) -> Any:
        """Retry only when the service was unreachable, so no work is duplicated."""
        for attempt in range(self.settings.max_retries + 1):
            try:
                return self._send(method, path, payload)
            except LLMUnavailable:
                if attempt == self.settings.max_retries:
                    raise
                self._sleep(self.settings.retry_backoff_s * (attempt + 1))
        raise AssertionError("unreachable")

    # Discovery -----------------------------------------------------------

    def version(self) -> str:
        body = self._call("GET", "/api/version")
        version = body.get("version") if isinstance(body, dict) else None
        if type(version) is not str or not version:
            raise LLMResponseError("The model service did not report its version.")
        return version

    def list_models(self) -> tuple[ModelInfo, ...]:
        body = self._call("GET", "/api/tags")
        models = body.get("models") if isinstance(body, dict) else None
        if not isinstance(models, list):
            raise LLMResponseError("The model service returned an invalid model list.")
        found = []
        for item in models:
            if not isinstance(item, dict) or type(item.get("name")) is not str:
                raise LLMResponseError(
                    "The model service returned an invalid model entry."
                )
            details = (
                item.get("details") if isinstance(item.get("details"), dict) else {}
            )
            capabilities = item.get("capabilities")
            context = details.get("context_length")
            found.append(
                ModelInfo(
                    item["name"],
                    item.get("digest") if type(item.get("digest")) is str else None,
                    (
                        details.get("parameter_size")
                        if type(details.get("parameter_size")) is str
                        else None
                    ),
                    (
                        details.get("quantization_level")
                        if type(details.get("quantization_level")) is str
                        else None
                    ),
                    context if type(context) is int and context > 0 else None,
                    (
                        frozenset(c for c in capabilities if type(c) is str)
                        if isinstance(capabilities, list)
                        else frozenset()
                    ),
                )
            )
        return tuple(found)

    def loaded_models(self) -> tuple[LoadedModel, ...]:
        body = self._call("GET", "/api/ps")
        models = body.get("models") if isinstance(body, dict) else None
        if not isinstance(models, list):
            raise LLMResponseError(
                "The model service returned an invalid process list."
            )

        def integer(item: dict, key: str) -> int | None:
            value = item.get(key)
            return value if type(value) is int and value >= 0 else None

        return tuple(
            LoadedModel(
                item["name"],
                integer(item, "size"),
                integer(item, "size_vram"),
                integer(item, "context_length"),
                item.get("expires_at") if type(item.get("expires_at")) is str else None,
            )
            for item in models
            if isinstance(item, dict) and type(item.get("name")) is str
        )

    def ensure_ready(self, model: str | None = None) -> ModelInfo:
        """Confirm the model is approved, installed and able to chat."""
        name = model or self.settings.model
        if name not in APPROVED_MODELS:
            raise ModelNotAvailable(
                "The requested model is not approved for this project."
            )
        match = next((m for m in self.list_models() if m.name == name), None)
        if match is None:
            raise ModelNotAvailable("The requested model is not installed in Ollama.")
        # Older Ollama versions omit capabilities; only reject an explicit mismatch.
        if match.capabilities and "completion" not in match.capabilities:
            raise ModelNotAvailable(
                "The requested model does not support chat completion."
            )
        return match

    def unload(self, model: str | None = None) -> None:
        """Release the model's memory now instead of after Ollama's idle timeout."""
        name = model or self.settings.model
        if name not in APPROVED_MODELS:
            raise ModelNotAvailable(
                "The requested model is not approved for this project."
            )
        body = self._call("POST", "/api/generate", {"model": name, "keep_alive": 0})
        if not isinstance(body, dict) or body.get("done_reason") != "unload":
            raise LLMResponseError("The model service did not confirm the unload.")

    # Chat ------------------------------------------------------------------

    def chat(
        self,
        messages: Sequence[ChatMessage],
        generation: GenerationSettings | None = None,
        *,
        model: str | None = None,
        response_format: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        """Send one validated conversation and return the parsed answer."""
        generation = generation or GenerationSettings()
        name = model or self.settings.model
        if name not in APPROVED_MODELS:
            raise ModelNotAvailable(
                "The requested model is not approved for this project."
            )
        validate_conversation(messages)
        payload: dict[str, Any] = {
            "model": name,
            "messages": [m.as_api() for m in messages],
            "stream": False,
            # Always explicit: Qwen3 thinks by default when the field is omitted.
            "think": generation.think,
            "options": generation.as_options(),
        }
        if response_format is not None:
            if not isinstance(response_format, Mapping):
                raise LLMRequestError("response_format must be a JSON Schema object.")
            schema = dict(response_format)
            try:
                size = len(json.dumps(schema, allow_nan=False))
            except (TypeError, ValueError, RecursionError):
                raise LLMRequestError(
                    "The response schema must be JSON serialisable."
                ) from None
            if size > MAX_SCHEMA_BYTES:
                raise LLMRequestError(
                    f"The response schema exceeds {MAX_SCHEMA_BYTES:,} bytes."
                )
            payload["format"] = schema
        start = self._clock()
        body = self._call("POST", "/api/chat", payload)
        result = parse_chat_response(body, round(self._clock() - start, 3))
        if result.model != name:
            raise LLMResponseError(
                "The response did not come from the requested model."
            )
        # Metadata only: prompts, answers and reasoning are never logged.
        logger.info(
            "llm chat model=%s messages=%d input_chars=%d output_tokens=%s "
            "load_s=%s total_s=%s wall_s=%.2f done=%s",
            name,
            len(messages),
            sum(len(m.content) for m in messages),
            result.usage.output_tokens,
            result.usage.load_s,
            result.usage.total_s,
            result.wall_s,
            result.done_reason,
        )
        return result
