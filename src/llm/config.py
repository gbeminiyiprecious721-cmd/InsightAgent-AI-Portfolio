"""Settings for the local Ollama connection, validated before any request is made.

Only a loopback endpoint is accepted, so prompts can never be sent to another host.
There is deliberately no option to allow a remote or hosted endpoint: using one would
need a separate, reviewed design decision.
"""

import ipaddress
import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from src.llm.errors import LLMError

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"
# Models approved for this project. Adding one is a reviewed change, not a setting.
APPROVED_MODELS = frozenset({"qwen3:8b"})

# Limits sized for qwen3:8b (40,960-token context) on a 64 GB M1 Max. Characters are
# a deliberately conservative proxy for tokens (roughly 3-4 characters per token).
# Raised from 8,000 in Stage 5.4 so a wider RAG context variant fits; still far
# below qwen3:8b's 40,960-token window. Total input stays capped below.
MAX_MESSAGE_CHARS = 12_000
MAX_INPUT_CHARS = 24_000
MAX_MESSAGES = 40
MAX_OUTPUT_TOKENS = 4_096
MAX_RESPONSE_BYTES = 2_000_000
MAX_SCHEMA_BYTES = 24_000


class LLMConfigError(LLMError, ValueError):
    """Invalid local LLM settings. The message never includes secret values."""


@dataclass(frozen=True)
class LLMSettings:
    base_url: str = DEFAULT_URL
    model: str = DEFAULT_MODEL
    connect_timeout_s: float = 3.0
    # Covers a cold model load (about 5 s measured) plus generation.
    read_timeout_s: float = 120.0
    # Retries apply only when the service cannot be reached, never after a timeout.
    max_retries: int = 1
    retry_backoff_s: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", validate_local_url(self.base_url))
        if type(self.model) is not str or self.model not in APPROVED_MODELS:
            raise LLMConfigError(
                "The configured model is not approved for this project."
            )
        for name, value, high in (
            ("connect_timeout_s", self.connect_timeout_s, 30.0),
            ("read_timeout_s", self.read_timeout_s, 600.0),
            ("retry_backoff_s", self.retry_backoff_s, 10.0),
        ):
            if type(value) not in (int, float) or not 0 < value <= high:
                raise LLMConfigError(f"{name} must be a number in (0, {high}].")
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 3:
            raise LLMConfigError("max_retries must be an integer from 0 to 3.")

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "LLMSettings":
        """Read INSIGHTAGENT_OLLAMA_URL and INSIGHTAGENT_LLM_MODEL.

        OLLAMA_HOST is deliberately ignored so a shell setting for other tools cannot
        silently redirect this project's prompts.
        """
        env = os.environ if environment is None else environment
        options = {}
        if "INSIGHTAGENT_OLLAMA_URL" in env:
            options["base_url"] = env["INSIGHTAGENT_OLLAMA_URL"]
        if "INSIGHTAGENT_LLM_MODEL" in env:
            options["model"] = env["INSIGHTAGENT_LLM_MODEL"]
        if "INSIGHTAGENT_LLM_TIMEOUT_S" in env:
            try:
                options["read_timeout_s"] = float(env["INSIGHTAGENT_LLM_TIMEOUT_S"])
            except ValueError:
                raise LLMConfigError(
                    "INSIGHTAGENT_LLM_TIMEOUT_S must be a number."
                ) from None
        return cls(**options)


def validate_local_url(url: object) -> str:
    """Accept only http://<loopback>[:port] with no path, credentials or query."""
    if type(url) is not str or not url.isprintable() or len(url) > 200:
        raise LLMConfigError("The Ollama URL must be a short printable string.")
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        raise LLMConfigError("The Ollama URL is not a valid URL.") from None
    if parts.scheme != "http":
        raise LLMConfigError("The Ollama URL must use http on the local machine.")
    if parts.username or parts.password:
        raise LLMConfigError("The Ollama URL must not contain credentials.")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise LLMConfigError("The Ollama URL must not contain a path or query.")
    host = (parts.hostname or "").lower()
    # Use a literal address so host resolver settings cannot reroute localhost.
    if host == "localhost":
        host = "127.0.0.1"
    try:
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError
    except ValueError:
        raise LLMConfigError(
            "Only a loopback Ollama endpoint (127.0.0.1, ::1 or localhost) is allowed."
        ) from None
    netloc = f"[{host}]" if ":" in host else host
    return f"http://{netloc}:{port or 11434}"
