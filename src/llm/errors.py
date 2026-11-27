"""Errors raised by the local LLM integration.

Messages are written for display and logs: they never include prompts, answers,
server error bodies or connection secrets.
"""


class LLMError(RuntimeError):
    """Base class for every local LLM failure."""


class LLMRequestError(LLMError, ValueError):
    """The request is invalid and was not sent."""


class LLMUnavailable(LLMError):
    """The local Ollama service could not be reached."""


class LLMTimeout(LLMError):
    """The service did not answer within the configured time."""


class ModelNotAvailable(LLMError):
    """The model is not approved, not installed or cannot chat."""


class LLMResponseError(LLMError):
    """The service answered, but not with a usable response."""


class OutputLimitReached(LLMResponseError):
    """The output budget ended before any answer text was produced."""
