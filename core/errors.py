"""Typed exceptions. Callers catch these, never vendor (OpenAI, Qdrant, PyMuPDF) exceptions."""


class CopilotError(Exception):
    """Base class for every error this application raises on purpose."""


class ConfigurationError(CopilotError):
    """Required configuration is missing or invalid (for example, no OPENAI_API_KEY)."""


class IngestionError(CopilotError):
    """A filing could not be read or has no usable text."""


class RetrievalError(CopilotError):
    """Retrieval (dense, keyword, fusion or reranking) failed."""


class LLMError(CopilotError):
    """The LLM call failed after retries, or returned unusable output."""


class EmptyResponseError(LLMError):
    """The model returned no parseable output (for example, a refusal)."""


class BudgetExceededError(CopilotError):
    """A token or cost budget would be exceeded."""


class DocumentTooLargeError(BudgetExceededError):
    """The document's estimated token count exceeds MAX_DOC_TOKENS (long-context baseline)."""

    def __init__(self, estimated_tokens: int, max_tokens: int) -> None:
        self.estimated_tokens = estimated_tokens
        self.max_tokens = max_tokens
        super().__init__(
            f"Document is about {estimated_tokens:,} tokens, over the budget of "
            f"{max_tokens:,} (MAX_DOC_TOKENS). Use a shorter filing or raise the budget."
        )
