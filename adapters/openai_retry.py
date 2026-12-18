"""Retry policy shared by the OpenAI adapters: only 429, 5xx and timeouts are retried, with
exponential backoff and jitter. 4xx errors fail fast. The SDK's own retries are turned off in
the container so the two layers do not stack."""

import structlog
from openai import APITimeoutError, InternalServerError, RateLimitError
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

log = structlog.get_logger(__name__)

RETRYABLE_ERRORS = (RateLimitError, InternalServerError, APITimeoutError)


def openai_retrying(max_attempts: int, event: str) -> Retrying:
    """A tenacity Retrying that logs `event` (e.g. "llm_retry") before each backoff sleep."""

    def log_retry(state: RetryCallState) -> None:
        exc = state.outcome.exception() if state.outcome else None
        log.warning(
            event,
            attempt=state.attempt_number,
            error=type(exc).__name__ if exc else None,
            sleep_s=round(state.next_action.sleep, 2) if state.next_action else None,
        )

    return Retrying(
        retry=retry_if_exception_type(RETRYABLE_ERRORS),
        wait=wait_random_exponential(multiplier=1, max=30),
        stop=stop_after_attempt(max_attempts),
        before_sleep=log_retry,
        reraise=True,
    )
