"""structlog setup for command-line scripts: human-readable lines on stderr, so stdout carries
only the command's output."""

import logging
import sys

import structlog


def configure_logging(verbose: bool = False) -> None:
    """INFO (including per-stage `trace` events) with `verbose`, otherwise warnings only."""
    level = logging.INFO if verbose else logging.WARNING
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="%H:%M:%S"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )
