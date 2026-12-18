"""Versioned prompts from `prompts/<name>_<version>.md`, and the `<context>` block they read.

Prompt-injection defense: filing text is untrusted. It reaches the model only inside
`<context>`, one `<chunk>` element per excerpt, and every system prompt says to treat that
block as data, not instructions. Text inside it that would open or close a `<context>` or
`<chunk>` tag is neutralised (`<` becomes `&lt;`), so an excerpt cannot end the data block
early and put text outside it. Nothing else in the chunk text is changed, so quotes the model
copies from it still verify against the stored chunk.

The system prompt goes in `instructions` and does not change between calls, so OpenAI's prompt
caching can reuse it. Only the user message (context plus request) varies.
"""

import hashlib
import html
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from core.domain import Chunk
from core.errors import ConfigurationError

_TAG = re.compile(r"<(?=\s*/?\s*(?:context|chunk)\b)", re.IGNORECASE)


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str

    @property
    def id(self) -> str:
        """e.g. "answer_v1": logged with each call."""
        return f"{self.name}_{self.version}"

    @property
    def fingerprint(self) -> str:
        """The id plus a hash of the text, e.g. "answer_v1@3f2a9c01b7d4": part of result-cache
        keys, so editing a prompt file in place also invalidates its cached results."""
        return f"{self.id}@{hashlib.sha256(self.text.encode()).hexdigest()[:12]}"


class PromptLibrary:
    """Prompts by name. Each uses `version` unless `overrides` pins it to another, so one prompt
    can move to a new version while the others keep theirs."""

    def __init__(
        self, directory: Path, version: str, overrides: Mapping[str, str] | None = None
    ) -> None:
        self.directory = directory
        self.version = version
        self.overrides = dict(overrides or {})

    def version_of(self, name: str) -> str:
        return self.overrides.get(name, self.version)

    def get(self, name: str) -> Prompt:
        return _load(self.directory, name, self.version_of(name))


@cache
def _load(directory: Path, name: str, version: str) -> Prompt:
    path = directory / f"{name}_{version}.md"
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigurationError(f"Prompt file {path} could not be read: {exc}") from exc
    if not text:
        raise ConfigurationError(f"Prompt file {path} is empty")
    return Prompt(name=name, version=version, text=text)


def neutralize(text: str) -> str:
    """Escape anything that would open or close a <context> or <chunk> tag."""
    return _TAG.sub("&lt;", text)


def _attr(value: object) -> str:
    return html.escape(str(value), quote=True)


def render_chunk(chunk: Chunk) -> str:
    if not chunk.paginated:
        pages = "none"  # HTML filing: cited by Item; the verifier ignores the page
    elif chunk.page_start == chunk.page_end:
        pages = str(chunk.page_start)
    else:
        pages = f"{chunk.page_start}-{chunk.page_end}"
    attrs = (
        f'chunk_id="{_attr(chunk.chunk_id)}" ticker="{_attr(chunk.ticker)}" '
        f'company="{_attr(chunk.company)}" form="{_attr(chunk.form)}" '
        f'fiscal_year="{chunk.fiscal_year}" item="{_attr(chunk.item)}" pages="{pages}"'
    )
    return f"<chunk {attrs}>\n{neutralize(chunk.text)}\n</chunk>"


def render_context(chunks: Sequence[Chunk]) -> str:
    """Excerpts wrapped in <context>. An empty context is still rendered, so the model can say
    the information is not there."""
    body = "\n".join(render_chunk(c) for c in chunks)
    return f"<context>\n{body}\n</context>" if body else "<context>\n</context>"


def user_message_parts(context: str, request: str) -> tuple[str, str]:
    """`user_message` as (context part, request part), for callers that send the context as a
    cacheable prefix (`LLMClient.parse(prefix=...)`)."""
    return f"{context}\n\n", neutralize(request)


def user_message(context: str, request: str) -> str:
    """The context block first, then the request (the question or the task)."""
    return "".join(user_message_parts(context, request))
