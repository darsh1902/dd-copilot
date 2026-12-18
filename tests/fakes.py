"""Deterministic, in-memory implementations of the ports (and of the OpenAI SDK surface the
adapter uses). Unit tests use these instead of mocks; none of them touch the network.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.create_embedding_response import Usage as EmbeddingUsage
from openai.types.responses import ResponseUsage
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails
from pydantic import BaseModel

from core.domain import Chunk, FilingRef, Filters, ReasoningEffort, ScoredChunk
from core.tracing import record_llm_usage

T = TypeVar("T", bound=BaseModel)

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


# --- Test data ----------------------------------------------------------------------------------


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    ticker: str = "TEST",
    company: str = "Test Co.",
    year: int = 2026,
    item: str = "1A",
    pages: tuple[int, int] = (1, 1),
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        ticker=ticker,
        company=company,
        form="10-K",
        fiscal_year=year,
        item=item,
        page_start=pages[0],
        page_end=pages[1],
        text=text,
    )


# --- Port fakes ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMCall:
    system: str
    user: str
    schema: type[BaseModel]
    effort: ReasoningEffort
    prefix: str = ""

    @property
    def message(self) -> str:
        """The whole user message, as the model reads it."""
        return self.prefix + self.user


class FakeLLMClient:
    """`LLMClient` that returns scripted outputs in order and records every call.

    Like the real adapter, it adds each call's usage to the current trace: `tokens`
    (input, output) and `cost_usd` per call, the same for every call.
    """

    def __init__(
        self,
        outputs: Sequence[BaseModel] = (),
        *,
        tokens: tuple[int, int] = (1000, 100),
        cost_usd: float | None = 0.001,
    ) -> None:
        self._outputs = list(outputs)
        self.calls: list[LLMCall] = []
        self.tokens = tokens
        self.cost_usd = cost_usd

    def parse(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        effort: ReasoningEffort,
        prefix: str = "",
    ) -> T:
        self.calls.append(LLMCall(system, user, schema, effort, prefix))
        record_llm_usage(
            input_tokens=self.tokens[0],
            cached_tokens=0,
            output_tokens=self.tokens[1],
            reasoning_tokens=0,
            cost_usd=self.cost_usd,
        )
        if not self._outputs:
            raise AssertionError("FakeLLMClient: no scripted output left")
        output = self._outputs.pop(0)
        if not isinstance(output, schema):
            raise AssertionError(
                f"FakeLLMClient: next output is {type(output).__name__}, "
                f"but the call asked for {schema.__name__}"
            )
        return output


class FakeEmbedder:
    """`Embedder` using feature hashing of words: same text -> same vector, and texts that share
    words get similar vectors, so retrieval tests behave sensibly. Uses sha256, not `hash()`,
    which is salted per process."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in tokenize(text):
            digest = hashlib.sha256(word.encode()).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec


class InMemoryVectorStore:
    """`VectorStore` keyed by chunk_id (so upserts are idempotent), ranked by cosine similarity."""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[Chunk, list[float]]] = {}

    def __len__(self) -> int:
        return len(self._rows)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._rows[chunk.chunk_id] = (chunk, vector)

    def search(self, vector: list[float], k: int, filters: Filters | None) -> list[ScoredChunk]:
        hits = [
            ScoredChunk(chunk=chunk, score=_cosine(vector, stored))
            for chunk, stored in self._rows.values()
            if filters is None or filters.matches(chunk)
        ]
        return _top_k(hits, k)

    def ids(self, filters: Filters) -> set[str]:
        return {cid for cid, (chunk, _) in self._rows.items() if filters.matches(chunk)}

    def delete(self, chunk_ids: set[str]) -> None:
        for cid in chunk_ids:
            self._rows.pop(cid, None)


class FakeKeywordIndex:
    """`KeywordIndex` scoring chunks by how many query words they contain."""

    def __init__(self, chunks: Sequence[Chunk] = ()) -> None:
        self._chunks = {c.chunk_id: c for c in chunks}

    def __len__(self) -> int:
        return len(self._chunks)

    def upsert(self, chunks: list[Chunk]) -> None:
        self._chunks.update((c.chunk_id, c) for c in chunks)

    def ids(self, filters: Filters) -> set[str]:
        return {cid for cid, chunk in self._chunks.items() if filters.matches(chunk)}

    def delete(self, chunk_ids: set[str]) -> None:
        for cid in chunk_ids:
            self._chunks.pop(cid, None)

    def catalog(self) -> list[FilingRef]:
        refs = {
            FilingRef(ticker=c.ticker, company=c.company, form=c.form, fiscal_year=c.fiscal_year)
            for c in self._chunks.values()
        }
        return sorted(refs, key=lambda f: (f.ticker, f.fiscal_year, f.form))

    def search(self, query: str, k: int, filters: Filters | None) -> list[ScoredChunk]:
        terms = set(tokenize(query))
        hits = []
        for chunk in self._chunks.values():
            if filters is not None and not filters.matches(chunk):
                continue
            score = float(len(terms & set(tokenize(chunk.text))))
            if score > 0:
                hits.append(ScoredChunk(chunk=chunk, score=score))
        return _top_k(hits, k)


class IdentityReranker:
    """`Reranker` that keeps the incoming order and truncates to top_n. Records each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []  # (query, candidate ids, top_n)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        self.calls.append((query, [c.chunk.chunk_id for c in candidates], top_n))
        return candidates[:top_n]


class InMemoryResultCache:
    """`ResultCache` backed by a dict."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def put(self, key: str, value: str) -> None:
        self.entries[key] = value


# An invented 10-K primary document in the style of EDGAR inline XBRL: a hidden XBRL header,
# headings split across spans, a table, and non-breaking spaces.
FILING_HTML = """<html><head><title>zeta-20261231</title><style>p {margin:0}</style></head>
<body>
<div style="display:none"><ix:header><ix:hidden>dei:EntityRegistrantName Zeta</ix:hidden>
</ix:header></div>
<div><span>ZETA WIDGETS INC.</span></div>
<div>(Exact name of registrant as specified in its charter)</div>
<div><span style="font-weight:bold">Item&#160;1.</span><span> Business</span></div>
<p>Zeta Widgets designs and sells industrial widgets to factories and distributors.</p>
<div><span style="font-weight:bold">Item&#160;1A.</span><span> Risk Factors</span></div>
<p>We depend on a single supplier of widget parts, and a disruption at that supplier
could halt our production for several months.</p>
<div><b>ITEM 7.</b> Management&#8217;s Discussion and Analysis</div>
<table>
<tr><td>Total net sales</td><td>$</td><td>1,514.7</td><td>$</td><td>1,390.8</td></tr>
</table>
</body></html>
"""


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _top_k(hits: list[ScoredChunk], k: int) -> list[ScoredChunk]:
    # Ties broken by chunk_id so results are deterministic.
    return sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))[:k]


# --- OpenAI SDK stand-in for adapter tests -----------------------------------------------------


def make_usage(inp: int = 1000, cached: int = 0, out: int = 100) -> ResponseUsage:
    return ResponseUsage(
        input_tokens=inp,
        input_tokens_details=InputTokensDetails(cached_tokens=cached, cache_write_tokens=0),
        output_tokens=out,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
        total_tokens=inp + out,
    )


@dataclass
class FakeParsedResponse:
    """The two attributes of the SDK's ParsedResponse that the adapter reads."""

    output_parsed: Any
    usage: ResponseUsage | None = field(default_factory=make_usage)


class _FakeResponses:
    def __init__(self, outcomes: list[FakeParsedResponse | Exception]) -> None:
        self._outcomes = outcomes
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> FakeParsedResponse:
        self.calls.append(kwargs)
        if not self._outcomes:
            raise AssertionError("FakeOpenAI: no scripted outcome left")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeEmbeddings:
    """`embeddings.create`: raises the scripted errors first, then returns FakeEmbedder vectors
    in a real `CreateEmbeddingResponse`, in reverse order (the adapter must sort by `index`)."""

    def __init__(self, errors: list[Exception]) -> None:
        self._errors = errors
        self._embedder = FakeEmbedder(dim=8)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> CreateEmbeddingResponse:
        self.calls.append(kwargs)
        if self._errors:
            raise self._errors.pop(0)
        texts: list[str] = kwargs["input"]
        vectors = self._embedder.embed(texts)
        data = [Embedding(embedding=v, index=i, object="embedding") for i, v in enumerate(vectors)]
        tokens = sum(len(tokenize(t)) for t in texts)
        return CreateEmbeddingResponse(
            data=data[::-1],
            model=kwargs["model"],
            object="list",
            usage=EmbeddingUsage(prompt_tokens=tokens, total_tokens=tokens),
        )


class FakeOpenAI:
    """Stands in for `openai.OpenAI`: `responses.parse` returns or raises scripted outcomes
    in order; `embeddings.create` raises `embedding_errors` in order, then succeeds.
    Pass `cast(OpenAI, FakeOpenAI(...))` to the adapter."""

    def __init__(
        self,
        *outcomes: FakeParsedResponse | Exception,
        embedding_errors: Sequence[Exception] = (),
    ) -> None:
        self.responses = _FakeResponses(list(outcomes))
        self.embeddings = _FakeEmbeddings(list(embedding_errors))
