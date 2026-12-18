# ADR 0001: Ports and adapters

- Status: Accepted
- Date: 2026-12-17

## Context

The co-pilot depends on five external capabilities: an LLM (OpenAI `gpt-6-luna`), an embedding
model, a vector database (Qdrant), a keyword index (BM25) and a cross-encoder reranker. Two
requirements make it costly to let business logic call these directly:

1. **Evaluation.** The ablation study compares a long-context baseline, dense-only retrieval,
   hybrid retrieval, and hybrid + rerank. Each configuration must swap components without
   touching the pipelines that use them.
2. **Testing.** Unit tests must be fast, deterministic and offline. Code that imports the OpenAI
   or Qdrant SDKs directly can only be tested with network access or with mocks that mirror SDK
   internals and break when the SDK changes.

The first version of the LLM client was a concrete OpenAI class in `core/`. It built its own SDK
client, read global settings, exposed OpenAI types in its signature, and let OpenAI exceptions
reach callers. All of these tied core logic to one vendor.

## Decision

Use a ports-and-adapters (hexagonal) architecture.

- **Ports** are `typing.Protocol` classes in `core/ports.py`: `LLMClient`, `Embedder`,
  `VectorStore`, `KeywordIndex`, `Reranker`. Their signatures use only domain types from
  `core/domain.py` (`Chunk`, `ScoredChunk`, `Filters`, `ReasoningEffort`) and Pydantic models.
- **Adapters** in `adapters/` implement the ports for a specific vendor (first:
  `adapters/openai_llm.py`). Vendor SDK imports appear only in adapters and in the composition
  root.
- **Composition root**: `core/container.py` is the only place that reads settings to build vendor
  clients and wire adapters to ports. Adapters take their settings and SDK client as required
  constructor arguments.
- **Typed errors**: adapters translate vendor exceptions into the application's own
  (`core/errors.py`: `IngestionError`, `RetrievalError`, `LLMError`, `BudgetExceededError`, all
  under `CopilotError`) and keep the original as `__cause__`. Callers never catch SDK exceptions.
- **Fakes over mocks**: `tests/fakes.py` provides a deterministic in-memory implementation of each
  port, plus a small stand-in for the OpenAI SDK client used to test the OpenAI adapter itself.
- **Domain models are separate** from LLM output models (`core/schemas.py`) and from API
  request/response schemas (`api/schemas.py`).

Details settled while applying this:

- **Model output cannot claim verification.** The LLM fills `RiskFlagDraft`, which has no
  `verified` field; `core/verify.py` produces the `RiskFlag`. The model cannot mark its own
  claims as checked.
- **Logging labels stay out of the port.** `LLMClient.parse` takes no `call_name`. Callers bind a
  label with `structlog.contextvars.bound_contextvars(call=...)`, and the adapter's log line
  picks it up.
- **Reasoning effort is a domain type.** The port takes `ReasoningEffort` (a `Literal` in
  `core/domain.py`) instead of the SDK's type. The adapter assigns it to the SDK's `Reasoning`
  TypedDict, so mypy fails if the two sets of values drift apart; no runtime check is needed.

## Alternatives considered

- **Call the SDKs directly and test with `unittest.mock`.** Less code up front, but tests then
  assert on SDK call details, break on SDK upgrades, and cannot run realistic retrieval
  scenarios. Swapping components for the ablation would mean branching inside the pipelines.
- **Abstract base classes instead of `Protocol`.** These work, but force adapters and fakes to
  inherit from core classes. With `Protocol`, conformance is structural and mypy checks it where
  an adapter or fake is assigned to a port type.
- **A framework abstraction (e.g. LangChain or LlamaIndex interfaces).** Gives many integrations
  for free, but couples the core to a large, fast-moving dependency and hides details the
  project wants to measure and control: fusion, reranking, citation format, retries and cost.
- **A dependency-injection library.** One small composition root is enough at this size.

## Consequences

- Pipelines and agents can be tested end to end, offline, with the fakes.
- Each ablation configuration is a different wiring in the composition root, not a code branch.
- Changing a vendor (e.g. Qdrant to pgvector) means a new adapter and a container change; core
  code is untouched.
- Cost: an extra layer of indirection, and the fakes must keep honouring the port contracts.
  `tests/test_fakes.py` guards this: mypy checks each fake against its port, and tests check the
  behaviour later tests rely on (idempotent upsert, filters, deterministic ordering).
- The OpenAI adapter test passes the SDK stand-in through `typing.cast(OpenAI, ...)`, because the
  adapter is annotated with the real `OpenAI` type. If the adapter starts using more of the SDK,
  the stand-in must grow with it; tests fail loudly when it doesn't.
- Rule going forward (YAGNI): no new port without a second implementation or a test that needs
  one. Every new external service gets a port and a fake.
