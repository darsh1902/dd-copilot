"""Token counting with tiktoken.

tiktoken has no mapping for every model name (it does not know `gpt-6-luna`), so unknown models
fall back to DEFAULT_ENCODING, the encoding of OpenAI's recent model families. Counts for such
models are therefore close estimates; exact usage comes back from the API and is logged.
Embedding models (`text-embedding-3-*`) are mapped exactly (cl100k_base).

The first call per encoding downloads its BPE file (cached afterwards by tiktoken).
"""

from functools import lru_cache

import tiktoken

DEFAULT_ENCODING = "o200k_base"


@lru_cache
def encoding_for(model: str) -> tiktoken.Encoding:
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding(DEFAULT_ENCODING)


def count_tokens(text: str, model: str) -> int:
    # disallowed_special=(): text containing "<|endoftext|>" is counted, not rejected.
    return len(encoding_for(model).encode(text, disallowed_special=()))
