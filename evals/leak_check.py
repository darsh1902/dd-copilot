"""Wording-leak check: flags golden questions that copy the wording of their own gold quote.

A question that reuses the quote's words makes keyword retrieval look better than it is on real
analyst questions. Company and product names (Apple, Azure, NIKE Direct, ...) are excluded because
a question cannot avoid them. A question is flagged when, of its remaining content words, at least
half (and at least two) appear in its gold quotes, or when it shares a run of 2+ such words with
them.

    python evals/leak_check.py            # exits 1 if any question is flagged
"""

import argparse
import json
import re
import sys
from pathlib import Path

STOPWORDS = frozenset(
    {
        *("a", "an", "the", "of", "in", "to", "and", "or", "for", "on", "by", "with", "at", "as"),
        *("is", "was", "were", "did", "does", "do", "how", "what", "which", "who", "whom", "whose"),
        *("why", "when", "where", "are", "be", "been", "from", "its", "it", "their", "this"),
        *("that", "these", "those", "any", "have", "has", "had", "much", "many", "fiscal"),
        *("2026", "2025", "year", "s", "vs", "versus"),
    }
)
# Names a question has to use to ask about the right thing. Multi-word names are matched first.
ENTITIES = (
    "nike direct",
    "microsoft cloud",
    "greater china",
    "digital markets act",
    "european commission",
    "supreme court",
    "apple",
    "microsoft",
    "nike",
    "azure",
    "iphone",
    "openai",
    "ieepa",
    "china",
)
MIN_SHARED = 2
MAX_RATIO = 0.5
MAX_RUN = 2


def words(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'")
    for name in ENTITIES:
        text = text.replace(name, " ")
    return [w for w in re.findall(r"[a-z0-9&]+", text) if w not in STOPWORDS]


def longest_shared_run(question: list[str], quote: list[str]) -> int:
    quote_text = f" {' '.join(quote)} "
    best = 0
    for i in range(len(question)):
        for j in range(i + best + 1, len(question) + 1):
            if f" {' '.join(question[i:j])} " not in quote_text:
                break
            best = j - i
    return best


def check(record: dict[str, object]) -> tuple[float, int, list[str], bool]:
    evidence = record.get("evidence") or []
    quote = words(" ".join(e["quote"] for e in evidence))  # type: ignore[attr-defined]
    question = words(str(record["question"]))
    shared = [w for w in question if w in set(quote)]
    ratio = len(shared) / len(question) if question else 0.0
    run = longest_shared_run(question, quote)
    flagged = (ratio >= MAX_RATIO and len(shared) >= MIN_SHARED) or run >= MAX_RUN
    return ratio, run, shared, flagged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("evals/answer_golden.jsonl"))
    args = parser.parse_args(argv)
    n_flagged = 0
    for line in args.golden.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if not rec.get("evidence"):
            continue  # traps have no gold quote
        ratio, run, shared, flagged = check(rec)
        n_flagged += flagged
        mark = "LEAK" if flagged else "ok  "
        sys.stdout.write(
            f"{mark} {rec['id']:8} ratio={ratio:.2f} run={run} shared={shared} "
            f"| {rec['question']}\n"
        )
    sys.stdout.write(f"flagged: {n_flagged}\n")
    return 1 if n_flagged else 0


if __name__ == "__main__":
    sys.exit(main())
