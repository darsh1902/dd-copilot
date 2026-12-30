# Setup and usage

## Run with Docker
The full stack (API, UI and Qdrant). Open Docker Desktop, then:
```bash
make start     # build, start, wait until healthy, open http://localhost:8501
make stop      # stop; filings and the index are kept
```
The first `make start` creates `.env` from `.env.example` and asks you to put your OpenAI key in
it. `make` lists the other commands: `restart`, `status`, `logs`, and `ingest` (index the PDFs in
`corpus/`; uploads in the app don't need it). Without make, the same steps are:
```bash
cp .env.example .env    # set OPENAI_API_KEY
docker compose up --build                                       # UI on http://localhost:8501
docker compose run --rm api python scripts/ingest_corpus.py     # optional: index corpus/*.pdf
```
The API waits for Qdrant to be healthy, and the UI for the API. Secrets are read from `.env` at
runtime and never copied into the image; the UI container gets none. Qdrant's data lives in the
`qdrant_data` volume. `./data` (BM25 index, caches) and `./corpus` (the filings, read-only)
are mounted into the API. If ports 8501 or 8000 are taken: `UI_PORT=8502 API_PORT=8001 docker compose up --build`.

## Run without Docker
Python 3.11+:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                 # set OPENAI_API_KEY
docker compose up -d qdrant          # vector DB on :6333
uvicorn api.main:app --reload        # API on http://localhost:8000, docs at /docs
streamlit run ui/app.py              # UI on http://localhost:8501 (another terminal)
```

## Free hosting on Render
`render.yaml` describes one free web service. Render builds it from the root `Dockerfile` and redeploys it on every push to `main`. The image's default
command (`scripts/start_app.sh`) runs the API and the UI in one container, with Streamlit on
Render's `$PORT`. Qdrant runs embedded in the API process (`QDRANT_PATH`, qdrant-client's local
mode), so no database service is needed. On startup the API indexes the sample filings in
`corpus/` when the index is empty (`AUTO_INGEST`); meanwhile the app says it is indexing. The
only secret is `OPENAI_API_KEY`, set in Render's dashboard. The free plan has 512 MB of RAM; the
container used about 170–290 MB idle in local tests. It sleeps after 15 minutes without visitors,
and its disk is wiped on every restart and wake, so each start embeds the samples again: 399
chunks, about 271k embedding tokens. Setting `QDRANT_URL` (and `QDRANT_API_KEY`) to a Qdrant
server keeps the vectors across restarts instead.

## Try any company
To skip the search, click **Try this file: Apple 10-K** next to **Analyze**: it indexes the bundled
Apple filing if needed and selects it. For any other company:

1. In the sidebar, **Find a 10-K** opens SEC EDGAR's full-text search
   (https://www.sec.gov/search-filings) in a new tab. Find the company's latest 10-K and save
   it as a PDF (the browser's Print > Save as PDF works on the HTML filing).
2. Under **Upload your own PDF**, upload it as it is: the ticker, fiscal year and form are read
   from the filing's cover page. PDF only, up to 30 MB and 500 pages; Streamlit's upload limit
   matches the API's (`.streamlit/config.toml`).
3. The filing is parsed, chunked, embedded and indexed, then selected. Click **Analyze**, or ask
   questions in the Ask tab.

## Setup details
The default (`dense`) and `hybrid` modes need only `pip install -e ".[dev]"`. The cross-encoder (`hybrid_rerank`,
and the ablation, which compares all modes) needs the optional `rerank` extra, which installs
`sentence-transformers` and PyTorch: `pip install -e ".[dev,rerank]"`. Without it, asking for
`hybrid_rerank` fails with an error naming that command. On macOS the default torch wheel is
CPU/MPS only. On Linux, install the CPU-only wheel first to avoid several GB of CUDA libraries:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. The Docker image has no
`rerank` extra.

`corpus/` holds three sample filings (public SEC 10-Ks: Apple, Microsoft, Nike), committed so
the hosted app can index them on startup. Add your own PDFs there, under any name. The ticker, fiscal year, form
and company name are read from the cover page (the fiscal year is the year the fiscal year ends
in). If the cover page does not state one of them, a `TICKER_YEAR_FORM.pdf` name such as
`AAPL_2026_10K.pdf` supplies it.

## Ingestion
```bash
docker compose up -d qdrant                 # vector DB on :6333, data kept in a Docker volume
python scripts/ingest_corpus.py --dry-run   # parse and chunk only: chunk counts per Item, no API calls
python scripts/ingest_corpus.py             # embed and index everything in corpus/
python scripts/ingest_corpus.py corpus/AAPL_2026_10K.pdf        # or specific files
```
Re-running is safe: unchanged chunks are not re-embedded. Inspect the vectors at
http://localhost:6333/dashboard.

## Asking questions from the command line
Needs Qdrant running, the corpus ingested, and `OPENAI_API_KEY` in `.env`. For cost estimates
set `INPUT_COST_PER_MTOK` and `OUTPUT_COST_PER_MTOK` (and optionally
`CACHED_INPUT_COST_PER_MTOK`) from OpenAI's pricing page. Otherwise tokens are shown and cost
is reported as unknown.

```bash
python scripts/ask.py "What does Apple say about its dependence on outsourcing partners?"
python scripts/ask.py "What were total net sales?" --ticker NKE --year 2026
python scripts/ask.py "..." --ticker MSFT --item 1A     # restrict to an Item (repeatable)
python scripts/ask.py "..." --mode hybrid      # dense | hybrid | hybrid_rerank (needs .[rerank])
python scripts/ask.py "..." --show-chunks -v            # chunk text, plus trace events on stderr
python scripts/ask.py "..." --json                      # the full result as JSON

python scripts/analyze.py AAPL 2026                     # snapshot, risk flags and memo
python scripts/analyze.py NKE 2026 --only risks
python scripts/analyze.py MSFT 2026 --memo-out memo.md
```
`ask.py` prints the answer with its verification status, each citation with ✓/✗ and the
verifier's outcome, the chunks the model saw (with their rank before reranking), stage
latencies, tokens and estimated cost. The first rerank in a process downloads the reranker
model (about 1.1 GB, once) and loads it (about 1 s).

## Development
CI (`.github/workflows/ci.yml`) runs ruff, mypy and pytest on Python 3.11 and 3.12 on every push
and pull request. No API key is needed: the tests use fakes for OpenAI and Qdrant.
```bash
pytest -q
ruff check . && ruff format --check .
mypy core adapters api ui evals tests scripts
```
