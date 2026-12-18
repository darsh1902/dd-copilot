# Deploy to Hugging Face Spaces (free) with Qdrant Cloud

This puts the whole app online for free: one Docker container on a Hugging Face Space runs the
API and the Streamlit UI, and the vectors live in a free Qdrant Cloud cluster. The only thing you
pay for is OpenAI usage on your own key.

```
visitor ──> Space (port 7860)
            ├─ Streamlit UI ──> API on 127.0.0.1:8000 (not public)
            │                    ├─> OpenAI (answers, embeddings)
            │                    └─> Qdrant Cloud (vectors)
            └─ data/corpus/*.pdf  (the bundled filings, baked into the image)
```

Running locally is unchanged: `make start` / `docker compose up --build` (see the README).

## Before you start

- A [Hugging Face](https://huggingface.co/join) account.
- A [Qdrant Cloud](https://cloud.qdrant.io) account (sign up with Google or GitHub is fine).
- An OpenAI API key.
- The filing PDFs in `data/corpus/` on your machine (the same ones `make ingest` uses).
- The Hugging Face command-line tool, used to upload the files (it is not a project dependency):
  ```bash
  pip install -U huggingface_hub     # installs the `hf` command
  ```

Screens and button names below are as of writing; they may differ slightly.

## Step 1: Create a free Qdrant Cloud cluster

1. Sign in at <https://cloud.qdrant.io>.
2. Create a cluster and pick the **Free** tier. Choose any cloud provider and a region near the
   Space (Hugging Face runs Spaces in the US and Europe). Name it, for example, `dd-copilot`.
3. Wait until the cluster's status is healthy (a minute or two).
4. Copy the cluster's **endpoint URL**. It looks like
   `https://<cluster-id>.<region>.<provider>.cloud.qdrant.io`. Add `:6333` (the REST port) to
   the end. This is your `QDRANT_URL`, for example
   `https://abc123.us-east4-0.gcp.cloud.qdrant.io:6333`.
5. Create an **API key** for the cluster. The console shows it only once: copy it now. This
   is your `QDRANT_API_KEY`.

You don't need to create a collection: the app creates it (`filings`) on first startup.

## Step 2: Create the Space

1. Go to <https://huggingface.co/new-space>.
2. Fill in:
   - **Space name**: for example `dd-copilot`.
   - **SDK**: **Docker**, template **Blank**.
   - **Hardware**: **CPU basic** (free).
   - **Visibility**: **Private** while you set it up. See [Cost and safety](#cost-and-safety)
     before you make it public.
3. Click **Create Space**. Ignore the instructions it shows for adding files: step 4 does that.

## Step 3: Add the secrets

In the Space, open **Settings**, then **Variables and secrets**, and add three **secrets** (not
variables: secrets are hidden and not copied when someone duplicates the Space):

| Name | Value |
|---|---|
| `OPENAI_API_KEY` | your OpenAI API key |
| `QDRANT_URL` | the endpoint URL from step 1, ending in `:6333` |
| `QDRANT_API_KEY` | the Qdrant API key from step 1 |

Other settings from `.env.example` (for example `RATE_LIMIT_ASK` or `EMBEDDING_COST_PER_MTOK`)
can be added as **variables**. The Space restarts on its own when you change them.

## Step 4: Upload the code and the filings

`data/` is gitignored, so the filings are not in the GitHub repo. A Space is its own git repo,
though, so they go there instead. One script puts together everything the Space needs:

```bash
python scripts/prepare_space.py        # writes build/space/ (build/ is gitignored)
```

`build/space/` holds:
- the code the image needs;
- `Dockerfile.space`, saved as `Dockerfile` (Spaces only builds a file with that name);
- `Dockerfile.space.dockerignore`, saved as `.dockerignore`;
- `README.md`, with the settings header Spaces reads (`sdk: docker`, `app_port: 7860`);
- `data/corpus/*.pdf`, the bundled filings.

It never copies `.env`.

Sign in once with a token that has **write** access (create one at
<https://huggingface.co/settings/tokens>), then upload. Replace `<user>/<space>` with your Space:

```bash
hf auth login
hf upload <user>/<space> build/space . --repo-type space --commit-message "Deploy"
```

`hf upload` stores the PDFs with Hugging Face's large-file storage by itself.

**With git instead:** clone the Space, then run
`python scripts/prepare_space.py --out <clone folder>`. The bundle's `.gitattributes` marks
`*.pdf` for Git LFS, so you need `git lfs install` once; then commit and push. The script
replaces only the files it writes, so the clone's `.git` folder is safe.

## Step 5: Watch it start

The Space builds the image (a few minutes the first time), then starts. Open the **Logs** tab:

- `auto_ingest_start`, `ingest_done` (one line per filing) and `auto_ingest_done` mean the
  bundled filings were indexed. On the very first start this embeds every chunk with OpenAI,
  which takes a minute or two. Meanwhile the app shows "Indexing filings: more will appear in a
  minute or two".
- `auto_ingest_failed` names the problem: usually a missing secret, or a wrong `QDRANT_URL` or
  API key.

Then open the **App** tab, or the Space's URL.

## How the filings get into the Space, and why restarts are cheap

- The PDFs are copied into the image at build time (`COPY data/corpus` in `Dockerfile.space`).
- `Dockerfile.space` sets `AUTO_INGEST=true`. At startup the API checks its keyword (BM25)
  index. If the index is empty, the API ingests every PDF in `data/corpus/` in the background
  (`core/pipelines/bootstrap.py`).
- A Space's disk is wiped on every restart, rebuild and wake from sleep (free Spaces sleep after
  a while without visitors). So the BM25 file and the result cache are gone after a restart, but
  the vectors stay in Qdrant Cloud. Ingestion skips every chunk Qdrant already holds, so a
  restart only re-reads the PDFs and rebuilds the BM25 index: no embedding calls and no cost.
  Locally this took under a second for the three bundled filings.
- **To change the bundled filings**, change `data/corpus/`, then run `prepare_space.py` and
  `hf upload` again. To also delete from the Space any files you removed locally, add
  `--delete "*"` to `hf upload`.

**Limitation:** filings that visitors upload in the app are indexed in Qdrant, but they are not
in `data/corpus/`. After a restart they no longer appear in the company list until someone
uploads them again (that costs no embeddings: the vectors are still in Qdrant). To keep a filing
for good, add it to `data/corpus/` and upload the Space again.

## Cost and safety

A public Space spends **your** OpenAI key for every visitor. Before you make it public:

- Set a monthly budget for the key's project in the OpenAI dashboard.
- Keep the built-in limits, or tighten them with Space **variables**:
  - `REQUEST_TOKEN_BUDGET` caps the model tokens per request.
  - `RATE_LIMIT_ASK`, `RATE_LIMIT_ANALYZE` and `RATE_LIMIT_INGEST` are limits per browser
    session.
  - `RATE_LIMIT_PER_IP` acts as one cap for all visitors together. The UI reaches the API from
    inside the container, so every visitor has the same IP.
- Uploaded PDFs are visible to every visitor (the app says so next to the upload button).
- Secrets are read from the environment at runtime and never baked into the image.

Qdrant may suspend a free cluster that sits unused. If the app reports Qdrant errors after a
long break, resume the cluster in the Qdrant Cloud console.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `OPENAI_API_KEY is not set` in the logs | Add the secret (step 3); the Space restarts by itself. |
| `Qdrant ... failed` / connection errors | Check `QDRANT_URL` (https, ends in `:6333`) and `QDRANT_API_KEY`; check that the cluster is running. |
| Warning about client and server versions | Harmless. `qdrant-client` warns when the cluster's Qdrant version differs from its own. |
| "No filings indexed yet" and nothing in the logs about ingestion | `data/corpus/` was empty when you ran `prepare_space.py`: check the `filings=[...]` it logged. |
| Uploads fail with 403 | The start script turns off Streamlit's XSRF check, because the Spaces iframe blocks its cookie. Check that you uploaded the current `scripts/start_space.sh`. |

## Try the Space image locally

From the repo root, with the local Qdrant running (`docker compose up -d qdrant`):

```bash
docker build -f Dockerfile.space -t dd-copilot-space .
docker run --rm -p 7860:7860 --env-file .env \
  -e QDRANT_URL=http://host.docker.internal:6333 dd-copilot-space
# open http://localhost:7860
```
