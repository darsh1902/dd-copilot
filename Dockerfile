# One image for the API and the UI (docker-compose.yml picks the command).
# Default install only: no "rerank" extra, so no PyTorch. Secrets are never copied in:
# .dockerignore excludes .env, and docker-compose passes it at runtime.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken

WORKDIR /app

# Dependencies first, so this layer is rebuilt only when pyproject.toml changes. The project is
# installed from empty package stubs, then uninstalled: only its dependencies stay, and the code
# runs from /app (PYTHONPATH). README.md is a placeholder (pyproject.toml names it), so editing
# the real README does not invalidate this layer.
COPY pyproject.toml ./
RUN mkdir -p core adapters api \
    && touch README.md \
    && touch core/__init__.py adapters/__init__.py api/__init__.py \
    && pip install . \
    && PYTHONPATH= pip uninstall -y dd-copilot \
    && rm -rf core adapters api build ./*.egg-info README.md

# tiktoken's encodings, fetched once at build time instead of at runtime.
RUN python -c "import tiktoken; [tiktoken.get_encoding(e) for e in ('cl100k_base', 'o200k_base')]"

COPY prompts prompts
COPY core core
COPY adapters adapters
COPY api api
COPY ui ui
COPY .streamlit .streamlit
COPY scripts scripts

RUN useradd --create-home --uid 1000 app && mkdir -p data && chown app data
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
