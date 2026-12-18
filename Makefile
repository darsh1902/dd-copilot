# Short commands for running the app with Docker. Type `make` to list them.

# Docker Desktop installs its command in ~/.docker/bin, which is not always on the PATH.
DOCKER := $(shell command -v docker 2>/dev/null || echo $(HOME)/.docker/bin/docker)
# Docker's own helpers (e.g. docker-credential-desktop, used by builds) live there too.
export PATH := $(HOME)/.docker/bin:$(PATH)

URL := http://localhost:8501

.DEFAULT_GOAL := help
.PHONY: help start stop restart status logs ingest check-setup

help: ## List the commands
	@echo "Usage: make <command>"
	@echo
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | grep -v '^check-setup' \
		| awk -F':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

start: check-setup ## Start the app and open it in the browser
	$(DOCKER) compose up -d --build --wait
	@echo
	@echo "Running at $(URL)"
	@open $(URL) 2>/dev/null || true

stop: ## Stop the app (your filings and index are kept)
	$(DOCKER) compose down

restart: stop start ## Stop, then start again

status: ## Show whether each part is running
	$(DOCKER) compose ps

logs: ## Follow the app's logs (Ctrl+C to quit)
	$(DOCKER) compose logs -f api ui

ingest: check-setup ## Index the PDFs in data/corpus/ (uploads in the app don't need this)
	$(DOCKER) compose run --rm api python scripts/ingest_corpus.py

check-setup:
	@test -x $(DOCKER) || { echo "Docker is not installed: get Docker Desktop."; exit 1; }
	@$(DOCKER) info >/dev/null 2>&1 || { echo "Docker is not running: open Docker Desktop and try again."; exit 1; }
	@test -f .env || { cp .env.example .env; \
		echo "Created .env: put your OpenAI key after OPENAI_API_KEY= in it, then run make start again."; \
		exit 1; }
