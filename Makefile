.DEFAULT_GOAL := help
.PHONY: help setup demo eval demo-llm format lint types scan test check

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-9s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Create the environment from uv.lock
	uv sync --locked

demo: ## Store five messages and ask five questions (offline, free)
	uv run --locked demo.py

eval: ## Check the memory with the same messages (offline, free)
	uv run --locked demo.py --eval

demo-llm: ## Let a model find the facts: one call for each message, settings in .env
	uv run --locked --extra llm --env-file .env demo.py --extractor llm

format: ## Fix the style with Ruff
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Check the style with Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Check the types with Pyrefly
	uv run --locked pyrefly check

scan: ## Scan for secrets, unsafe code and vulnerable packages
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Run the tests, without a network
	uv run --locked pytest -q

check: lint types scan test ## Run all checks
