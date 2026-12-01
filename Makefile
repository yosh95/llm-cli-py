# ──────────────────────────────────────────────
# llm-cli-py  Makefile
# ──────────────────────────────────────────────

PYTHON      ?= python3
VENV        ?= .venv
# `make install-dev` used to crawl. The dev extra said `ruff>=0.5`, which left
# pip 129 releases to consider, and on a pip old enough to lack PEP 658 metadata
# every candidate had to be fetched -- a ~10 MB wheel each -- before the resolver
# could reject it. The ranges are pinned now, and uv is used when it is around:
# it resolves the same requirements in a fraction of a second. `INSTALLER=pip`
# puts pip back without changing what gets installed.
UV          ?= uv
INSTALLER   ?= $(shell command -v $(UV) >/dev/null 2>&1 && echo uv || echo pip)
PIP          = $(if $(filter uv,$(INSTALLER)),$(UV) pip install --python $(PYTHON),$(PYTHON) -m pip install)

PROJECT_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))

.PHONY: help format check typecheck test install install-dev clean clean-all check-all

.DEFAULT_GOAL := help

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

format:  ## Run ruff format (auto-format code)
	ruff format

check:   ## Run ruff check (linter)
	ruff check

typecheck:  ## Run mypy (static type checking)
	mypy src

test:   ## Run pytest
	$(PYTHON) -m pytest -v

install:  ## Install into the current environment (no venv is created)
	$(PIP) -e "$(PROJECT_DIR)"

install-dev:  ## Same, plus the dev tools (pytest, ruff, mypy)
	$(PIP) -e "$(PROJECT_DIR)[dev]"

check-all:  ## Run format, check, typecheck and test in that order
	$(MAKE) format check typecheck test

clean:  ## Remove caches, build artifacts and $(VENV)
	@echo "Removing __pycache__ directories..."
	find . -type d -name __pycache__ -not -path './$(VENV)/*' -exec rm -rf {} +
	@echo "Removing tool caches..."
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	@echo "Removing build artifacts..."
	rm -rf dist/ build/
	@echo "Removing egg-info..."
	rm -rf src/*.egg-info/
	@echo "Removing $(VENV)..."
	rm -rf $(VENV)
	@echo "Done."

clean-all:  ## Alias of clean
	$(MAKE) clean
