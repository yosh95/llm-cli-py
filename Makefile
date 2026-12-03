# ──────────────────────────────────────────────
# llm-cli-py  Makefile
# ──────────────────────────────────────────────
#
# Every target installs into ./$(VENV) and nothing else.
#
#   - The interpreter is addressed by absolute path ($(VPY)), so no
#     `source .venv/bin/activate` is needed and neither the cwd, $PATH nor an
#     already activated environment can change where things go.
#   - $(VENV) is created once, by the rule on $(VROOT)/pyvenv.cfg; a second
#     `make install` reuses it.
#   - A virtual environment that is active *other than* ./$(VENV) is reported
#     and then ignored: `make install` never reaches into someone else's
#     environment (a shared one under $HOME, say) by accident.
#   - To get a command you keep around, use `pipx install -e .` or
#     `uv tool install -e .`: those own one environment per tool, which is what
#     a Makefile in a source tree should not try to do.
#
# `make install` and `make install-dev` install editable (-e), so edits under
# src/ take effect immediately; removing $(VENV) is all it takes to undo them.

SHELL       := bash
.SHELLFLAGS := -eu -o pipefail -c
.ONESHELL:

PYTHON      ?= python3
VENV        ?= .venv
# Absolute paths for everything, so `make -C`, `make -f` and any cwd agree.
PROJECT_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
VROOT       := $(PROJECT_DIR)/$(VENV)
VPY         := $(VROOT)/bin/python

# uv resolves the same requirements in a fraction of a second, but pip is
# enough. `INSTALLER=pip` or `INSTALLER=uv` chooses explicitly; `--python
# $(VPY)` is what keeps either one inside ./$(VENV).
UV          ?= uv
INSTALLER   ?= $(shell command -v $(UV) >/dev/null 2>&1 && echo uv || echo pip)
ifeq ($(INSTALLER),uv)
  PIP = "$(UV)" pip install --python "$(VPY)"
else
  PIP = "$(VPY)" -m pip install
endif

# A missing dev tool is a "run make install-dev once", not a traceback.
define need
@"$(VPY)" -c 'import $1' 2>/dev/null || { \
	echo "$1 is not installed in $(VENV) -- run 'make install-dev' first." >&2; exit 1; }
endef

# Anything that touches the venv says, once, that an unrelated active
# environment is being ignored -- instead of quietly installing elsewhere.
ifneq ($(filter venv install install-dev test format check typecheck,$(MAKECMDGOALS)),)
ifneq ($(VIRTUAL_ENV),)
ifneq ($(VIRTUAL_ENV),$(VROOT))
$(warning note: VIRTUAL_ENV=$(VIRTUAL_ENV) is set and ignored; using $(VROOT))
endif
endif
endif

.PHONY: help venv format check typecheck test install install-dev clean clean-all check-all

.DEFAULT_GOAL := help

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sed 's/\$$(VENV)/$(VENV)/g' \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# The marker file is the target: built when it is missing, left alone when it
# is not. `--seed` keeps pip inside a venv that uv created, so INSTALLER=pip
# works on either kind of environment.
$(VROOT)/pyvenv.cfg:
	@echo "Creating $(VENV) ..."
	@if [ "$(INSTALLER)" = uv ]; then "$(UV)" venv --python "$(PYTHON)" --seed "$(VROOT)"; \
	 else "$(PYTHON)" -m venv "$(VROOT)"; fi
	@test -x "$(VPY)"

venv: $(VROOT)/pyvenv.cfg  ## Create ./$(VENV) if it is missing
	@"$(VPY)" -m pip --version >/dev/null 2>&1 || "$(VPY)" -m ensurepip --upgrade

format: venv  ## Run ruff format (auto-format code)
	$(call need,ruff)
	"$(VROOT)/bin/ruff" format

check: venv  ## Run ruff check (linter)
	$(call need,ruff)
	"$(VROOT)/bin/ruff" check

typecheck: venv  ## Run mypy (static type checking)
	$(call need,mypy)
	"$(VROOT)/bin/mypy" src

test: venv  ## Run pytest
	$(call need,pytest)
	"$(VPY)" -m pytest -v

install: venv  ## Install the CLI into ./$(VENV) (editable)
	$(PIP) -e "$(PROJECT_DIR)"

install-dev: venv  ## Same, plus the dev tools (pytest, ruff, mypy)
	$(PIP) -e "$(PROJECT_DIR)[dev]"

check-all:  ## Run format, check, typecheck and test in that order
	$(MAKE) format check typecheck test

clean:  ## Remove caches, build artifacts and egg-info (keeps ./$(VENV))
	@echo "Removing __pycache__ directories..."
	find "$(PROJECT_DIR)" -type d -name __pycache__ -not -path "$(VROOT)/*" -exec rm -rf {} +
	@echo "Removing tool caches..."
	rm -rf "$(PROJECT_DIR)/.pytest_cache" "$(PROJECT_DIR)/.ruff_cache" "$(PROJECT_DIR)/.mypy_cache"
	@echo "Removing build artifacts..."
	rm -rf "$(PROJECT_DIR)/dist" "$(PROJECT_DIR)/build"
	@echo "Removing egg-info..."
	rm -rf "$(PROJECT_DIR)"/src/*.egg-info
	@echo "Done."

clean-all: clean  ## Remove everything including ./$(VENV)
	@echo "Removing $(VENV)..."
	rm -rf "$(VROOT)"
	@echo "Done. Re-create it with 'make install' / 'make install-dev'."
