# Convenience targets. Everything here runs on a stock Python 3.9+ interpreter
# with no third-party dependencies (pytest is optional — `make test` falls back
# to the bundled zero-dependency runner).

PYTHON ?= python3

.PHONY: help test sim install clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

test:  ## Run the test suite (uses pytest if available, else the stdlib runner)
	@$(PYTHON) -m pytest -q tests 2>/dev/null || $(PYTHON) tests/run_tests.py

sim:  ## Run the end-to-end simulation
	@$(PYTHON) examples/simulation.py

install:  ## Install the package (editable) with dev extras
	@$(PYTHON) -m pip install -e ".[dev]"

clean:  ## Remove caches and build artifacts
	@find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache *.egg-info build dist src/*.egg-info
