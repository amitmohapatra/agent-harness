# trellis-harness — development tasks.
UV ?= uv
PY ?= .venv/bin/python
PYTEST ?= $(PY) -m pytest
#: the matrix runs in this many shards at once (TEST_SHARD=i/n each): its cells mostly
#: wait (time limits, surfaces), so more shards than cores
MATRIX_SHARDS ?= 8

.DEFAULT_GOAL := help

.PHONY: help
help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

.PHONY: install
install:  ## Create the venv with every extra (uv)
	$(UV) sync

.PHONY: typings
typings:  ## Link trellis.contracts, trellis.memory and trellis.runs where pyright looks (see pyproject)
	@mkdir -p typings/trellis
	@$(PY) -c "import os, trellis.contracts as c, trellis.memory as m, trellis.runs as r; \
	[os.path.lexists(d) or os.symlink(s, d) for s, d in ((p.__path__[0], 'typings/trellis/' + os.path.basename(p.__path__[0])) for p in (c, m, r))]"

#: what make test runs, and CI's shards of it: every test except the benchmark, the live ones
#: and those with suites of their own (matrix, features, scenarios)
TEST_SELECT := -m "not performance and not live and not matrix and not features and not scenario"
#: the coverage both measure: every line and branch of the package
COVERAGE := --cov=trellis.harness --cov-branch
#: CI splits make test across TEST_JOBS jobs, each running TEST_JOB_SHARDS shards side by side
#: (TEST_SHARD=i/n each): a shard keeps one core about 80% busy, and a runner has 4
TEST_JOBS ?= 4
TEST_JOB_SHARDS ?= 2
TEST_SHARDS := $(shell expr $(TEST_JOBS) \* $(TEST_JOB_SHARDS))

.PHONY: test
test:  ## Every test except the benchmark and the live ones, at 100% line and branch coverage
	$(PYTEST) -q $(TEST_SELECT) $(COVERAGE) --cov-report=term-missing:skip-covered --cov-fail-under=100

.PHONY: test-shard
test-shard:  ## One shard of make test (SHARD=i/n): its coverage data in build/coverage/, no gate (make coverage-gate combines the shards')
	@mkdir -p build/coverage
	COVERAGE_FILE=build/coverage/shard-$(subst /,-of-,$(SHARD)).cov TEST_SHARD=$(SHARD) \
	  $(PYTEST) -q $(TEST_SELECT) $(COVERAGE) --cov-report= -p no:cacheprovider

.PHONY: test-job
test-job:  ## CI's job JOB=j of TEST_JOBS: shards j, j+TEST_JOBS, ... of make test side by side, each one's output after
	@mkdir -p build
	@pids=""; for i in $$(seq $(JOB) $(TEST_JOBS) $(TEST_SHARDS)); do \
	  $(MAKE) -s test-shard SHARD=$$i/$(TEST_SHARDS) > build/test-shard-$$i.log 2>&1 & pids="$$pids $$!"; \
	done; status=0; for p in $$pids; do wait $$p || status=1; done; \
	for i in $$(seq $(JOB) $(TEST_JOBS) $(TEST_SHARDS)); do echo "== shard $$i/$(TEST_SHARDS)"; cat build/test-shard-$$i.log; done; \
	exit $$status

.PHONY: test-shards-check
test-shards-check:  ## The TEST_SHARDS shards of make test hold every test it selects, each in exactly one
	$(PY) scripts/check_shards.py $(TEST_SHARDS) -- $(TEST_SELECT)

.PHONY: coverage-gate
coverage-gate:  ## The shards' coverage data (build/coverage/*.cov) combined, at 100% line and branch coverage, the missing lines listed
	$(PY) -m coverage combine --data-file=build/coverage/combined.cov build/coverage/shard-*.cov
	$(PY) -m coverage report --data-file=build/coverage/combined.cov --show-missing --skip-covered --fail-under=100

.PHONY: test-scenarios
test-scenarios:  ## User scenarios against a private stack of the real memory service and agent-runs (scripts/scenarios/stack.sh reset first)
	scripts/scenarios/stack.sh test

.PHONY: test-live
test-live:  ## Opt-in tests against running services (LLM_BASE_URL, MEMORY_URL, RUNS_URL, TRELLIS_API_KEY)
	$(PYTEST) -q -m live

.PHONY: test-features
test-features:  ## Feature proofs end to end against the real memory service and agent-runs (MEMORY_URL, RUNS_URL, FEAT_RUNS_URL_2, keys, FEAT_*_DSN: tests/features/conftest.py)
	$(PYTEST) -q -m features tests/features

.PHONY: live-shard
live-shard:  ## One shard of the live suite (LIVE_SHARD=i/n), packed by the measured durations to finish under a job's limit
	@mkdir -p build
	LIVE_SHARD=$(LIVE_SHARD) $(PYTEST) -q -m live -p no:cacheprovider --junitxml=build/live-$(subst /,-of-,$(LIVE_SHARD)).xml

.PHONY: live-durations
live-durations:  ## tests/live/durations.json from the live shards' JUnit reports (build/live-*.xml)
	$(PY) -m tests.live.shards build/live-*.xml

.PHONY: bench
bench:  ## Harness overhead vs the committed baseline (writes build/benchmark-results.json)
	$(PYTEST) tests/performance -m performance -q -s

.PHONY: bench-cost
bench-cost:  ## Cost and accuracy of ReAct over 10-500 tools per variant (LLM_BASE_URL, a model; BENCH_ARGS)
	$(PY) -m benchmark.cost $(BENCH_ARGS)

.PHONY: bench-gate
bench-gate:  ## The cost benchmark's report (build/bench-cost.json) against the stored baseline: fails a cell worse past its margin
	$(PY) -m benchmark.cost.gate build/bench-cost.json benchmark/cost/results/baseline-local.json $(GATE_ARGS)

.PHONY: bench-locomo
bench-locomo:  ## LoCoMo answered by a harness agent, in the memory repository's scorer's shape (LOCOMO_ARGS: --dry-run prints the cost, --yes spends it; benchmark/locomo/README.md)
	$(PY) -m benchmark.locomo $(LOCOMO_ARGS)

.PHONY: bench-load
bench-load:  ## Many runs at once on 1 and 2 worker processes: throughput, p50/p95/p99, errors, CPU and memory (LOAD_ARGS)
	$(PY) -m benchmark.load $(LOAD_ARGS)

.PHONY: matrix
matrix:  ## The generated feature matrix (feature x adapter x way x mode x selection), sharded, and its report (build/matrix.md)
	@mkdir -p build && rm -f build/matrix-*.xml build/matrix-*.log
	@pids=""; for i in $$(seq 1 $(MATRIX_SHARDS)); do \
	  env -u LLM_BASE_URL -u LLM_API_KEY -u LLM_GATEWAY -u LLM_AUTH -u MEMORY_URL -u RUNS_URL -u TRELLIS_API_KEY -u OTEL_EXPORTER_OTLP_ENDPOINT \
	    TEST_SHARD=$$i/$(MATRIX_SHARDS) $(PYTEST) -q -m matrix tests/matrix -p no:cacheprovider \
	    --junitxml=build/matrix-$$i.xml > build/matrix-$$i.log 2>&1 & pids="$$pids $$!"; \
	done; status=0; for p in $$pids; do wait $$p || status=1; done; \
	for i in $$(seq 1 $(MATRIX_SHARDS)); do tail -n 1 build/matrix-$$i.log; done; \
	$(PY) -m tests.matrix.report build/matrix-*.xml --out build/matrix.md; \
	if [ $$status -ne 0 ]; then grep -h "^FAILED\|^ERROR" build/matrix-*.log; fi; exit $$status

.PHONY: matrix-page
matrix-page:  ## docs/matrix.md, the feature x framework page, written from the matrix's tables (a test fails when it is stale)
	$(PY) -m tests.matrix.page

.PHONY: matrix-models
matrix-models:  ## The matrix's ReAct cells with a model name: served by Bifrost (gateway on) or an OpenAI-compatible endpoint (gateway off)
	@mkdir -p build && rm -f build/matrix-models-*.xml build/matrix-models-*.log
	@pids=""; for i in $$(seq 1 $(MATRIX_SHARDS)); do \
	  env -u LLM_BASE_URL -u LLM_API_KEY -u LLM_GATEWAY -u LLM_AUTH -u MEMORY_URL -u RUNS_URL -u TRELLIS_API_KEY -u OTEL_EXPORTER_OTLP_ENDPOINT \
	    -u OPENAI_BASE_URL -u OPENAI_API_KEY MATRIX_MODELS=named TEST_SHARD=$$i/$(MATRIX_SHARDS) \
	    $(PYTEST) -q -m matrix tests/matrix -k react -p no:cacheprovider \
	    --junitxml=build/matrix-models-$$i.xml > build/matrix-models-$$i.log 2>&1 & pids="$$pids $$!"; \
	done; status=0; for p in $$pids; do wait $$p || status=1; done; \
	for i in $$(seq 1 $(MATRIX_SHARDS)); do tail -n 1 build/matrix-models-$$i.log; done; \
	if [ $$status -ne 0 ]; then grep -h "^FAILED\|^ERROR" build/matrix-models-*.log; fi; exit $$status

.PHONY: lint
lint:  ## Ruff
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

.PHONY: typecheck
typecheck: typings  ## Pyright
	.venv/bin/pyright

.PHONY: check
check: lint typecheck test  ## Everything CI runs, except the benchmark
	@echo "all gates passed"

.PHONY: examples
examples:  ## Run every example and the README walkthrough offline (scripted model, memory, gateway), several at once
	$(PY) scripts/run_examples.py

.PHONY: examples-live
examples-live:  ## Run every example and the README walkthrough with the environment as it is (the real services that are set)
	$(PY) scripts/run_examples.py --live

.PHONY: dist-check
dist-check:  ## The wheel and sdist hold only the package source: no tests, examples, docs or data
	rm -rf build/dist
	$(UV) build -q --out-dir build/dist/main .
	python3 scripts/check_dist.py build/dist/main trellis

.PHONY: docs-check
docs-check:  ## Every link and anchor resolves; every snippet parses and names only the real API
	$(PY) scripts/check_docs.py

.PHONY: docs-mermaid
docs-mermaid:  ## Every Mermaid diagram parses (node; MERMAID_MODULES: a node_modules with mermaid, jsdom)
	node scripts/check_mermaid.mjs $$(git ls-files --cached --others --exclude-standard '*.md' | grep -v '^\.claude/')

.PHONY: clean
clean:  ## Remove caches
	rm -rf .pytest_cache .ruff_cache build typings **/__pycache__
