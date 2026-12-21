# Service-backed suites in CI (`.github/workflows/services.yml`)

agent-harness has three suites that nothing ran, because they need running services and skip
without them: `tests/live` (`make test-live`), `tests/features` (`make test-features`) and
`tests/scenarios` (`make test-scenarios`). This workflow starts the real services on a GitHub
runner and runs one of them per push.

## How to run one

Edit `handoff/services/trigger.txt` and push the branch. A push that touches `handoff/services/**`
or the workflow runs what the file names:

```
suite: stack            # stack | live | features | scenarios | all | diag   (required)
k: memory and not kimi  # optional: pytest -k, passed as one argument
args: -x --maxfail=5    # optional: more pytest flags, split on spaces
shards: 6               # optional: the live suite's shards, one job each (1-8, default 6)
cap: 5                  # optional: each job's model spend cap in USD (1-50, default 5)
```

`trigger.sh` checks every line. `k` may hold letters, digits, `_ - . [ ] ( )` and spaces.
`args` may hold letters, digits, `_ - . , = : / [ ]` and spaces. The flags the workflow sets
itself (`--junitxml`, `-m`, `-p`, `-c`, `-o`, `--rootdir`) are refused. Anything else fails
the `plan` job.

Push `suite: stack` first. It brings everything up and runs the health checks and one smoke:
a run stored and read back from agent-runs, a memory written and recalled by meaning, the
gateway's MCP clients, a call without a key refused, and one Haiku call of up to 16 tokens
through Bifrost and the meter. Only after that passes, push `live`, `features` or `scenarios`.

`suite: diag` runs only the failures of the first full run that its logs could not classify
(`run.sh diag`: one live job, one features job), with `diag_plugin.py` printing what each
needs: the calls with their arguments, each run's interrupt, the journal's trajectory, the
transcript's roles, every model request's tools and skill/hint lines (the meter keeps the
request bodies: `SVC_METER_DUMP=1`), the memory service's log lines for the test, and the
beliefs' rows. Nothing in the harness or its tests is changed.

## What runs, and where it comes from

| part | what it is | real or stand-in |
|---|---|---|
| agent-harness | `MAIN_SHA` (f6d2ec5c), its own `.github/actions/setup` (siblings at their main, venv with every extra, Kimi Code 2.8.1, bubblewrap, socat) | real |
| PostgreSQL 16 | `postgres:16` container, trust auth, `max_connections=400` | real |
| Redis | `redis-server` from apt, started by `stack.sh` on :56380 | real |
| memory service | agent-memory-service main: API and job worker in one process (`scripts/scenarios/memory_api.py`) | real service. Qdrant runs in local mode on disk, and authorization uses the in-process model, both as `stack.sh` runs them (no Qdrant or OpenFGA server) |
| embeddings, NLI | the service's frozen local models from Hugging Face (`download_models`, cached between jobs) | real; no paid embedding provider is needed |
| agent-runs | agent-runs main: API on :18390 and its ticker. Features also get a second API on :18391 and a ticker with a 30-day retention | real |
| Bifrost | `maximhq/bifrost:v2.5.1` (live and stack only) | real gateway |
| MCP servers | `tests/live/mcp_fixture.py`: wiki on :18500, ops on :18501 | the suite's own fixture |
| spend meter | `meter.py` on :18099, Bifrost's Anthropic `base_url` | this job's own |
| model | Anthropic `claude-haiku-5-5`, the only model the meter lets through | real (live and stack only) |
| GCS | `fsouza/fake-gcs-server` (live only) | emulator, as the test asks |
| features and scenarios models | `tests/support/planned.py` scripted models, a scripted Claude CLI, and the real `kimi acp` against a planned endpoint | stand-ins by design: no model is paid for |

The stack is started by `svc.sh up <suite>`. It runs agent-harness's own
`scripts/scenarios/stack.sh reset`, which creates the databases, runs both migrations, starts
the services and onboards two tenants with fresh keys.

## Environment the suites get (`$RUNNER_TEMP/svc/suite.env`, mode 600)

| variable | value / source | suites |
|---|---|---|
| `MEMORY_URL`, `RUNS_URL` | `http://127.0.0.1:18380`, `:18390` | all |
| `TRELLIS_API_KEY`, `TRELLIS_ADMIN_KEY` | the first tenant's service and admin keys (`onboard.py`) | all |
| `TRELLIS_API_KEY_OTHER` | the second tenant's service key | all |
| `TRELLIS_MEMORY_OPENAPI`, `TRELLIS_RUNS_OPENAPI` | the siblings' `docs/openapi.json` | all |
| `FEAT_RUNS_URL_2` | the second agent-runs replica | features |
| `FEAT_KEY_ALICE` | a `feat` service key that may act only as `user:alice` | features |
| `FEAT_PLATFORM_KEY` | the memory service's bootstrap key | features |
| `FEAT_MEMORY_DSN`, `FEAT_RUNS_DSN` | the two databases (read with psql) | features |
| `FEAT_RUNS_LAUNCH` | `runs_launch.sh` (`api <port>`, `migrate`, `downgrade -- <rev>`) | features |
| `LLM_GATEWAY=bifrost`, `LLM_BASE_URL` | `http://127.0.0.1:18080/v1` | live |
| `LLM_API_KEY` | the gateway's default virtual key, made for the job (`gateway.py`) | live |
| `TRELLIS_LIVE_MODEL` | `anthropic/claude-haiku-5-5` | live |
| `TRELLIS_LIVE_MCP_URL` | `http://127.0.0.1:18500/mcp` | live |
| `SANDBOX_DATA_IMAGE` | `trellis-sandbox-data`, built from `tests/live/sandbox-data` | live |
| `STORAGE_EMULATOR_HOST` | `http://127.0.0.1:4443` | live |
| `TRELLIS_LIVE_POSTGRES`, `TRELLIS_LIVE_RUNS_PYTHON` | the cluster, and agent-runs' venv (`test_live_chat_order.py`) | live |

The Anthropic key is the repository secret `ANTHROPIC_API_KEY`. Only the "Start the stack" step
gets it, and only the Bifrost container receives it, as `env.ANTHROPIC_API_KEY` in
`config.json`. The test processes never hold it. The Claude Code CLI reaches the model through
the gateway's `/anthropic` route with a virtual key. Every key the job makes is written to files
of mode 600, masked with `::add-mask::`, and never printed. `report.py redact` also removes
those values, and anything shaped like a key, from every log tail and from the summary.

## The gateway's config (`gateway.py`)

- **Provider:** Anthropic, with every model allowed by the key. Its `base_url` is the meter.
- **MCP clients:** the four `mcp_fixture` clients, declared in the config because Bifrost
  refuses to register a loopback server through its management API.
- **Dashboard auth:** on, with a random admin password. Bifrost 2.5 locks `/api` while it is off.
- **Whitelisted routes:** the management routes the suite and the harness call without an admin
  session: virtual keys, MCP clients, MCP and request logs, prompts and skills. Bifrost reads a
  trailing `*` as a prefix match.
- **Inference auth:** on. The default virtual key allows every provider and no MCP tool.
- **Logging:** on, with SQLite stores.

`gateway.py check` asks each of those routes with no credential and fails the job when one is
closed.

## Cost and the cap

The meter prices each reply on `claude-haiku-5-5`'s card from `benchmark/cost/prices.py`:
$0.10 per million input tokens, $0.01 per million cache reads, $0.125 per million cache writes
and $0.50 per million output tokens (the long card past 100k prompt tokens). It refuses every
call once a job has spent `cap`. It also refuses any model other than Haiku, with a 400 so that
nothing retries. Each job prints its calls, tokens and dollars.

| suite | estimate | basis |
|---|---|---|
| stack | under $0.0001 | one call of up to 16 tokens |
| live | about $0.05 to $0.30 for the whole suite | the 2026-11-15 rounds: 156 tests through Bifrost on Haiku, about $0.30 for every run in that round together (`docs/research/live-direct-2026-11-15`), plus the memory service's own model calls |
| features | $0 | every model is scripted |
| scenarios | $0 | every model is scripted |

## Reading a run

Every job prints, to its log and to its step summary:

- per test file, the passed, failed, errors and skipped counts;
- every skipped test with its reason, grouped by reason;
- every failure with the first 600 characters of its assertion;
- the meter's totals;
- on failure, the last lines of each service's log, redacted.

The JUnit reports are uploaded as artifacts as well.

## Known skips, expected even here

- `test_s18_faults.py`'s small-filesystem case: it needs `mount`, which the runner's user may
  not run.
- Live tests that skip on the model's own behaviour: "the live model answered without calling
  ...". These are real outcomes of a run with Haiku, not setup gaps.
- Anything else that skips is a gap in this job. The table names it.

## Files

- `trigger.txt`: what the next push runs.
- `trigger.sh`: its checks.
- `svc.sh`: `prepare`, `up`, `health`, `logs`, `down`.
- `run.sh`: one suite, with JUnit output.
- `smoke.py`: the `stack` smoke.
- `report.py`: the table and redaction.
- `meter.py`: the spend meter.
- `gateway.py`: Bifrost's config and route check.
- `runs_launch.sh`: agent-runs' launcher for the feature suite.
