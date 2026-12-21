#!/usr/bin/env bash
# svc.sh prepare | up <suite> | health | logs | down
#
# The real services the agent-harness suites run against (handoff/services/README.md):
#   PostgreSQL 16 (a container, or SVC_PG=external: one already on SVC_PG_PORT, user postgres,
#   trust), and agent-harness's own scripts/scenarios/stack.sh for Redis, the memory service
#   (API and job worker in one process, its frozen local models) and agent-runs (API and
#   ticker), migrated and onboarded with keys made for the job; then per suite:
#     features   agent-runs' second API replica, its ticker with a retention, a key of user:alice
#     live/stack the MCP fixture servers, the spend meter, the Bifrost gateway (Docker image)
#     live       also a GCS emulator and the sandbox data image
# Every key is made here, written to files of mode 600 and masked in the job log; none is
# printed. The model key (ANTHROPIC_API_KEY) reaches the gateway's container alone.
#
# Settings: HARNESS (agent-harness checkout; default ../../agent-harness from this file's
# repository), SVC_HOME (default $RUNNER_TEMP/svc, else /var/tmp/svc), SVC_PG (docker |
# external), SVC_PG_PORT (5432), SVC_CAP (the job's model spend cap, USD; default 5),
# SVC_LOCAL=1 (a machine without Docker: the gateway and the Docker parts are left out, said).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${HARNESS:=$(cd "$HERE/../../.." && pwd)/agent-harness}"
WS=$(cd "$HARNESS/.." && pwd)
: "${SVC_HOME:=${RUNNER_TEMP:-/var/tmp}/svc}" "${SVC_PG:=docker}" "${SVC_PG_PORT:=5432}"
: "${SVC_CAP:=5}" "${SVC_LOCAL:=0}"
: "${SVC_BIFROST_IMAGE:=maximhq/bifrost:v2.5.1}" "${SVC_GCS_IMAGE:=fsouza/fake-gcs-server:1.52.2}"
PY=$HARNESS/.venv/bin/python
MEM_PY=$WS/agent-memory-service/.venv/bin/python
RUNS_PY=$WS/agent-runs/.venv/bin/python
MEM_PORT=18380 RUNS_PORT=18390 RUNS_PORT_2=18391 REDIS_PORT=56380
GW_PORT=18080 METER_PORT=18099 MCP_PORT=18500 GCS_PORT=4443
ENVF=$SVC_HOME/suite.env
mkdir -p "$SVC_HOME"/{logs,run,gateway}

say() { printf '%s\n' "$*"; }
mask() { [ -n "${GITHUB_ACTIONS:-}" ] && [ -n "$1" ] && printf '::add-mask::%s\n' "$1"; return 0; }
fail() { say "::error::$*"; exit 1; }
have_docker() { [ "$SVC_LOCAL" != 1 ] && docker info >/dev/null 2>&1; }
code() { curl -s --noproxy '*' -o /dev/null -w '%{http_code}' --max-time 5 "$1" 2>/dev/null || true; }
launch() { local name=$1; shift; setsid nohup "$@" >> "$SVC_HOME/logs/$name.log" 2>&1 < /dev/null & echo $! > "$SVC_HOME/run/$name.pid"; }
wait_for() {  # wait_for <name> <url> <seconds>
  local i
  for ((i = 0; i < $3; i++)); do [ "$(code "$2")" = 200 ] && { say "  $1 up after ${i}s"; return 0; }; sleep 1; done
  say "::error::$1 did not answer 200 at $2 in $3s; its log:"; "$0" logs "$1"; return 1
}
# the stack's settings, as agent-harness's scripts/scenarios/stack.sh reads them
stack_env() {
  export SCEN_HOME=$SVC_HOME/stack SCEN_PG_PORT=$SVC_PG_PORT SCEN_REDIS_PORT=$REDIS_PORT
  export SCEN_MEM_PORT=$MEM_PORT SCEN_RUNS_PORT=$RUNS_PORT SCEN_TENANT=${1:-live}
  export SCEN_MEM_ROOT=$WS/agent-memory-service SCEN_RUNS_ROOT=$WS/agent-runs
  export SCEN_CONTRACTS=$WS/agent-contracts/src SCEN_BIFROST=$WS/bifrost-sdk/src
  export SCEN_SVC_PY=$MEM_PY SCEN_RUNS_PY=$RUNS_PY SCEN_PY=$PY
  export SCEN_MODELS=$WS/agent-memory-service/models SCEN_DB_MEM=svc_memory SCEN_DB_RUNS=svc_runs
}

prepare() {  # the services' own environments (the harness's is .github/actions/setup's)
  set -e
  # as each repository's own setup makes them (memory: make setup's vendor + sync --all-extras)
  (cd "$WS/agent-memory-service" && make vendor && uv sync -q --all-extras --python 3.12)
  (cd "$WS/agent-runs" && uv sync -q --python 3.12)
  # the frozen embedding, NLI and late-interaction models and docling's (from Hugging Face; the
  # service never downloads at runtime). Kept by the workflow's cache between jobs.
  (cd "$WS/agent-memory-service" && .venv/bin/python -m memory_service.tools.download_models)
  du -sh "$WS/agent-memory-service/models"
}

postgres() {
  if [ "$SVC_PG" = docker ]; then
    docker rm -f svc-pg >/dev/null 2>&1
    # max_connections: the memory process takes 56, each agent-runs process its pool, the tests theirs
    docker run -d --name svc-pg -p "127.0.0.1:$SVC_PG_PORT:5432" -e POSTGRES_HOST_AUTH_METHOD=trust \
      postgres:16 -c max_connections=400 >/dev/null || fail "PostgreSQL's container did not start"
  fi
  local i; for ((i = 0; i < 60; i++)); do pg_isready -q -h 127.0.0.1 -p "$SVC_PG_PORT" && break; sleep 1; done
  # the image's entrypoint restarts the server once after initdb: ask twice
  sleep 2; pg_isready -q -h 127.0.0.1 -p "$SVC_PG_PORT" || fail "no PostgreSQL on 127.0.0.1:$SVC_PG_PORT"
  say "  PostgreSQL $(psql -h 127.0.0.1 -p "$SVC_PG_PORT" -U postgres -qAt -c 'show server_version') on :$SVC_PG_PORT"
}

gateway() {  # the MCP fixture servers, the meter, Bifrost
  launch mcp env -C "$HARNESS" "$PY" -m tests.live.mcp_fixture "http://127.0.0.1:$MCP_PORT/mcp"
  local dump=()  # SVC_METER_DUMP=1 (the diag suite): every model request's body kept for diag_plugin.py
  [ "${SVC_METER_DUMP:-0}" = 1 ] && { mkdir -p "$SVC_HOME/requests"; dump=(--dump "$SVC_HOME/requests"); }
  launch meter "$PY" "$HERE/meter.py" --port "$METER_PORT" --ledger "$SVC_HOME/meter.jsonl" --cap "$SVC_CAP" "${dump[@]}"
  sleep 2
  local g=$SVC_HOME/gateway
  "$PY" "$HERE/gateway.py" config "$g" --meter-port "$METER_PORT" --mcp-url "http://127.0.0.1:$MCP_PORT/mcp" ||
    fail "the gateway's config was not written"
  . "$g/gateway.env"; mask "$BIFROST_CI_VK"
  if ! have_docker; then say "  NO DOCKER here: the Bifrost gateway is not started (a CI job has Docker)"; return 0; fi
  [ -n "${ANTHROPIC_API_KEY:-}" ] || fail "ANTHROPIC_API_KEY (the repository secret) is not set for the gateway"
  docker rm -f svc-bifrost >/dev/null 2>&1
  chmod 700 "$g"
  docker run -d --name svc-bifrost --network host --user "$(id -u):$(id -g)" \
    -e APP_PORT=$GW_PORT -e APP_HOST=127.0.0.1 -e LOG_STYLE=pretty -e ANTHROPIC_API_KEY \
    -v "$g:/app/data" "$SVC_BIFROST_IMAGE" >/dev/null || fail "the Bifrost container did not start"
  wait_for bifrost "http://127.0.0.1:$GW_PORT/health" 90 || exit 1
  say "  Bifrost $(curl -s --noproxy '*' "http://127.0.0.1:$GW_PORT/api/version" | head -c 80)"
  say "  its management routes, with no credential (the suite reads them so):"
  "$PY" "$HERE/gateway.py" check "http://127.0.0.1:$GW_PORT" || fail "a management route the live suite uses is closed"
}

live_extras() {  # Docker parts of the live suite: a GCS emulator, the sandbox data image
  have_docker || { say "  NO DOCKER here: no GCS emulator, no sandbox data image"; return 0; }
  docker rm -f svc-gcs >/dev/null 2>&1
  docker run -d --name svc-gcs -p "127.0.0.1:$GCS_PORT:4443" "$SVC_GCS_IMAGE" -scheme http \
    -public-host "127.0.0.1:$GCS_PORT" >/dev/null || fail "the GCS emulator did not start"
  wait_for gcs "http://127.0.0.1:$GCS_PORT/storage/v1/b" 60 || exit 1
  docker build -q -t trellis-sandbox-data "$HARNESS/tests/live/sandbox-data" >/dev/null ||
    fail "the sandbox data image (tests/live/sandbox-data) did not build"
  say "  sandbox data image trellis-sandbox-data built"
}

up() {
  local suite=${1:?suite} tenant
  case $suite in features) tenant=feat ;; scenarios) tenant=scen ;; *) tenant=live ;; esac
  say "== PostgreSQL"; postgres
  stack_env "$tenant"
  say "== memory service, agent-runs, Redis (agent-harness scripts/scenarios/stack.sh reset; tenant $tenant)"
  if ! "$HARNESS/scripts/scenarios/stack.sh" reset; then
    say "::error::the stack did not start"; "$0" logs; exit 1
  fi
  . "$SCEN_HOME/keys.env"
  for v in "$SCEN_BOOTSTRAP_KEY" "$SCEN_ADMIN_KEY" "$SCEN_KEY" "$SCEN_ADMIN_KEY2" "$SCEN_KEY2"; do mask "$v"; done
  [ "$(code "http://127.0.0.1:$MEM_PORT/health/live")" = 200 ] || { "$0" logs; fail "the memory service is not up"; }
  [ "$(code "http://127.0.0.1:$RUNS_PORT/health/live")" = 200 ] || { "$0" logs; fail "agent-runs is not up"; }
  local common=(
    "SVC_TENANT=$tenant" "MEMORY_URL=http://127.0.0.1:$MEM_PORT" "RUNS_URL=http://127.0.0.1:$RUNS_PORT"
    "TRELLIS_API_KEY=$SCEN_KEY" "TRELLIS_ADMIN_KEY=$SCEN_ADMIN_KEY" "TRELLIS_API_KEY_OTHER=$SCEN_KEY2"
    "TRELLIS_MEMORY_OPENAPI=$WS/agent-memory-service/docs/openapi.json"
    "TRELLIS_RUNS_OPENAPI=$WS/agent-runs/docs/openapi.json")
  local more=()
  case $suite in
    features)
      say "== agent-runs' second replica, its ticker with a retention, user:alice's key"
      "$HARNESS/scripts/scenarios/stack.sh" stop-one runs-ticker
      launch runs-ticker-ret "$HERE/runs_launch.sh" ticker
      launch runs-api-2 "$HERE/runs_launch.sh" api "$RUNS_PORT_2"
      wait_for runs-api-2 "http://127.0.0.1:$RUNS_PORT_2/health/live" 60 || exit 1
      local alice
      alice=$(env -i PATH=/usr/bin:/bin NO_PROXY='*' ADMIN="$SCEN_ADMIN_KEY" URL="http://127.0.0.1:$MEM_PORT" \
        PYTHONPATH="$WS/agent-memory-service/sdk/python/src:$WS/agent-contracts/src" "$MEM_PY" -c '
import asyncio, os
from trellis.memory import MemoryClient
async def main():
    async with MemoryClient(os.environ["URL"], api_key=os.environ["ADMIN"]) as admin:
        made = await admin.administer("feat").keys.issue("service", "feat-alice", may_act_as=["user:alice"])
    print(made.token)
asyncio.run(main())') || fail "user:alice's key was not issued"
      mask "$alice"
      more=("FEAT_RUNS_URL_2=http://127.0.0.1:$RUNS_PORT_2" "FEAT_KEY_ALICE=$alice"
        "FEAT_PLATFORM_KEY=$SCEN_BOOTSTRAP_KEY"
        "FEAT_MEMORY_DSN=postgresql://postgres@127.0.0.1:$SVC_PG_PORT/$SCEN_DB_MEM"
        "FEAT_RUNS_DSN=postgresql://postgres@127.0.0.1:$SVC_PG_PORT/$SCEN_DB_RUNS"
        "FEAT_RUNS_LAUNCH=$HERE/runs_launch.sh"
        "SCEN_HOME=$SCEN_HOME" "SCEN_PG_PORT=$SVC_PG_PORT" "SCEN_MEM_PORT=$MEM_PORT"
        "SCEN_RUNS_ROOT=$SCEN_RUNS_ROOT" "SCEN_CONTRACTS=$SCEN_CONTRACTS" "SCEN_RUNS_PY=$RUNS_PY"
        "SCEN_DB_RUNS=$SCEN_DB_RUNS") ;;
    live|stack)
      say "== MCP fixture servers, spend meter (cap \$$SVC_CAP), Bifrost gateway"
      gateway
      [ "$suite" = live ] && { say "== GCS emulator, sandbox data image"; live_extras; }
      more=("LLM_GATEWAY=bifrost" "LLM_BASE_URL=http://127.0.0.1:$GW_PORT/v1" "LLM_API_KEY=$BIFROST_CI_VK"
        "TRELLIS_LIVE_MODEL=anthropic/claude-haiku-5-5"
        "TRELLIS_LIVE_MCP_URL=http://127.0.0.1:$MCP_PORT/mcp"
        "SANDBOX_DATA_IMAGE=trellis-sandbox-data"
        "STORAGE_EMULATOR_HOST=http://127.0.0.1:$GCS_PORT"
        "TRELLIS_LIVE_POSTGRES=postgresql://postgres@127.0.0.1:$SVC_PG_PORT/postgres"
        "TRELLIS_LIVE_RUNS_PYTHON=$RUNS_PY") ;;
  esac
  (umask 077; : > "$ENVF"; for kv in "${common[@]}" "${more[@]}"; do printf 'export %q\n' "$kv" >> "$ENVF"; done)
  echo "$suite" > "$SVC_HOME/suite"
  say "== the suite's environment ($ENVF; values of keys not shown)"
  sed -E 's/^export //; s/(KEY[A-Z_0-9]*=).*/\1<set>/' "$ENVF" | sed 's/^/  /'
}

health() {
  printf '%-14s %-6s %s\n' service status where
  row() { printf '%-14s %-6s %s\n' "$1" "$2" "$3"; }
  row postgres "$(pg_isready -q -h 127.0.0.1 -p "$SVC_PG_PORT" && echo ok || echo DOWN)" "127.0.0.1:$SVC_PG_PORT"
  row redis "$(redis-cli -p $REDIS_PORT ping 2>/dev/null | grep -q PONG && echo ok || echo DOWN)" ":$REDIS_PORT"
  row memory "$(code "http://127.0.0.1:$MEM_PORT/health/ready")" "http://127.0.0.1:$MEM_PORT/health/ready"
  row agent-runs "$(code "http://127.0.0.1:$RUNS_PORT/health/ready")" "http://127.0.0.1:$RUNS_PORT/health/ready"
  [ -f "$SVC_HOME/run/runs-api-2.pid" ] &&
    row agent-runs-2 "$(code "http://127.0.0.1:$RUNS_PORT_2/health/ready")" "http://127.0.0.1:$RUNS_PORT_2/health/ready"
  [ -f "$SVC_HOME/run/meter.pid" ] && {
    row mcp-fixture "$(code "http://127.0.0.1:$MCP_PORT/")" "http://127.0.0.1:$MCP_PORT/mcp (any answer but 000 is up)"
    row meter "$(kill -0 "$(cat "$SVC_HOME/run/meter.pid")" 2>/dev/null && echo ok || echo DOWN)" "127.0.0.1:$METER_PORT -> api.anthropic.com"
    row bifrost "$(code "http://127.0.0.1:$GW_PORT/health")" "http://127.0.0.1:$GW_PORT/health"; }
  docker ps --format '{{.Names}}' 2>/dev/null | grep -q svc-gcs &&
    row gcs-emulator "$(code "http://127.0.0.1:$GCS_PORT/storage/v1/b")" "http://127.0.0.1:$GCS_PORT"
  return 0
}

logs() {  # logs [name]: the last lines of each service's log, keys redacted
  local lines=${SVC_LOG_LINES:-60} f
  for f in "$SVC_HOME"/stack/logs/*.log "$SVC_HOME"/logs/*.log; do
    [ -f "$f" ] || continue
    [ -n "${1:-}" ] && [[ $(basename "$f" .log) != "$1"* ]] && continue
    say "----- $(basename "$f") (last $lines lines)"; tail -n "$lines" "$f" | "$PY" "$HERE/report.py" redact
  done
  if have_docker; then
    for c in svc-bifrost svc-pg svc-gcs; do
      [ -n "${1:-}" ] && [[ $c != "svc-$1"* ]] && continue
      docker ps -a --format '{{.Names}}' | grep -qx "$c" || continue
      say "----- docker logs $c (last $lines lines)"; docker logs --tail "$lines" "$c" 2>&1 | "$PY" "$HERE/report.py" redact
    done
  fi
}

down() {
  stack_env; "$HARNESS/scripts/scenarios/stack.sh" stop >/dev/null 2>&1
  local p; for p in "$SVC_HOME"/run/*.pid; do [ -f "$p" ] && kill "$(cat "$p")" 2>/dev/null; rm -f "$p"; done
  have_docker && docker rm -f svc-bifrost svc-gcs svc-pg >/dev/null 2>&1
  return 0
}

case "${1:-}" in
  prepare) prepare ;;
  up) up "${2:-}" ;;
  health) health ;;
  logs) stack_env; logs "${2:-}" ;;
  down) down ;;
  *) echo "svc.sh prepare | up <stack|live|features|scenarios> | health | logs [name] | down" >&2; exit 2 ;;
esac
