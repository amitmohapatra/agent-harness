#!/usr/bin/env bash
# runs_launch.sh api <port> | ticker | migrate | downgrade [--|""] <rev>
#
# agent-runs from its sibling checkout, with the environment agent-harness's
# scripts/scenarios/stack.sh gives it (runs()), for the feature suite: its second API replica,
# its ticker with a retention (RUNS__LIMITS__RETENTION_DAYS=30, RUN-11), and the launcher the
# suite's operator tests call (FEAT_RUNS_LAUNCH: tests/features/test_run_ops.py), which sets
#   FT_RATE_PER_MINUTE / FT_RATE_BURST   the replica's tenant budget (RUN-09)
#   FT_DB_RUNS_OVERRIDE                  another database of the same cluster (RUN-13)
# Reads SCEN_HOME SCEN_PG_PORT SCEN_MEM_PORT SCEN_RUNS_ROOT SCEN_CONTRACTS SCEN_RUNS_PY SCEN_DB_RUNS.
set -uo pipefail
: "${SCEN_HOME:?}" "${SCEN_PG_PORT:?}" "${SCEN_MEM_PORT:?}" "${SCEN_RUNS_ROOT:?}" "${SCEN_CONTRACTS:?}"
: "${SCEN_RUNS_PY:?}" "${SCEN_DB_RUNS:?}"
db=${FT_DB_RUNS_OVERRIDE:-$SCEN_DB_RUNS}
w=$SCEN_HOME/runswork; mkdir -p "$w/blob" "$SCEN_HOME/svctmp" "$SCEN_HOME/home"
port=${2:-0}
env=(PATH=/usr/bin:/bin HOME=$SCEN_HOME/home LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  NO_PROXY='*' TMPDIR=$SCEN_HOME/svctmp
  PYTHONPATH="$SCEN_RUNS_ROOT/src:$SCEN_RUNS_ROOT/sdk/python/src:$SCEN_CONTRACTS"
  RUNS__SERVICE__ENVIRONMENT=dev RUNS__SERVICE__HOST=127.0.0.1 RUNS__SERVICE__PORT=$port
  RUNS__SERVICE__WORKERS=1 RUNS__MEMORY__URL=http://127.0.0.1:$SCEN_MEM_PORT
  RUNS__DATABASE__URL="postgresql+psycopg://postgres@127.0.0.1:$SCEN_PG_PORT/$db"
  RUNS__BLOB__ROOT="$w/blob" RUNS__TICKER__HEARTBEAT_FILE="$w/ticker.heartbeat"
  RUNS__OBSERVABILITY__LOG_JSON=false RUNS__LIMITS__RETENTION_DAYS=30
  RUNS__RATE_LIMIT__PER_MINUTE="${FT_RATE_PER_MINUTE:-30000}" RUNS__RATE_LIMIT__BURST="${FT_RATE_BURST:-5000}")
cd "$SCEN_RUNS_ROOT" || exit 1
alembic=$(dirname "$SCEN_RUNS_PY")/alembic
case "${1:-}" in
  api) exec env -i "${env[@]}" "$SCEN_RUNS_PY" -m agent_runs ;;
  ticker) exec env -i "${env[@]}" "$SCEN_RUNS_PY" -m agent_runs.ticker ;;
  migrate) exec env -i "${env[@]}" "$SCEN_RUNS_PY" "$alembic" upgrade head ;;
  downgrade) exec env -i "${env[@]}" "$SCEN_RUNS_PY" "$alembic" downgrade "${@: -1}" ;;
  *) echo "runs_launch.sh api <port> | ticker | migrate | downgrade -- <rev>" >&2; exit 2 ;;
esac
