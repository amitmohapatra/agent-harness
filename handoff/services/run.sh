#!/usr/bin/env bash
# run.sh <suite> [shard i/n]: run one suite against the stack svc.sh brought up, with JUnit
# output in $SVC_OUT (default build/services); reads K (pytest -k) and ARGS (more flags), both
# checked by trigger.sh. The model key is not in this environment: the gateway holds it.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${HARNESS:=$(cd "$HERE/../../.." && pwd)/agent-harness}"
: "${SVC_HOME:=${RUNNER_TEMP:-/var/tmp}/svc}" "${SVC_OUT:=$PWD/build/services}"
export SVC_HOME
suite=$1 shard=${2:-}
mkdir -p "$SVC_OUT"
read -ra extra <<< "${ARGS:-}"
[ -n "${K:-}" ] && extra+=(-k "$K")
unset ANTHROPIC_API_KEY ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN
cd "$HARNESS" || exit 1
case $suite in
  live)
    . "$SVC_HOME/suite.env"
    name=live${shard:+-${shard/\//-of-}}
    # make live-shard / make test-live, with the report where the job reads it
    LIVE_SHARD=$shard .venv/bin/python -m pytest -q -m live -p no:cacheprovider -rfEsxX \
      --junitxml="$SVC_OUT/$name.xml" "${extra[@]}" ;;
  features)
    . "$SVC_HOME/suite.env"
    # make test-features
    .venv/bin/python -m pytest -q -m features tests/features -p no:cacheprovider -rfEsxX \
      --junitxml="$SVC_OUT/features.xml" "${extra[@]}" ;;
  scenarios)
    # make test-scenarios: scripts/scenarios/stack.sh test, against the stack svc.sh started
    export SCEN_HOME=$SVC_HOME/stack SCEN_PG_PORT=${SVC_PG_PORT:-5432} SCEN_DB_MEM=svc_memory SCEN_DB_RUNS=svc_runs
    scripts/scenarios/stack.sh test --junitxml="$SVC_OUT/scenarios.xml" "${extra[@]}" ;;
  *) echo "run.sh live [i/n] | features | scenarios" >&2; exit 2 ;;
esac
