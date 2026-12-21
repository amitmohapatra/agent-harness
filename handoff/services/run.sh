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
  diag)
    # the failures the logs could not classify (scratchpad ANALYSIS.md groups C D E F K L M), with
    # diag_plugin.py printing what each needs; one engine where every engine failed alike
    . "$SVC_HOME/suite.env"
    case $shard in
      live) marker=live; ids=(
        "tests/live/test_live_frameworks.py::test_a_target_runs_with_memory_and_tools[openai_agents]"                        # C
        "tests/live/test_live_assistant_behaviour.py::test_in_two_hours_every_weekday_and_tell_me_when_are_three_shapes_of_schedule[react]"     # D weekdays
        "tests/live/test_live_assistant_behaviour.py::test_in_two_hours_every_weekday_and_tell_me_when_are_three_shapes_of_schedule[function]"  # D condition
        "tests/live/test_live_workflows.py::test_a_skill_leads_a_months_close_through_its_steps_and_its_branch[react]"      # E failing
        "tests/live/test_live_workflows.py::test_a_skill_leads_a_months_close_through_its_steps_and_its_branch[langgraph]"  # E passing, for contrast
        "tests/live/test_live_workflows.py::test_what_a_user_said_in_one_run_decides_anothers_result_and_no_other_users[middleware]"  # F
        "tests/live/test_live_composition.py::test_a_run_without_memory_leaves_no_record_in_memory"                          # K
        "tests/live/test_live_assistant_behaviour.py::test_claude_codes_plan_mode_writes_nothing_until_its_plan_is_approved[claude_agent_sdk]"  # L
      ) ;;
      features) marker=features; ids=(
        "tests/features/test_mem_beliefs.py::test_facts_are_consolidated_into_cited_beliefs_once"                            # M
      ) ;;
      *) echo "run.sh diag live|features" >&2; exit 2 ;;
    esac
    PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python -m pytest -m "$marker" -p diag_plugin \
      -p no:cacheprovider -vv -s --tb=long -rA --log-level=INFO --junitxml="$SVC_OUT/diag-$shard.xml" \
      "${ids[@]}" "${extra[@]}" 2>&1 | "$HARNESS/.venv/bin/python" "$HERE/report.py" redact
    exit "${PIPESTATUS[0]}" ;;
  *) echo "run.sh live [i/n] | features | scenarios | diag live|features" >&2; exit 2 ;;
esac
