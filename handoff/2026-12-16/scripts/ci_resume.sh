#!/bin/bash
# The local copy of CI (/tmp/claude-0/ci/ci_local.sh), resumable: a step that passed for this
# commit is not run again (build/ci-done/<sha>/<step>), so a container restart costs one step.
# usage: ci_resume.sh <checkout> [shards-at-once]
set -u
C=${1:?checkout}; N=${2:-3}; cd "$C" || exit 2
sha=$(git rev-parse --short=8 HEAD); L=build/ci-local; D=build/ci-done/$sha; mkdir -p "$L" "$D"
[ -e .venv ] || ln -s /home/user/agent-harness/.venv .venv
export PATH=$HOME/.kimi-code-npm/bin:/home/user/agent-harness/.venv/bin:$PATH
export PYTHONPATH="$C/src:$C" TEST_SHARDS=6 KIMI_DISABLE_TELEMETRY=1 KIMI_CODE_NO_AUTO_UPDATE=1
fail=0
step() { n=$1; shift; [ -e "$D/$n" ] && { echo "PASS $n (earlier)"; return 0; }
  if "$@" > "$L/$n.log" 2>&1; then touch "$D/$n"; echo "PASS $n $(date -u +%H:%M)"; else echo "FAIL $n (see $C/$L/$n.log) $(date -u +%H:%M)"; fail=1; fi; }
shard() { make test-shard SHARD=$1/$TEST_SHARDS PYTEST="timeout -s ABRT 40m .venv/bin/python -X faulthandler -m pytest"; }
echo "== ci_resume $sha start $(date -u +%H:%M)"
step lint make lint
step typecheck make typings typecheck
step shards-check make test-shards-check
step docs-check make docs-check
step dist-check make dist-check
i=1; while [ $i -le $TEST_SHARDS ]; do
  pids=(); for k in $(seq $i $((i+N-1))); do [ $k -le $TEST_SHARDS ] && { step shard-$k shard $k & pids+=($!); }; done
  for p in "${pids[@]}"; do wait $p; done; i=$((i+N))
done
for k in $(seq 1 $TEST_SHARDS); do [ -e "$D/shard-$k" ] || fail=1; done
grep -hE "^(FAILED|ERROR) " $L/shard-*.log 2>/dev/null | sort -u | cut -c1-220 | head -40
if [ $fail = 0 ]; then step coverage-gate make coverage-gate; else echo "SKIP coverage-gate (a shard failed)"; fi
step examples make examples
step matrix make matrix
step matrix-models make matrix-models
for s in lint typecheck shards-check docs-check dist-check shard-1 shard-2 shard-3 shard-4 shard-5 shard-6 coverage-gate examples matrix matrix-models; do [ -e "$D/$s" ] || { echo "NOT PASSED $s"; fail=1; }; done
echo "CI_LOCAL_DONE $sha fail=$fail $(date -u +%H:%M)"
