#!/usr/bin/env bash
# trigger.sh [trigger.txt]: what one push runs, checked; prints key=value lines for
# $GITHUB_OUTPUT (suite, k, args, shards, jobs: the matrix, cap) or fails naming the bad line.
#
#   suite: stack | live | features | scenarios | all | diag   (required; diag: run.sh's list)
#   k: <expression>        pytest -k, one argument (letters, digits, _ - . [ ] ( ) and spaces)
#   args: <flags>          more pytest flags, split on spaces (letters, digits, _ - . , = : / [ ])
#   shards: <1-8>          the live suite's shards, each a job (default 6)
#   cap: <1-50>            each job's model spend cap in US dollars (default 5)
#   code: <name>           run on main with handoff/2026-12-20/<name>/*.patch applied (default: main)
set -uo pipefail
f=${1:-handoff/services/trigger.txt}
[ -f "$f" ] || { echo "::error::no $f"; exit 1; }
val() { sed -n "s/^$1:[[:space:]]*//p" "$f" | head -1 | sed 's/[[:space:]]*$//'; }
suite=$(val suite); k=$(val k); args=$(val args); shards=$(val shards); cap=$(val cap); code=$(val code)
case "$suite" in stack|live|features|scenarios|all|diag) ;; *)
  echo "::error::trigger.txt: a line 'suite: stack|live|features|scenarios|all|diag' (got '${suite}')"; exit 1;; esac
k_re='^[][A-Za-z0-9_. ()-]+$' args_re='^[][A-Za-z0-9_.,=:/ -]+$'
if [ -n "$k" ] && ! [[ "$k" =~ $k_re ]]; then
  echo "::error::trigger.txt k: letters, digits, _ - . [ ] ( ) and spaces only"; exit 1; fi
if [ -n "$args" ] && ! [[ "$args" =~ $args_re ]]; then
  echo "::error::trigger.txt args: letters, digits, _ - . , = : / [ ] and spaces only"; exit 1; fi
# flags that would change where reports go or what is selected are the workflow's
for word in $args; do case "$word" in --junitxml*|--junit-xml*|-m|--rootdir*|-p|-c|--confcutdir*|-o|--override-ini*)
  echo "::error::trigger.txt args: $word is set by the workflow"; exit 1;; esac; done
if [ -n "$code" ] && ! { [[ "$code" =~ ^[A-Za-z0-9_.-]+$ ]] && ls "$(dirname "$f")/../2026-12-20/$code"/*.patch >/dev/null 2>&1; }; then
  echo "::error::trigger.txt code: a folder of handoff/2026-12-20 that holds patches"; exit 1; fi
shards=${shards:-6}; cap=${cap:-5}
[[ "$shards" =~ ^[1-8]$ ]] || { echo "::error::trigger.txt shards: 1 to 8"; exit 1; }
[[ "$cap" =~ ^[0-9]+$ ]] && [ "$cap" -ge 1 ] && [ "$cap" -le 50 ] || { echo "::error::trigger.txt cap: 1 to 50 (USD)"; exit 1; }
# the jobs: one per suite, the live suite one per shard ("all": every one of them)
live=$(for i in $(seq 1 "$shards"); do printf '{"suite":"live","shard":"%s/%s"},' "$i" "$shards"; done)
case $suite in
  live) jobs="[${live%,}]" ;;
  diag) jobs='[{"suite":"diag","shard":"live"},{"suite":"diag","shard":"features"}]' ;;
  all) jobs="[${live}{\"suite\":\"features\",\"shard\":\"\"},{\"suite\":\"scenarios\",\"shard\":\"\"}]" ;;
  *) jobs="[{\"suite\":\"$suite\",\"shard\":\"\"}]" ;;
esac
echo "suite=$suite"
echo "code=$code"
echo "k=$k"
echo "args=$args"
echo "shards=$shards"
echo "jobs=$jobs"
echo "cap=$cap"
