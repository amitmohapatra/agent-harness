#!/bin/bash
# usage: batch.sh <suite> <cases|-> react:C langgraph:C claude:C graph:C react-deep:C kimi:C deepagents:C openai:C [openai-sandbox:C]
# Three waves: (react, langgraph, claude), (graph, react-deep, kimi), (deepagents, openai, openai-sandbox).
# Starts only when 48 - ledger >= the sum of the caps given. Stops before the next wave when a
# wave had a problem other than provider failures. env as wave.sh (NAME, RUNNER_FLAGS, LIMIT=48).
A=${A2A_HOME:?set A2A_HOME}
CODE=${CHECKOUT:?set CHECKOUT}
suite=$1; cases=$2; shift 2
declare -A cap; sum=0
for ac in "$@"; do cap[${ac%%:*}]=${ac#*:}; done
sum=$(for ac in "$@"; do echo "${ac#*:}"; done | paste -sd+ | bc)
PY=${A2A_PY:-$CODE/.venv/bin/python}
spent=$(cd "$CODE" && CHECKOUT=$CODE PYTHONDONTWRITEBYTECODE=1 $PY "$A/bin/ledger.py" --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["total"])')
room=$(echo "${LIMIT:-48} - $spent" | bc -l)
echo "batch $suite ${NAME:-} caps $sum spent $spent room $room $(date -u +%FT%TZ)" | tee -a "$A/waves.txt"
if [ "$(echo "$room < $sum" | bc -l)" = 1 ]; then echo "HEADROOM: $room < $sum: not started" | tee -a "$A/waves.txt"; exit 10; fi
worst=0
for wave in "react langgraph claude" "graph react-deep kimi" "deepagents openai openai-sandbox"; do
  args=(); for arm in $wave; do [ -n "${cap[$arm]:-}" ] && args+=("$arm:${cap[$arm]}"); done
  [ ${#args[@]} -eq 0 ] && continue
  "$A/bin/wave.sh" "$suite" "$cases" "${args[@]}"; c=$?
  echo "wave [${args[*]}] exit $c" | tee -a "$A/waves.txt"
  [ $c -gt $worst ] && worst=$c
  if [ $c -ge 5 ]; then echo "STOPPED after wave: exit $c" | tee -a "$A/waves.txt"; break; fi
done
(cd "$CODE" && CHECKOUT=$CODE PYTHONDONTWRITEBYTECODE=1 $PY "$A/bin/report.py" >/dev/null && "$A/bin/keep.sh" >/dev/null)
echo "batch $suite ${NAME:-} end exit $worst $(date -u +%FT%TZ)" | tee -a "$A/waves.txt"
exit $worst
