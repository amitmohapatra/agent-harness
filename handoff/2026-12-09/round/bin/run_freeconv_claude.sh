#!/bin/bash
# freeconv run 2: the Claude cell alone (claude:off, index 9) through the local metering stand-in
# (scratchpad/meter/HANDOFF.txt section 2), on the messages run 1 reworded.
# usage: run_freeconv_claude.sh <run1 name> <job> <cell cap S> [stage flags...]
#   run1 name: the run_freeconv.sh process name of run 1 (e.g. freeconv-react+react-deep+...-full);
#              its $A/run/<run1>/private/messages.json is used, its sha256 recorded first.
#   job: a fresh stand-in job name (one path segment), e.g. a2a-fc-pilot1
#   env: PORT (stand-in port, default 18999), CHECKOUT, TMO, NAME
# Does NOT start the stand-in (its first real call is ordered separately). Refuses to run when
# the stand-in does not answer /_ledger on 127.0.0.1:$PORT or messages.json is missing.
# The key is never read here: the stand-in holds it; this process sends "dummy".
set -u
source /tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a/bin/common.sh
run1=${1:?run1 name}; job=${2:?job}; cap=${3:?cell cap}; shift 3
case "$job" in */*|"") echo "job must be one path segment"; exit 2;; esac
port=${PORT:-18999}
MSG=$A/run/$run1/private/messages.json
[ -s "$MSG" ] || { echo "refused: $MSG missing (freeconv would silently send un-reworded text)"; exit 2; }
curl -s --max-time 5 --noproxy 127.0.0.1 "http://127.0.0.1:$port/_ledger" >/dev/null || { echo "refused: no stand-in on 127.0.0.1:$port"; exit 2; }
name=freeconv-claude${NAME:+-$NAME}
O=$A/out/$name; R=$A/run/$name; LOG=$A/log/$name.log
mkdir -p "$O" "$R/private" "$A/log" "$A/pids"; echo $$ > "$A/pids/$name.pid"
tmo=${TMO:-28800}
sum=$(sha256sum "$MSG" | cut -d' ' -f1)
echo "$name messages.json sha256 $sum (run1 $run1) job $job $(utc)" >> "$A/freeconv-pairing.txt"
echo "== $name start $(utc) load $(load) cap $cap job $job port $port pid $$" >> "$LOG"
echo "$name start $(utc) $(load)" >> "$A/load.txt"
(
  strip_env
  private_dirs "$R"
  export LLM_BASE_URL="http://127.0.0.1:$port/$job/v1" LLM_API_KEY=dummy
  cd "$CODE" || exit 9
  exec timeout -k 60 "$tmo" "$PY" -m benchmark.cost.freeconv --only claude:off --index 9 \
    --model "$MODEL" --max-usd "$cap" --messages "$MSG" \
    --out "$O/run" --private "$R/private/09" "$@"
) >> "$LOG" 2>&1
rc=$?
after=$(sha256sum "$MSG" | cut -d' ' -f1)
[ "$after" = "$sum" ] || echo "!! messages.json changed during run 2" >> "$LOG"
echo "== $name end $(utc) load $(load) exit $rc" >> "$LOG"
echo "$name end $(utc) $(load)" >> "$A/load.txt"
echo "freeconv claude exit $rc $(utc) sha $(sha) name $name" >> "$A/status"
exit $rc
