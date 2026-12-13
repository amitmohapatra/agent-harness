#!/bin/bash
# usage: run_complex.sh <arm> <cap-usd> [cases|-] [extra runner flags...]
#   arm: react react-deep langgraph graph deepagents openai openai-sandbox claude kimi
#   cases: the runner's --cases value ("-" or empty: every case)
#   env: TMO (seconds, default 21600), NAME (output name suffix), MAXSTEPS (--max-steps, default
#        12; skill_tables 60), SCRIPTED=1 (the scripted model, no key, no network; refused for
#        claude), SBX_LOCAL=1 (with SCRIPTED, arm openai-sandbox: the SDK's Unix-local sandbox,
#        no Docker), KIMI_BIN_OVERRIDE (a Kimi binary in 2.8.1-2.8.x), EXPECT_SHA (ready_out)
# claude and kimi: one process per case, each in its own CLI folders (common.sh drive).
# Writes $A/out/<suite>-<arm>[-NAME]/, logs to $A/log/<suite>-<arm>[-NAME].log, appends
# "<suite> <arm> exit <code> <utc>" to $A/status. Detach with: setsid nohup run_complex.sh ... &
set -u
source ${A2A_HOME:?set A2A_HOME}/bin/common.sh
suite=complex
arm=${1:?arm}; cap=${2:?cap in USD}; cases=${3:-}; shift; shift; [ $# -gt 0 ] && shift
[ "$cases" = "-" ] && cases=""
av=$(arm_of "$arm") || exit 2
adapter=${av% *}; variant=${av#* }
name=$suite-$arm${NAME:+-$NAME}
O=$A/out/$name; R=$A/run/$name; LOG=$A/log/$name.log
mkdir -p "$O" "$R" "$A/log" "$A/pids"; echo $$ > "$A/pids/$name.pid"
tmo=${TMO:-21600}; steps=${MAXSTEPS:-12}
KO="${KIMI_BIN_OVERRIDE:-}"; SC="${SCRIPTED:-}"; SBX="${SBX_LOCAL:-}"
[ -n "$SC" ] && [ "$adapter" = claude ] && { echo "refused: no scripted claude" | tee -a "$LOG"; exit 3; }
ready_out "$O" >> "$LOG" 2>&1 || { echo "$suite $arm exit 2 $(utc) refused: out folder (see $LOG)" >> "$A/status"; exit 2; }

go() {  # <cases> <cap> <seconds> [flags...]
  local cases=$1 cap=$2 secs=$3; shift 3
  (
    strip_env
    private_dirs "$R"
    KIMI_BIN_OVERRIDE="$KO"
    if [ -z "$SC" ]; then
      K="$(cat ${A2A_KEYFILE:?set A2A_KEYFILE})"
      route_env "$adapter"
      unset K
      M=(--model "$MODEL")
    else
      [ "$adapter" = kimi ] && export KIMI_BIN="${KIMI_BIN_OVERRIDE:-$KIMI_BIN_DEFAULT}"
      M=(--scripted)
      # scripted: no /opt/node22/bin on PATH (it holds the real claude CLI); node for Kimi from kimibin
      export PATH=${A2A_KIMI_PATH:-/home/user/kimibin}:$CODE/.venv/bin:/usr/local/bin:/usr/bin:/bin
      # the SDK's Unix-local sandbox in place of Docker: allowed under --scripted only
      [ "$variant" = sandbox-agent ] && [ -n "$SBX" ] && export TRELLIS_BENCH_SANDBOX_CLIENT=unix-local
    fi
    cd "$CODE" || exit 9
    exec timeout -k 60 "$secs" "$PY" -m benchmark.cost.complex "${M[@]}" --adapter "$adapter" --variant "$variant" --history thread --max-steps "$steps" --max-usd "$cap" ${cases:+--cases "$cases"} --out "$O/run" "$@"
  ) >> "$LOG" 2>&1
}

echo "== $name start $(utc) load $(load) cap $cap steps $steps cases [${cases:-all}] pid $$" >> "$LOG"
echo "$name start $(utc) $(load)" >> "$A/load.txt"
drive "$suite" "$arm" "$adapter" "$cases" "$cap" "$tmo" "$@"
rc=$?
echo "== $name end $(utc) load $(load) exit $rc" >> "$LOG"
echo "$name end $(utc) $(load)" >> "$A/load.txt"
echo "$suite $arm exit $rc $(utc) sha $(sha) name $name" >> "$A/status"
exit $rc
