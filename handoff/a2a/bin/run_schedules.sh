#!/bin/bash
# usage: run_schedules.sh <arm> <cap-usd> [cases|-] [extra runner flags...]
#   arm: react react-deep langgraph graph deepagents openai claude kimi
#   cases: the runner's --cases value ("-" or empty: $(cat $A/bin/schedules_off_cases.txt))
#   env: TMO (seconds, default 14400), NAME (output name suffix), SCRIPTED=1 (complex only:
#        the scripted model, no key, no network), KIMI_BIN_OVERRIDE (a Kimi binary in 2.8.1-2.8.x)
# claude and kimi: one process per case, each in its own CLI folders (common.sh drive),
# given the cap the earlier cases left (percase.py left).
# Writes $A/out/<suite>-<arm>[-NAME]/, logs to $A/log/<suite>-<arm>[-NAME].log, appends
# "<suite> <arm> exit <code> <utc>" to $A/status. Detach with: setsid nohup run_schedules.sh ... &
set -u
source ${A2A_HOME:?set A2A_HOME}/bin/common.sh
suite=schedules
arm=${1:?arm}; cap=${2:?cap in USD}; cases=${3:-}; shift; shift; [ $# -gt 0 ] && shift
[ "$cases" = "-" ] && cases=""
[ -z "$cases" ] && cases="$(cat $A/bin/schedules_off_cases.txt)"
set -- "$@"
av=$(arm_of "$arm") || exit 2
adapter=${av% *}; variant=${av#* }
name=$suite-$arm${NAME:+-$NAME}
O=$A/out/$name; R=$A/run/$name; LOG=$A/log/$name.log
mkdir -p "$O" "$R" "$A/log" "$A/pids"; echo $$ > "$A/pids/$name.pid"
ready_out "$O" >> "$LOG" 2>&1 || { echo "$suite $arm exit 2 $(utc) refused: out folder (see $LOG)" >> "$A/status"; exit 2; }
tmo=${TMO:-14400}
KO="${KIMI_BIN_OVERRIDE:-}"; SC="${SCRIPTED:-}"
[ -n "${SCRIPTED:-}" ] && { echo "schedules has no --scripted"; exit 2; }
case ",$cases," in *,why-failing,*|*,fail-count,*|*,last-run,*|*,still-on-failed,*|*,why-paused-failed,*|*,next-run-paused,*) echo "refused: a memory-on schedules case in --cases"; exit 2;; esac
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
      [ "$adapter" = claude ] && { echo "refused: no scripted claude" ; exit 3; }
      [ "$adapter" = kimi ] && export KIMI_BIN="${KIMI_BIN_OVERRIDE:-$KIMI_BIN_DEFAULT}"
      M=(--scripted)
    fi
    cd "$CODE" || exit 9
    exec timeout -k 60 "$secs" "$PY" -m benchmark.cost.schedules "${M[@]}" --adapter "$adapter" --variant "$variant" --repeats 1 --max-usd "$cap" --cases "$cases" --out "$O/run" "$@"
  ) >> "$LOG" 2>&1
}

echo "== $name start $(utc) load $(load) cap $cap cases [${cases:-all}] pid $$" >> "$LOG"
echo "$name start $(utc) $(load)" >> "$A/load.txt"
drive "$suite" "$arm" "$adapter" "$cases" "$cap" "$tmo" "$@"
rc=$?
echo "== $name end $(utc) load $(load) exit $rc" >> "$LOG"
echo "$name end $(utc) $(load)" >> "$A/load.txt"
echo "$suite $arm exit $rc $(utc) sha $(sha) name $name" >> "$A/status"
exit $rc
