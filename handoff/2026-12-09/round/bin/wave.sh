#!/bin/bash
# usage: wave.sh <suite> <cases|-> arm:cap [arm:cap [arm:cap]]   (at most 3; never claude with kimi)
# env: NAME (out name suffix), RUNNER_FLAGS (extra runner flags, e.g. --rerun-provider-failed),
#      EXPECT_SHA (default 9e182d11), WAIT (seconds per process, default 30000)
# Refuses to start on $A/STOP, a moved checkout, or under 600 MB free. Never kills anything: a run
# ends through its cap or its launcher's timeout. Exit: 0 accepted, 4 provider failures only,
# 5 another problem, 6 a process outlived WAIT, 7 stop file, 8 checkout moved, 9 disk.
A=/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a
CODE=${CHECKOUT:-/home/user/wt-skills}
PY=/home/user/wt-skills/.venv/bin/python
suite=$1; cases=$2; shift 2
[ $# -le 3 ] || { echo "at most 3 processes"; exit 2; }
case " $* " in *" claude:"*" kimi:"*|*" kimi:"*" claude:"*) echo "claude and kimi never together"; exit 2;; esac
[ -e "$A/STOP" ] && { echo "STOP file present"; exit 7; }
want=${EXPECT_SHA:-9e182d11}; now=$(git -C $CODE rev-parse --short=8 HEAD)
[ "$now" = "$want" ] || { echo "checkout at $now, expected $want"; exit 8; }
free=$(df -Pm /home/user | awk 'NR==2{print $4}')
[ "$free" -ge 600 ] || { echo "only $free MB free"; exit 9; }
arms=$(for ac in "$@"; do printf '%s ' "${ac%%:*}"; done)
# outside load: wait (up to 15 min) while pytest runs or the 1-minute load is above 2.0
outside=""
for i in $(seq 1 15); do
  np=$(pgrep -c -f pytest); l1=$(cut -d' ' -f1 /proc/loadavg)
  if [ "$np" -eq 0 ] && [ "$(echo "$l1 <= 2.0" | bc -l)" = 1 ]; then break; fi
  outside="pytest=$np load1=$l1 (waited ${i}m)"
  echo "outside load before $suite ${NAME:-} [$arms]: $outside" >> "$A/waves.txt"
  timeout 60 tail -f /dev/null
done
np=$(pgrep -c -f pytest); l1=$(cut -d' ' -f1 /proc/loadavg)
if [ "$np" -gt 0 ] || [ "$(echo "$l1 > 2.0" | bc -l)" = 1 ]; then outside="started anyway: pytest=$np load1=$l1"; else outside=""; fi
echo "$suite ${NAME:-} wave [$arms] start${outside:+ OUTSIDE-LOAD($outside)} $(date -u +%FT%TZ) load1 $(cut -d' ' -f1 /proc/loadavg) sha $now free ${free}MB" >> "$A/waves.txt"
names=(); worst=0
for ac in "$@"; do
  arm=${ac%%:*}; cap=${ac#*:}; name=$suite-$arm${NAME:+-$NAME}
  rm -f "$A/pids/$name.pid"
  setsid nohup "$A/bin/run_$suite.sh" "$arm" "$cap" "$cases" ${RUNNER_FLAGS:-} >/dev/null 2>&1 < /dev/null &
  names+=("$name")
done
for name in "${names[@]}"; do
  for i in $(seq 1 30); do [ -s "$A/pids/$name.pid" ] && break; timeout 1 tail -f /dev/null; done
  case "$name" in "$suite-kimi"*)
    setsid nohup "$CODE/.venv/bin/python" "$A/bin/kimi_watch.py" "$A/run/$name" "$(cat $A/pids/$name.pid)" >/dev/null 2>&1 < /dev/null & ;;
  esac
done
for name in "${names[@]}"; do
  pid=$(cat "$A/pids/$name.pid")
  timeout "${WAIT:-30000}" tail --pid="$pid" -f /dev/null
  if [ -d "/proc/$pid" ]; then echo "!! $name still running after ${WAIT:-30000}s"; worst=6; continue; fi
  [ -f "$A/out/$name/run.requests.jsonl" ] && gzip -f "$A/out/$name/run.requests.jsonl"
  echo "-- $name done $(date -u +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg)"
done
np=$(pgrep -c -f pytest); l1=$(cut -d' ' -f1 /proc/loadavg)
mark=""; [ "$np" -gt 0 ] && mark=" OUTSIDE-LOAD(pytest=$np at end)"
[ "$(echo "$l1 > 3.0" | bc -l)" = 1 ] && [ $# -ge 3 ] && mark="$mark OUTSIDE-LOAD(load1 $l1 at end)"
echo "$suite ${NAME:-} wave [$arms] end$mark $(date -u +%FT%TZ) load1 $l1 sha $(git -C $CODE rev-parse --short=8 HEAD) free $(df -Pm /home/user | awk 'NR==2{print $4}')MB" >> "$A/waves.txt"
cd /home/user/wt-skills
for ac in "$@"; do
  arm=${ac%%:*}; name=$suite-$arm${NAME:+-$NAME}
  PYTHONDONTWRITEBYTECODE=1 CHECKOUT=$CODE $PY "$A/bin/accept.py" "$name" "$suite" "$arm" "$cases"; c=$?
  [ $c -gt $worst ] && [ $worst -ne 6 ] && worst=$c
done
grep "wave \[$arms\] \(start\|end\)" "$A/waves.txt" | tail -2 | grep -q OUTSIDE && echo "${NAME:-} [$arms] OUTSIDE-LOAD $(date -u +%FT%TZ)" >> "$A/load.txt"
PYTHONDONTWRITEBYTECODE=1 $PY "$A/bin/ledger.py" | grep -v -- "-smoke" | tail -1
"$A/bin/keep.sh"
exit $worst
