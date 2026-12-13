#!/bin/bash
# usage: wave.sh <suite> <cases|-> arm:cap [arm:cap [arm:cap]]   (at most 3; never claude with kimi)
# env: SCRIPTED=1 with STOP_SCRIPTED_OK=1 (a free dry run past $A/STOP), NAME (out name suffix), RUNNER_FLAGS (extra runner flags, e.g. --rerun-provider-failed),
#      EXPECT_SHA (required: the checkout's commit), WAIT (seconds per process, default 30000),
#      PREFIX (default r2-: NAME must start with it, so no earlier round's folder is resumed),
#      MAXSTEPS (complex --max-steps), CHECKOUT (the checkout the runners, accept and ledger use)
# After the wave: each process's run.jsonl (and run.replaced.jsonl) gzipped once accepted, as its
# requests are when it ends; the launchers unzip them before a relaunch (common.sh ready_out).
# Refuses to start on $A/STOP, a moved checkout, or under 600 MB free. Never kills anything: a run
# ends through its cap or its launcher's timeout. Exit: 0 accepted, 4 provider failures only,
# 5 another problem, 6 a process outlived WAIT, 7 stop file, 8 checkout moved, 9 disk.
A=${A2A_HOME:?set A2A_HOME}
CODE=${CHECKOUT:?set CHECKOUT}
PY=${A2A_PY:-$CODE/.venv/bin/python}
suite=$1; cases=$2; shift 2
[ $# -le 3 ] || { echo "at most 3 processes"; exit 2; }
case " $* " in *" claude:"*" kimi:"*|*" kimi:"*" claude:"*) echo "claude and kimi never together"; exit 2;; esac
# STOP_SCRIPTED_OK=1 lets a free scripted dry run (SCRIPTED=1) past the stop file; nothing else does
if [ -e "$A/STOP" ] && ! { [ "${SCRIPTED:-}" = 1 ] && [ "${STOP_SCRIPTED_OK:-}" = 1 ]; }; then echo "STOP file present"; exit 7; fi
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 8; }
case "${NAME:-}" in "${PREFIX:-r2-}"*) ;; *) echo "NAME '${NAME:-}' does not start with ${PREFIX:-r2-}"; exit 2;; esac
want=$EXPECT_SHA; now=$(git -C $CODE rev-parse --short=8 HEAD)
case "$want" in "$now"*) ;; *) echo "checkout at $now, expected $want"; exit 8;; esac
[ -z "$(git -C $CODE status --porcelain --untracked-files=no)" ] || { echo "checkout $CODE has uncommitted changes"; exit 8; }
free=$(df -Pm "${A2A_DISK:-/home/user}" | awk 'NR==2{print $4}')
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
names=(); alive=(); worst=0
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
  if [ -d "/proc/$pid" ]; then echo "!! $name still running after ${WAIT:-30000}s"; worst=6; alive+=("$name"); continue; fi
  [ -f "$A/out/$name/run.requests.jsonl" ] && gzip -f "$A/out/$name/run.requests.jsonl"
  echo "-- $name done $(date -u +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg)"
done
np=$(pgrep -c -f pytest); l1=$(cut -d' ' -f1 /proc/loadavg)
mark=""; [ "$np" -gt 0 ] && mark=" OUTSIDE-LOAD(pytest=$np at end)"
[ "$(echo "$l1 > 3.0" | bc -l)" = 1 ] && [ $# -ge 3 ] && mark="$mark OUTSIDE-LOAD(load1 $l1 at end)"
echo "$suite ${NAME:-} wave [$arms] end$mark $(date -u +%FT%TZ) load1 $l1 sha $(git -C $CODE rev-parse --short=8 HEAD) free $(df -Pm "${A2A_DISK:-/home/user}" | awk 'NR==2{print $4}')MB" >> "$A/waves.txt"
cd "$CODE"
for ac in "$@"; do
  arm=${ac%%:*}; name=$suite-$arm${NAME:+-$NAME}
  PYTHONDONTWRITEBYTECODE=1 CHECKOUT=$CODE $PY "$A/bin/accept.py" "$name" "$suite" "$arm" "$cases"; c=$?
  [ $c -gt $worst ] && [ $worst -ne 6 ] && worst=$c
done
grep "wave \[$arms\] \(start\|end\)" "$A/waves.txt" | tail -2 | grep -q OUTSIDE && echo "${NAME:-} [$arms] OUTSIDE-LOAD $(date -u +%FT%TZ)" >> "$A/load.txt"
for ac in "$@"; do  # accepted or not, the rows are read gzipped from here on (ledger, keep, report)
  name=$suite-${ac%%:*}${NAME:+-$NAME}
  case " ${alive[*]} " in *" $name "*) echo "!! $name still running: rows not gzipped"; continue;; esac
  for f in run.jsonl run.replaced.jsonl; do [ -f "$A/out/$name/$f" ] && gzip -f "$A/out/$name/$f"; done
done
PYTHONDONTWRITEBYTECODE=1 CHECKOUT=$CODE $PY "$A/bin/ledger.py" | grep -v -- "-smoke" | tail -1
"$A/bin/keep.sh"
# once kept: a CLI arm's per-case folders and its XDG data (the CLIs' config and session folders:
# a cxA wave's 20 MB for claude, 10 MB for kimi; packed about 5x and 60x smaller) packed, each
# under the time it was packed, so a relaunch of the same NAME packs its own beside it
for ac in "$@"; do
  name=$suite-${ac%%:*}${NAME:+-$NAME}; R=$A/run/$name; ts=$(date -u +%Y%m%dT%H%M%SZ)
  case " ${alive[*]} " in *" $name "*) echo "!! $name still running: folders not packed"; continue;; esac
  for d in cases xdg-data; do
    [ -d "$R/$d" ] && [ -n "$(ls -A "$R/$d")" ] || continue
    tar -czf "$R/$d-$ts.tgz" -C "$R" "$d" && rm -rf "$R/$d" || echo "!! $name: $d not packed"
  done
done
echo "free after packing: $(df -Pm "${A2A_DISK:-/home/user}" | awk 'NR==2{print $4}') MB"
exit $worst
