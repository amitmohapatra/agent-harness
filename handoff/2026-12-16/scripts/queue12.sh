#!/bin/bash
# Consolidated run r4: parallel lanes on the consolidated commit. usage: queue5.sh <checkout> <sha8>
# Lanes: F1 react/langgraph/graph, F2 react-deep/deepagents/openai, CLI claude+openai-sandbox then kimi
# (claude and kimi are in ONE lane, one after the other: never together). Up to 8 processes.
export A2A_HOME=/home/user/a2a-handoff/handoff/a2a CHECKOUT=$1 EXPECT_SHA=$2 A2A_PY=/home/user/agent-harness/.venv/bin/python A2A_KEYFILE=/home/user/.a2a_key A2A_SCRATCH=/home/user/a2a-scratch LIMIT=145 LOAD_MAX=7 OUTSIDE_WAIT=2 PREFIX=r10-
export PATH=$(echo $PATH | tr ':' '\n' | grep -v node22 | paste -sd:)
A=$A2A_HOME; S=$A2A_SCRATCH; L=$S/logs/queue.log
docker info >/dev/null 2>&1 || { (setsid nohup dockerd > $S/logs/dockerd.log 2>&1 < /dev/null &); timeout 15 tail -f /dev/null; }
CA=multihop,aggregate,formula,stats,whatif,nodata,conflict,edge,planning,cantdo,ambiguity,cando,multilingual
CB=conversation,explain,freshness,hist_analytics,hist_past,hist_explain,carry
CC=adv_conversation,adv_explain,adv_data,adv_workflow,adv_resource,adv_scenario,adv_files,adv_pipeline,adv_domain
CD=bf_past,bf_analytics,bf_explain,bf_mixed,bf_cantdo,bf_clarify,bf_derive
CE=long_chain,long_data,long_multi,long_flow
room() { local spent; spent=$(cd "$CHECKOUT" && PYTHONDONTWRITEBYTECODE=1 $A2A_PY "$A/bin/ledger.py" --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["total"])'); [ "$(echo "$LIMIT - $spent >= 6" | bc -l)" = 1 ]; }
w() { # w <lane> <tag> <name> <maxsteps|-> <suite> <cases> arm:cap...
  local lane=$1 tag=$2 name=$3 ms=$4; shift 4
  [ -e "$S/QUEUE12_STOP" ] && { echo "QUEUE12_STOP: $lane not starting $tag $(date -u +%T)" >> $L; return 9; }
  room || { echo "HEADROOM under 6 USD: $lane not starting $tag $(date -u +%T)" >> $L; return 9; }
  local suite=$1 cases=$2 kept=() x; shift 2
  for x in "$@"; do grep -q " name $suite-${x%%:*}-$name\$" "$A/status" || kept+=("$x"); done  # an arm that ran this step is not run again
  [ ${#kept[@]} -eq 0 ] && { echo "== $lane $tag done before $(date -u +%T)" >> $L; return 0; }
  set -- "$suite" "$cases" "${kept[@]}"
  echo "== $lane $tag start ${kept[*]%%:*} $(date -u +%T)" >> $L
  if [ "$ms" = - ]; then NAME=$name "$A/bin/wave.sh" "$@" >> $S/logs/q12-$lane-$tag.log 2>&1; else NAME=$name MAXSTEPS=$ms "$A/bin/wave.sh" "$@" >> $S/logs/q12-$lane-$tag.log 2>&1; fi
  echo "== $lane $tag exit $? $(date -u +%T)" >> $L
}
lane() { # lane <id> <kind: f|cli> arms...
  local id=$1 kind=$2; shift 2
  run() { # run <tag> <name> <ms> <suite> <cases> then cap per arm via caps string "arm=cap ..."
    local tag=$1 name=$2 ms=$3 suite=$4 cases=$5 caps=$6 args=() a c
    if [ "$kind" = f ]; then
      for a in "${ARMS[@]}"; do c=$(echo " $caps " | grep -oE " $a=[0-9.]+" | cut -d= -f2); [ -n "$c" ] && args+=("$a:$c"); done
      [ ${#args[@]} -gt 0 ] && w $id $tag $name $ms $suite $cases "${args[@]}"
    else
      args=(); for a in claude openai-sandbox; do c=$(echo " $caps " | grep -oE " $a=[0-9.]+" | cut -d= -f2); [ -n "$c" ] && args+=("$a:$c"); done
      [ ${#args[@]} -gt 0 ] && w $id $tag-a $name $ms $suite $cases "${args[@]}"
      c=$(echo " $caps " | grep -oE " kimi=[0-9.]+" | cut -d= -f2); [ -n "$c" ] && w $id $tag-k $name $ms $suite $cases "kimi:$c"
    fi
  }
  ARMS=("$@")
  if true; then  # (same order on every lane: the core suites first)
    run cxD    r10-cxD  -  complex $CD "react=0.35 langgraph=0.35 claude=0.55 graph=0.70 react-deep=0.40 kimi=0.40 deepagents=0.40 openai=0.75 openai-sandbox=1.09"
    run cxC    r10-cxC  -  complex $CC "react=0.45 langgraph=0.45 claude=0.75 graph=1.30 react-deep=0.50 kimi=0.70 deepagents=0.60 openai=1.30 openai-sandbox=1.89"
    run cxE    r10-cxE  -  complex $CE "react=0.55 langgraph=0.55 claude=0.90 graph=1.30 react-deep=0.60 kimi=0.75 deepagents=0.60 openai=1.35 openai-sandbox=1.96"
    run st     r10-st   60 complex skill_tables "react=0.10 langgraph=0.15 claude=0.20 graph=0.30 react-deep=0.15 kimi=0.20 deepagents=0.15 openai=0.35 openai-sandbox=0.51"
    run sched  r10-full -  schedules - "react=0.25 langgraph=0.25 claude=0.65 graph=0.60 react-deep=0.40 kimi=0.85 deepagents=0.35 openai=0.55"
    run skills r10-full -  skills -    "react=0.20 langgraph=0.30 claude=0.35 graph=0.55 react-deep=0.25 kimi=0.55 deepagents=0.25 openai=0.45 openai-sandbox=1.16"
    run asking r10-full -  asking -    "react=0.10 langgraph=0.10 claude=0.25 graph=0.25 react-deep=0.15 kimi=0.35 deepagents=0.15 openai=0.25"
    run tr     r10-tr   -  complex thread_recall "react=0.15 langgraph=0.15 claude=0.25 graph=0.25 react-deep=0.15 kimi=0.25 deepagents=0.15 openai=0.25 openai-sandbox=0.25"
    run nhl    r10-nhl  -  complex native,hitl,layers "react=0.05 langgraph=0.05 claude=0.10 graph=0.15 react-deep=0.10 kimi=0.10 deepagents=0.10 openai=0.15 openai-sandbox=0.15"
    run he     r10-he   -  complex hitl_end "react=0.05 langgraph=0.05 claude=0.05 graph=0.05 react-deep=0.05 kimi=0.05 deepagents=0.05 openai=0.05 openai-sandbox=0.05"
    run deliv  r10-deliv -  complex deliverables "react=0.05 langgraph=0.05 claude=0.05 graph=0.05 react-deep=0.05 kimi=0.05 deepagents=0.05 openai=0.05 openai-sandbox=0.05"
    run cxA    r10-cxA  -  complex $CA "react=0.25 langgraph=0.25 claude=0.35 graph=0.55 react-deep=0.25 kimi=0.30 deepagents=0.25 openai=0.60 openai-sandbox=0.87"
    run cxB    r10-cxB  -  complex $CB "react=0.10 langgraph=0.10 claude=0.20 graph=0.30 react-deep=0.15 kimi=0.20 deepagents=0.15 openai=0.30 openai-sandbox=0.43"
  else
    run sched  r10-full -  schedules - "react=0.25 langgraph=0.25 claude=0.65 graph=0.60 react-deep=0.40 kimi=0.85 deepagents=0.35 openai=0.55"
    run skills r10-full -  skills -    "react=0.20 langgraph=0.30 claude=0.35 graph=0.55 react-deep=0.25 kimi=0.55 deepagents=0.25 openai=0.45 openai-sandbox=0.80"
    run asking r10-full -  asking -    "react=0.10 langgraph=0.10 claude=0.25 graph=0.25 react-deep=0.15 kimi=0.35 deepagents=0.15 openai=0.25"
    run nhl    r10-nhl  -  complex native,hitl,layers "react=0.05 langgraph=0.05 claude=0.10 graph=0.15 react-deep=0.10 kimi=0.10 deepagents=0.10 openai=0.15 openai-sandbox=0.15"
    run he     r10-he   -  complex hitl_end "react=0.05 langgraph=0.05 claude=0.05 graph=0.05 react-deep=0.05 kimi=0.05 deepagents=0.05 openai=0.05 openai-sandbox=0.05"
    run st     r10-st   60 complex skill_tables "react=0.10 langgraph=0.15 claude=0.20 graph=0.30 react-deep=0.15 kimi=0.20 deepagents=0.15 openai=0.35 openai-sandbox=0.35"
    run deliv  r10-deliv -  complex deliverables "react=0.05 langgraph=0.05 claude=0.05 graph=0.05 react-deep=0.05 kimi=0.05 deepagents=0.05 openai=0.05 openai-sandbox=0.05"
    run cxA    r10-cxA  -  complex $CA "react=0.25 langgraph=0.25 claude=0.35 graph=0.55 react-deep=0.25 kimi=0.30 deepagents=0.25 openai=0.60 openai-sandbox=0.60"
    run cxB    r10-cxB  -  complex $CB "react=0.10 langgraph=0.10 claude=0.20 graph=0.30 react-deep=0.15 kimi=0.20 deepagents=0.15 openai=0.30 openai-sandbox=0.30"
    run cxD    r10-cxD  -  complex $CD "react=0.35 langgraph=0.35 claude=0.55 graph=0.70 react-deep=0.40 kimi=0.40 deepagents=0.40 openai=0.75 openai-sandbox=0.75"
    run cxC    r10-cxC  -  complex $CC "react=0.45 langgraph=0.45 claude=0.75 graph=1.30 react-deep=0.50 kimi=0.70 deepagents=0.60 openai=1.30 openai-sandbox=1.30"
    run cxE    r10-cxE  -  complex $CE "react=0.55 langgraph=0.55 claude=0.90 graph=1.30 react-deep=0.60 kimi=0.75 deepagents=0.60 openai=1.35 openai-sandbox=1.35"
  fi
  if [ "$kind" = f ]; then
    for mode in nocode remote; do
      local m=(); for a in "${ARMS[@]}"; do [ "$a" = react-deep ] || m+=("$a-$mode"); done
      mc() { local out=() x; for x in "${m[@]}"; do out+=("$x:$1"); done; echo "${out[@]}"; }
      w $id $mode    r10-$mode   -  complex cando,adv_files,adv_pipeline $(mc 1.30)
      w $id $mode-n  r10-${mode}n -  complex native,layers,hitl $(mc 0.15)
      w $id $mode-st r10-${mode}st 60 complex skill_tables $(mc 0.35)
    done
  else
    w $id remote-k r10-remote - complex cando,adv_files,adv_pipeline kimi-remote:0.70
    w $id remote-kn r10-remoten - complex native,layers,hitl kimi-remote:0.10
    w $id remote-kst r10-remotest 60 complex skill_tables kimi-remote:0.20
  fi
  echo "== lane $id done $(date -u +%T)" >> $L
}
echo "== queue12 start $CHECKOUT $EXPECT_SHA $(date -u +%T)" >> $L
case "${3:-all}" in
  f) lane F1 f react langgraph graph & lane F2 f react-deep deepagents openai & ;;
  cli) lane CLI cli & ;;
  *) lane F1 f react langgraph graph & lane F2 f react-deep deepagents openai & lane CLI cli & ;;
esac
wait
(cd "$CHECKOUT" && PYTHONDONTWRITEBYTECODE=1 $A2A_PY "$A/bin/report.py" >/dev/null; "$A/bin/keep.sh" >/dev/null)
echo "== queue12 done $(date -u +%T)" >> $L
