#!/bin/bash
# usage: run.sh <stage: 1, 1b, 2, 2b, 3 to 11, 7b> <main checkout> <agent-tools checkout> <out>
# Runs one stage (trigger.txt's "stage: N" line, read by the workflow), each from the checkout
# its code is (main 479646ce, or main with a branch's patches applied), with the shared venv's
# python. Writes <out>/ (records stageN.jsonl, tables stageN.md).
# Paid: needs ANTHROPIC_API_KEY in the environment (never printed). DRY=1: model-free.
# STAGE_ARGS (trigger.txt's optional "args: ..." line): more flags for each stage script, after
# its own (the last of a flag wins), e.g. "--arms graph,react --runs 3". Only letters, digits,
# "-_,=. " and spaces; never --out. "--cap N" (at most 60) replaces the stage's runaway guard;
# "--code <name>" runs the stage on main with handoff/2026-12-20/<name>/*.patch applied.
set +x
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
stage=$1; MAIN=$(realpath "$2"); AGENTS=$(realpath "$3"); out=$(realpath -m "$4")
PY=${PY:-$MAIN/.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1 KIMI_DISABLE_TELEMETRY=1 KIMI_CODE_NO_AUTO_UPDATE=1
EXTRA=(); CODE=""; CAP=""; ROUNDS=5
PATCHES=$(cd "$H/../2026-12-20" && pwd)
if [ -n "${STAGE_ARGS:-}" ]; then
  [[ "$STAGE_ARGS" =~ ^[A-Za-z0-9_,=.\ -]+$ ]] || { echo "refused: args may hold only letters, digits, - _ , = . and spaces"; exit 2; }
  read -ra WORDS <<< "$STAGE_ARGS"
  i=0
  while [ $i -lt ${#WORDS[@]} ]; do
    w=${WORDS[$i]}
    case "$w" in
      --out*) echo "refused: args may not set $w"; exit 2;;
      --cap=*) CAP=${w#--cap=};;
      --cap) i=$((i + 1)); CAP=${WORDS[$i]:-};;
      --code=*) CODE=${w#--code=};;
      --code) i=$((i + 1)); CODE=${WORDS[$i]:-};;
      --rounds) i=$((i + 1)); ROUNDS=${WORDS[$i]:-};;  # stage 6: 1 to 9 rounds (5)
      *) EXTRA+=("$w");;
    esac
    i=$((i + 1))
  done
  echo "stage args: ${EXTRA[*]:-} ${CAP:+(cap: $CAP)} ${CODE:+(code: $CODE)}"
fi
# --cap N: the stage's runaway guard instead of its own, at most 60 USD
if [ -n "$CAP" ]; then
  [[ "$CAP" =~ ^[0-9]+(\.[0-9]+)?$ ]] && python3 -c "import sys; sys.exit(0 if 0 < float(sys.argv[1]) <= 60 else 1)" "$CAP" \
    || { echo "refused: --cap is a number of USD over 0 and at most 60, not '$CAP'"; exit 2; }
fi
[[ "$ROUNDS" =~ ^[1-9]$ ]] || { echo "refused: --rounds is 1 to 9, not '$ROUNDS'"; exit 2; }
cap() { echo "${CAP:-$1}"; }
# --code <name>: the code under test is main with the patches of handoff/2026-12-20/<name>/
# applied (a worktree beside main's checkout, made once); without it, main itself
ROOT=$MAIN
if [ -n "$CODE" ] && [ "$CODE" != main ]; then
  names=$(cd "$PATCHES" && for d in */; do ls "$d"*.patch >/dev/null 2>&1 && printf '%s ' "${d%/}"; done)
  [[ "$CODE" =~ ^[A-Za-z0-9_.-]+$ ]] && [[ " $names " == *" $CODE "* ]] \
    || { echo "refused: --code is main or one of: $names(not '$CODE')"; exit 2; }
  ROOT=$(dirname "$MAIN")/code-$CODE
  if [ ! -d "$ROOT" ]; then
    git -C "$MAIN" worktree add --detach "$ROOT" HEAD
    git -C "$ROOT" -c user.name=haiku-check -c user.email=haiku-check@users.noreply.github.com \
      am "$PATCHES/$CODE"/*.patch
  fi
  git -C "$ROOT" log --oneline -1 "HEAD~$(ls "$PATCHES/$CODE"/*.patch | wc -l)"..HEAD | cat
fi
export HAIKU_CODE=${CODE:-main}
# a stage the model API refused for billing leaves this file (lib.py): the job stops there, with
# exit 75 and the runs it cut marked VOID, instead of scoring what follows as failures
export HAIKU_VOID=$out/VOID
rm -f "$HAIKU_VOID"
void() {
  [ -e "$HAIKU_VOID" ] || return 0
  echo "::error::stopped: $(cat "$HAIKU_VOID")"
  exit 75
}
# the agent-tools parts (stage 3, stage 8's S3) run on --code's own tree when it holds that
# change, else on claude-agent-tools, and their records name the one they ran on
TOOLS_CODE=claude-agent-tools
if [ "$ROOT" != "$MAIN" ] && grep -q "offer Claude Code's SendMessage" <<< "$(git -C "$ROOT" log --format=%s "$(git -C "$MAIN" rev-parse HEAD)..HEAD")"; then
  AGENTS=$ROOT; TOOLS_CODE=$CODE
fi
# the stage's script, in checkout $1, its PYTHONPATH that checkout (the venv is main's), then
# the trigger's args
inside() {
  local code=$1; shift
  local rc=0
  (cd "$code" && PYTHONPATH="$code/src:$code" "$PY" "$@" ${EXTRA[@]+"${EXTRA[@]}"}) || rc=$?
  [ "$stage" = 6 ] || void  # stage 6 sums up the rounds it has first
  return $rc
}
spent() { python3 -c 'import json,sys; print(sum(json.loads(l)["usd"] for l in open(sys.argv[1]) if l.strip()) if __import__("os").path.exists(sys.argv[1]) else 0)' "$1"; }
left() { python3 -c "import sys; print(max(0.0, float(sys.argv[1]) - sum(float(x) for x in sys.argv[2:])))" "$@"; }
given() { [[ " ${EXTRA[*]:-} " == *" $1"* ]]; }
# Caps are runaway guards (about 3 times the full plan's estimate), not budgets.
case "$stage" in
  1) # 10 runs a variant; then 5 a variant with results on and 5 off
     c=$(cap 6)
     inside "$ROOT" "$H/stage1.py" --out "$out/main" --runs 10 --cap "$c"
     inside "$ROOT" "$H/stage1.py" --out "$out/results-on-off" --runs 5 --without-runs 5 --without \
       --cap "$(left "$c" "$(spent "$out/main/stage1.jsonl")")" ;;
  1b) inside "$ROOT" "$H/stage1b.py" --out "$out" --runs 5 --cap "$(cap 6)" ;;
  2) inside "$ROOT" "$H/stage2.py" --out "$out" --runs 3 --cap "$(cap 6)" ;;
  2b) # the full plan: every arm x every question (the HTML report too) x results on and off,
      # 2 runs, one size at a time so a failure at 2 MB loses nothing of the others
      c=$(cap 40); parts=(); sizes="medium small large"
      given --sizes && sizes=given  # "args: --sizes small": that size alone (one job each)
      for size in $sizes; do
        was=0; for q in "${parts[@]+"${parts[@]}"}"; do was="$was $(spent "$q")"; done
        what=(--sizes "$size"); [ "$size" = given ] && what=()  # the trigger's --sizes then
        inside "$ROOT" "$H/stage2b.py" --out "$out/$size" --runs 2 ${what[@]+"${what[@]}"} \
          --questions lookup,count,sum,top3,report --cap "$(left "$c" $was)" || echo "size $size: exit $?"
        parts+=("$out/$size/stage2b.jsonl")
      done ;;
  3) HAIKU_CODE=$TOOLS_CODE inside "$AGENTS" "$H/stage3.py" --out "$out" --runs 3 --cap "$(cap 4)" ;;
  4) # part A (the 20-case slice) and one sixth of part B (every complex case r10 ran: 321
     # cases, 2,698 arm-cases); "args: --b-part 2of6" for the next, "--parts B" for B alone.
     # "--at-r10": the same cases also at r10's own commit (R10_SHA, an ancestor of main), each
     # record saying code r10, so a change since r10 is told from the model's variance
     c=$(cap 20); R10_SHA=b4f6dc79
     at_r10=""; for w in "${EXTRA[@]+"${EXTRA[@]}"}"; do [ "$w" = --at-r10 ] && at_r10=1; done
     EXTRA=($(for w in "${EXTRA[@]+"${EXTRA[@]}"}"; do [ "$w" = --at-r10 ] || printf '%s\n' "$w"; done))
     inside "$ROOT" "$H/stage4.py" --out "$out" --b-part 1of6 --cap "$c"
     if [ -n "$at_r10" ]; then
       r10=$(dirname "$MAIN")/code-r10
       [ -d "$r10" ] || git -C "$MAIN" worktree add --detach "$r10" "$R10_SHA"
       HAIKU_CODE=r10 inside "$r10" "$H/stage4.py" --out "$out/r10" --b-part 1of6 \
         --cap "$(left "$c" "$(spent "$out/stage4.jsonl")")"
     fi ;;
  5) inside "$ROOT" "$H/stage5.py" --out "$out" --runs 3 --cap "$(cap 15)" ;;
  6) # path robustness, a delivery/path class: 5 rounds, each one run of every arm x case (so
     # each cell 5 times, each round's records apart); the summary reads them together
     c=$(cap 12); parts=()
     for round in $(seq "$ROUNDS"); do
       p="$out/$HAIKU_CODE-r$round"
       was=0; for q in "${parts[@]+"${parts[@]}"}"; do was="$was $(spent "$q")"; done
       inside "$ROOT" "$H/stage6.py" --out "$p" --runs 1 --cap "$(left "$c" $was)" || echo "round $round: exit $?"
       parts+=("$p/stage6.jsonl")
       if [ -e "$HAIKU_VOID" ]; then break; fi
     done
     (cd "$ROOT" && PYTHONPATH="$ROOT/src:$ROOT" "$PY" "$H/stage6.py" --summary "$out")
     void ;;
  7) inside "$ROOT" "$H/stage7.py" --out "$out" --runs 3 --cap "$(cap 12)" ;;
  7b) # one skill from every source, run in every place commands run (Docker: the runner's daemon)
      inside "$ROOT" "$H/stage7b.py" --out "$out" --runs 3 --cap "$(cap 15)" ;;
  8) # every group; then S3 (Claude with SendMessage/ListAgents offered) on the
     # claude-agent-tools code, under what the cap has left
     c=$(cap 20)
     inside "$ROOT" "$H/stage8.py" --out "$out/main" --runs 3 --cap "$c"
     # S3 is Claude's alone: run where the job's arms include Claude (or name none), without the
     # trigger's --arms/--cases (they are the main part's)
     if ! given --arms || [[ " ${EXTRA[*]:-} " == *claude_agent_sdk* ]]; then
       (cd "$AGENTS" && HAIKU_CODE=$TOOLS_CODE PYTHONPATH="$AGENTS/src:$AGENTS" "$PY" "$H/stage8.py" --out "$out/agent-tools" --runs 3 \
         --arms claude_agent_sdk --cases S3 --cap "$(left "$c" "$(spent "$out/main/stage8.jsonl")")")
       void
     fi ;;
  9) # the cases that create schedules 5 runs, the date cases 3
     c=$(cap 6)
     if given --cases; then
       inside "$ROOT" "$H/stage9.py" --out "$out" --runs 5 --cap "$c"
     else
       inside "$ROOT" "$H/stage9.py" --out "$out/create" --runs 5 --cases C1-IN,C1-LA,C2,C3,C4,C5,C6 --cap "$c"
       inside "$ROOT" "$H/stage9.py" --out "$out/dates" --runs 3 --cases C7-IN,C7-LA \
         --cap "$(left "$c" "$(spent "$out/create/stage9.jsonl")")"
     fi ;;
  10) # long conversations: who manages the context; M6 the window overflowed where nothing
      # does, and M1 at each managed arm's real window
      inside "$ROOT" "$H/stage10.py" --out "$out" --runs 3 --big-runs 1 --cap "$(cap 36)" ;;
  11) # four of the harness's own behaviours once each on the real model (one job a case)
      inside "$ROOT" "$H/stage11.py" --out "$out" --runs 1 --cap "$(cap 0.3)" ;;
  *) echo "no stage '$stage': trigger.txt holds a line 'stage: 1' (1b, 2, 2b, 3 to 11, 7b)"; exit 2 ;;
esac
