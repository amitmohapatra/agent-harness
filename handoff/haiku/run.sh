#!/bin/bash
# usage: run.sh <stage: 1, 1b, 2, 2b, 3 to 9> <main checkout> <agent-tools checkout> <out>
# Runs one stage (trigger.txt's "stage: N" line, read by the workflow), each from the checkout
# its code is (main 479646ce, or main with a branch's patches applied), with the shared venv's
# python. Writes <out>/ (records stageN.jsonl, tables stageN.md).
# Paid: needs ANTHROPIC_API_KEY in the environment (never printed). DRY=1: model-free.
# STAGE_ARGS (trigger.txt's optional "args: ..." line): more flags for each stage script, after
# its own (the last of a flag wins), e.g. "--arms graph,react --runs 3". Only letters, digits,
# "-_,=. " and spaces; never --cap or --out (the caps stay as written here). "--code main" is
# accepted (stages 1b and 6): the graph fix is on main since f6d2ec5c, so main is the one code.
set +x
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
stage=$1; MAIN=$(realpath "$2"); AGENTS=$(realpath "$3"); out=$(realpath -m "$4")
PY=${PY:-$MAIN/.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1 KIMI_DISABLE_TELEMETRY=1 KIMI_CODE_NO_AUTO_UPDATE=1
EXTRA=(); CODE=""
if [ -n "${STAGE_ARGS:-}" ]; then
  [[ "$STAGE_ARGS" =~ ^[A-Za-z0-9_,=.\ -]+$ ]] || { echo "refused: args may hold only letters, digits, - _ , = . and spaces"; exit 2; }
  read -ra WORDS <<< "$STAGE_ARGS"
  i=0
  while [ $i -lt ${#WORDS[@]} ]; do
    w=${WORDS[$i]}
    case "$w" in
      --cap*|--out*) echo "refused: args may not set $w"; exit 2;;
      --code=*) CODE=${w#--code=};;
      --code) i=$((i + 1)); CODE=${WORDS[$i]:-};;
      *) EXTRA+=("$w");;
    esac
    i=$((i + 1))
  done
  case "$CODE" in ""|main) ;; *) echo "refused: --code is main (the graph fix is merged), not '$CODE'"; exit 2;; esac
  echo "stage args: ${EXTRA[*]:-} ${CODE:+(code: $CODE)}"
fi
root_of() { echo "$MAIN"; }
# the stage's script, in checkout $1, its PYTHONPATH that checkout (the venv is main's), then
# the trigger's args; HAIKU_CODE names the checkout in the records
inside() {
  local code=$1; shift
  (cd "$code" && PYTHONPATH="$code/src:$code" "$PY" "$@" ${EXTRA[@]+"${EXTRA[@]}"})
}
spent() { python3 -c 'import json,sys; print(sum(json.loads(l)["usd"] for l in open(sys.argv[1]) if l.strip()))' "$1"; }
left() { python3 -c "import sys; print(max(0.0, float(sys.argv[1]) - sum(float(x) for x in sys.argv[2:])))" "$@"; }
case "$stage" in
  1) # main: 10 runs a variant; then 5 a variant with results on and 5 off, under what is left
     # of the one 1 USD cap
     inside "$MAIN" "$H/stage1.py" --out "$out/main" --runs 10 --cap 1
     inside "$MAIN" "$H/stage1.py" --out "$out/results-on-off" --runs 5 --without-runs 5 --without \
       --cap "$(left 1 "$(spent "$out/main/stage1.jsonl")")" ;;
  1b) HAIKU_CODE=${CODE:-main} inside "$(root_of "${CODE:-main}")" "$H/stage1b.py" --out "$out" --runs 5 --cap 2 ;;
  2) inside "$MAIN" "$H/stage2.py" --out "$out" --runs 3 --cap 4 ;;
  2b) # narrowed to the one 4 USD cap, most informative first: 0.3 MB on every arm; then 0.5 MB
      # and 2 MB on claude and react alone (a prompt over 100k tokens is charged 5 times)
      inside "$MAIN" "$H/stage2b.py" --out "$out/medium" --runs 1 --sizes medium --cap 4 \
        --questions lookup,count,sum,top3,report
      a=$(spent "$out/medium/stage2b.jsonl")
      inside "$MAIN" "$H/stage2b.py" --out "$out/small" --runs 1 --sizes small --arms claude_agent_sdk,react --cap "$(left 4 "$a")"
      b=$(spent "$out/small/stage2b.jsonl")
      inside "$MAIN" "$H/stage2b.py" --out "$out/large" --runs 1 --sizes large --arms claude_agent_sdk,react --questions lookup,sum --cap "$(left 4 "$a" "$b")" ;;
  3) inside "$AGENTS" "$H/stage3.py" --out "$out" --runs 2 --cap 1 ;;
  4) inside "$MAIN" "$H/stage4.py" --out "$out" --cap 6 ;;
  5) inside "$MAIN" "$H/stage5.py" --out "$out" --runs 2 --cap 3 ;;
  6) # path robustness, 3 USD for the stage: round by round on main (earlier runs' records name
     # their code: main or graph-fix), each part given what the cap has left
     codes=main; parts=()
     for round in 1 2 3; do
       for c in $codes; do
         p="$out/$c-r$round"
         was=0; for q in "${parts[@]+"${parts[@]}"}"; do was="$was $(spent "$q")"; done
         cap=$(left 3 $was)
         python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)" "$cap" || { echo "cap reached before $c round $round"; break 2; }
         HAIKU_CODE=$c inside "$(root_of "$c")" "$H/stage6.py" --out "$p" --runs 1 --cap "$cap"
         parts+=("$p/stage6.jsonl")
       done
     done
     (cd "$MAIN" && "$PY" "$H/stage6.py" --summary "$out") ;;
  7) inside "$MAIN" "$H/stage7.py" --out "$out" --runs 2 --cap 5 ;;
  8) # every group on main; then S3 (Claude with SendMessage/ListAgents offered) on the
     # claude-agent-tools code, under what the one 5 USD cap has left
     inside "$MAIN" "$H/stage8.py" --out "$out/main" --runs 2 --cap 5
     inside "$AGENTS" "$H/stage8.py" --out "$out/agent-tools" --runs 2 --arms claude_agent_sdk --cases S3 \
       --cap "$(left 5 "$(spent "$out/main/stage8.jsonl")")" ;;
  7b) # one skill from every source, run in every place commands run (Docker: the runner's daemon)
      inside "$MAIN" "$H/stage7b.py" --out "$out" --cap 3 ;;
  10) # who manages a long conversation's context on each arm, limits made small by each one's
      # own setting
      inside "$MAIN" "$H/stage10.py" --out "$out" --cap 2 ;;
  9) inside "$MAIN" "$H/stage9.py" --out "$out" --runs 2 --cap 2 ;;
  *) echo "no stage '$stage': trigger.txt holds a line 'stage: 1' (1b, 2, 2b, 3 to 10, 7b)"; exit 2 ;;
esac
