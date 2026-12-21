#!/bin/bash
# usage: run.sh <stage: 1, 1b, 2, 2b, 3, 4 or 5> <main checkout> <without-results checkout> <agent-tools checkout> <out>
# Runs one stage: 1, 2, 3 or 4 (trigger.txt's "stage: N" line, read by the workflow), each
# from the checkout its code is (main bddc290e, or main with a branch's patches applied), with
# the shared venv's python. Writes <out>/ (records stageN.jsonl, tables stageN.md).
# Paid: needs ANTHROPIC_API_KEY in the environment (never printed). DRY=1: model-free.
# STAGE_ARGS (trigger.txt's optional "args: ..." line): more flags for each stage script, after
# its own (the last of a flag wins), e.g. "--arms graph,react --runs 3". Only letters, digits,
# "-_,=. " and spaces; never --cap or --out (the caps stay as written here).
set +x
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
stage=$1; MAIN=$(realpath "$2"); WR=$(realpath "$3"); AGENTS=$(realpath "$4"); out=$(realpath -m "$5")
PY=${PY:-$MAIN/.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1 KIMI_DISABLE_TELEMETRY=1 KIMI_CODE_NO_AUTO_UPDATE=1
EXTRA=()
if [ -n "${STAGE_ARGS:-}" ]; then
  [[ "$STAGE_ARGS" =~ ^[A-Za-z0-9_,=.\ -]+$ ]] || { echo "refused: args may hold only letters, digits, - _ , = . and spaces"; exit 2; }
  read -ra EXTRA <<< "$STAGE_ARGS"
  for w in "${EXTRA[@]}"; do
    case "$w" in --cap*|--out*) echo "refused: args may not set $w"; exit 2;; esac
  done
  echo "stage args: ${EXTRA[*]}"
fi
# the stage's script, in checkout $1, its PYTHONPATH that checkout (the venv is main's), then
# the trigger's args
inside() { local code=$1; shift; (cd "$code" && PYTHONPATH="$code/src:$code" "$PY" "$@" ${EXTRA[@]+"${EXTRA[@]}"}); }
spent() { python3 -c 'import json,sys; print(sum(json.loads(l)["usd"] for l in open(sys.argv[1]) if l.strip()))' "$1"; }
case "$stage" in
  1) # main: 10 runs a variant; then the without-results code: 5 a variant with results on
     # and 5 off, under what is left of the one 1 USD cap
     inside "$MAIN" "$H/stage1.py" --out "$out/main" --runs 10 --cap 1
     left=$(python3 -c "import sys; print(max(0.0, 1 - float(sys.argv[1])))" "$(spent "$out/main/stage1.jsonl")")
     inside "$WR" "$H/stage1.py" --out "$out/without-results" --runs 5 --without-runs 5 --without --cap "$left" ;;
  1b) inside "$MAIN" "$H/stage1b.py" --out "$out" --runs 5 --cap 2 ;;
  2) inside "$WR" "$H/stage2.py" --out "$out" --runs 3 --cap 4 ;;
  2b) # narrowed to the one 4 USD cap, most informative first: 0.3 MB on every arm; then 0.5 MB
      # and 2 MB on claude and react alone (a prompt over 100k tokens is charged 5 times)
      left() { python3 -c "import sys; print(max(0.0, 4 - sum(float(x) for x in sys.argv[1:])))" "$@"; }
      inside "$WR" "$H/stage2b.py" --out "$out/medium" --runs 1 --sizes medium --cap 4 \
        --questions lookup,count,sum,top3,report
      a=$(spent "$out/medium/stage2b.jsonl")
      inside "$WR" "$H/stage2b.py" --out "$out/small" --runs 1 --sizes small --arms claude_agent_sdk,react --cap "$(left "$a")"
      b=$(spent "$out/small/stage2b.jsonl")
      inside "$WR" "$H/stage2b.py" --out "$out/large" --runs 1 --sizes large --arms claude_agent_sdk,react --questions lookup,sum --cap "$(left "$a" "$b")" ;;
  3) inside "$AGENTS" "$H/stage3.py" --out "$out" --runs 2 --cap 1 ;;
  4) inside "$MAIN" "$H/stage4.py" --out "$out" --cap 4 ;;
  5) inside "$WR" "$H/stage5.py" --out "$out" --runs 2 --cap 3 ;;
  *) echo "no stage '$stage': trigger.txt holds a line 'stage: 1' (1b, 2, 2b, 3, 4 or 5)"; exit 2 ;;
esac
