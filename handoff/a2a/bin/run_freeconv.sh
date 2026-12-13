#!/bin/bash
# usage: run_freeconv.sh <arms> <cap-usd> [stage flag|-] [extra runner flags...]
#   arms: comma list of freeconv's SET_ADAPTERS (react,react-deep,deepagents,openai,claude,kimi,
#         openai-session); langgraph and graph are refused by freeconv itself (freeconv.py:89-100).
#   cap: the launcher's --max-usd, split equally between the cells (freeconv.py:5941): give Kimi
#        its own launch.
#   stage flag: e.g. --chat-only, --flows-only (default: freeconv's default stages, no --long-chat)
#   env: TMO, NAME, SCRIPTED=1 (freeconv's scripted model and CLIs), PROXY_BASE (the metering
#        proxy's http://host:port: required for a claude cell, freeconv.claude_route), KIMI_BIN_OVERRIDE
# Memory off only: --memory off (the default is both: freeconv.py:6111).
set -u
source ${A2A_HOME:?set A2A_HOME}/bin/common.sh
suite=freeconv
arms=${1:?arms}; cap=${2:?cap in USD}; stage=${3:-}; shift; shift; [ $# -gt 0 ] && shift
[ "$stage" = "-" ] && stage=""
case ",$arms," in *,langgraph,*|*,graph,*) echo "freeconv refuses langgraph and graph"; exit 2;; esac
# the checks wave.sh makes (freeconv runs alone, not through a wave): no STOP file, the named
# commit, a clean checkout, a round-2 NAME, 600 MB free (a scripted run, free, makes none of them)
if [ -z "${SCRIPTED:-}" ]; then
  [ -e "$A/STOP" ] && { echo "STOP file present"; exit 7; }
  [ "$(df -Pm "${A2A_DISK:-/home/user}" | awk 'NR==2{print $4}')" -ge 600 ] || { echo "under 600 MB free"; exit 9; }
  [ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 8; }
  case "${NAME:-}" in "${PREFIX:-r2-}"*) ;; *) echo "NAME '${NAME:-}' does not start with ${PREFIX:-r2-}"; exit 2;; esac
  case "$EXPECT_SHA" in "$(sha)"*) ;; *) echo "checkout at $(sha), expected $EXPECT_SHA"; exit 8;; esac
  [ -z "$(git -C "$CODE" status --porcelain --untracked-files=no)" ] || { echo "checkout $CODE has uncommitted changes"; exit 8; }
fi
PB="${PROXY_BASE:-}"
case ",$arms," in *,claude,*)
  if [ -z "$PB" ] && [ -z "${SCRIPTED:-}" ]; then
    echo "refused: the claude cell needs the metering proxy (PROXY_BASE=http://host:port); none in this repo"; exit 2
  fi;;
esac
tagname=$(echo "$arms" | tr ',' '+')
name=$suite-$tagname${NAME:+-$NAME}
O=$A/out/$name; R=$A/run/$name; LOG=$A/log/$name.log
mkdir -p "$O" "$R/root" "$R/private" "$A/log" "$A/pids"; echo $$ > "$A/pids/$name.pid"
tmo=${TMO:-28800}
KO="${KIMI_BIN_OVERRIDE:-}"; SC="${SCRIPTED:-}"
echo "== $name start $(utc) load $(load) cap $cap stage [${stage:-default}] pid $$" >> "$LOG"
echo "$name start $(utc) $(load)" >> "$A/load.txt"
(
  strip_env
  private_dirs "$R"
  KIMI_BIN_OVERRIDE="$KO"
  export KIMI_BIN="${KIMI_BIN_OVERRIDE:-$KIMI_BIN_DEFAULT}"
  if [ -z "$SC" ]; then
    K="$(cat ${A2A_KEYFILE:?set A2A_KEYFILE})"
    if [ -n "$PB" ]; then
      # through the metering proxy: it holds the real key; the runner sends a dummy
      export LLM_BASE_URL="$PB/x/v1" LLM_API_KEY=dummy
      J=(--jobs "a2a${NAME:-}")
    else
      export LLM_BASE_URL=https://api.anthropic.com/v1 LLM_API_KEY="$K"
      J=()
    fi
    unset K
    M=(--model "$MODEL")
  else
    M=(--scripted); J=()
    # scripted: no /opt/node22/bin on PATH (it holds the real claude CLI); node for Kimi from kimibin
    export PATH=${A2A_KIMI_PATH:-/home/user/kimibin}:$CODE/.venv/bin:/usr/local/bin:/usr/bin:/bin
  fi
  cd "$CODE" || exit 9
  exec timeout -k 60 "$tmo" "$PY" -m benchmark.cost.freeconv "${M[@]}" --memory off \
    --adapters "$arms" ${stage:+$stage} --max-usd "$cap" --parallel 1 "${J[@]}" \
    --root "$R/root" --private "$R/private" --out "$O/run" "$@"
) >> "$LOG" 2>&1
rc=$?
echo "== $name end $(utc) load $(load) exit $rc" >> "$LOG"
echo "$name end $(utc) $(load)" >> "$A/load.txt"
echo "$suite $arms exit $rc $(utc) sha $(sha) name $name" >> "$A/status"
exit $rc
