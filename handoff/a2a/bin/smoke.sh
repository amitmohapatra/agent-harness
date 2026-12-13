#!/bin/bash
# usage: smoke.sh <arm>   free: the scripted model, no key, no network, no spend.
# Every complex group the round runs, on one arm, at CHECKOUT: summary to $A/smoke/<arm>.txt,
# failed turns to $A/smoke/<arm>.bad.txt; rows and requests removed after (sizes recorded).
#   arms: react react-deep langgraph graph deepagents openai openai-sandbox kimi
#   (claude: never --scripted here; see PLAN2 SMOKE for its fake-CLI checks)
#   kimi: the real Kimi Code 2.8.1 binary on the scripted local endpoint (KIMI_BIN_DEFAULT);
#   openai-sandbox: the SDK's Unix-local sandbox in place of Docker (scripted only).
# Compare with PLAN2 SMOKE BASELINE: the failures listed there are the cases' own at 0edcd426.
set -u
A=${A2A_HOME:?set A2A_HOME}
source "$A/bin/common.sh"
arm=${1:?arm}
[ "$arm" = claude ] && { echo "refused: no scripted claude"; exit 3; }
av=$(arm_of "$arm") || exit 2
adapter=${av% *}; variant=${av#* }
D=$A/smoke; mkdir -p "$D"; : > "$D/$arm.txt"; : > "$D/$arm.bad.txt"
CA=multihop,aggregate,formula,stats,whatif,nodata,conflict,edge,planning,cantdo,ambiguity,cando,multilingual
CB=conversation,explain,freshness,hist_analytics,hist_past,hist_explain,carry
CC=adv_conversation,adv_explain,adv_data,adv_workflow,adv_resource,adv_scenario,adv_files,adv_pipeline,adv_domain
CD=bf_past,bf_analytics,bf_explain,bf_mixed,bf_cantdo,bf_clarify,bf_derive
CE=long_chain,long_data,long_multi,long_flow
SBX=cando,adv_files,adv_pipeline,skill_tables,native,layers
if [ "$variant" = sandbox-agent ]; then groups=("sbx:$SBX:60"); else
  groups=("cxA:$CA:12" "cxB:$CB:12" "cxC:$CC:12" "cxD:$CD:12" "cxE:$CE:12" "nhl:native,hitl,layers:12" "hitlend:hitl_end:12" "tables:skill_tables:60"); fi
for g in "${groups[@]}"; do
  n=${g%%:*}; rest=${g#*:}; cases=${rest%:*}; steps=${rest##*:}; out=$D/$arm-$n; R=$D/run-$arm
  s=$(date +%s)
  (
    strip_env; private_dirs "$R"
    # no /opt/node22/bin (it holds the real claude CLI): node for Kimi from /home/user/kimibin only
    export PATH=${A2A_KIMI_PATH:-/home/user/kimibin}:$CODE/.venv/bin:/usr/local/bin:/usr/bin:/bin
    export NO_GCE_CHECK=True KIMI_CODE_NO_AUTO_UPDATE=1 KIMI_BIN="$KIMI_BIN_DEFAULT"
    [ "$variant" = sandbox-agent ] && export TRELLIS_BENCH_SANDBOX_CLIENT=unix-local
    cd "$CODE" && exec timeout -k 30 1800 "$PY" -m benchmark.cost.complex --scripted --adapter "$adapter" --variant "$variant" --history thread --max-steps "$steps" --cases "$cases" --out "$out"
  ) > "$out.log" 2>&1
  rc=$?
  sum=$(cd "$CODE" && PYTHONPATH=$CODE/src:$CODE "$PY" "$A/bin/smoke_sum.py" "$out.jsonl" 2>&1 | tail -1)
  sz="rows $(stat -c %s "$out.jsonl" 2>/dev/null || echo 0) rows.gz $(gzip -c "$out.jsonl" 2>/dev/null | wc -c) req $(stat -c %s "$out.requests.jsonl" 2>/dev/null || echo 0) req.gz $(gzip -c "$out.requests.jsonl" 2>/dev/null | wc -c)"
  echo "exit $rc $(( $(date +%s)-s ))s $sz | $sum" >> "$D/$arm.txt"
  [ $rc -ne 0 ] && tail -5 "$out.log" | sed -E 's/(sk-ant-|mk_)[A-Za-z0-9_-]+/<REDACTED>/g' >> "$D/$arm.txt"
  (cd "$CODE" && PYTHONPATH=$CODE/src:$CODE "$PY" "$A/bin/smoke_bad.py" "$out.jsonl") >> "$D/$arm.bad.txt" 2>&1
  rm -rf "$out.jsonl" "$out.requests.jsonl" "$out.md" "$out.replaced.jsonl" "$out.log" "$R"
  [ "$arm" = kimi ] && echo "kimi processes after $n: $(pgrep -c -f '[k]imi-code')" >> "$D/$arm.txt"
done
cat "$D/$arm.txt"
