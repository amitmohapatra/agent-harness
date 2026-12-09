#!/bin/bash
# usage: run_all.sh <checkout> <outdir> [extra rescore.py args...]   (sequential, one process per run)
CK=$1; OD=$2; shift 2
A=/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a
H=/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/audit/rescore
mkdir -p $H/$OD
for B in cxA cxB; do for ARM in react react-deep langgraph graph deepagents openai claude kimi; do
  R=complex-$ARM-$B
  PYTHONDONTWRITEBYTECODE=1 NO_GCE_CHECK=True PYTHONPATH=$CK/src:$CK timeout 100 \
    /home/user/wt-dafix/.venv/bin/python $H/rescore.py $A/out/$R $H/$OD/$R.jsonl "$@" 2>&1 | tail -1
done; done
