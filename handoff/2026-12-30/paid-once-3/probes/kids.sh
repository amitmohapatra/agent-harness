#!/bin/bash
# kids.sh tip|main kinds
cd /tmp/paidonce3
for k in $2; do for m in worker inproc; do f=k_$1_${k}_$m.txt; T=300 KID=$k ./run.sh $1 /tmp/paidonce3/p/steps.py $m ${3:-gather,group} resuming,resumed,saving,executing,after > $f; echo "## $1 $k $m $(grep -c . $f)"; grep -E "AGAIN|TWICE|NOT-PAID|ERR|NOT REA|None|Trace|RUNNING" $f | cut -c1-190|head -${H:-12}; done; done
