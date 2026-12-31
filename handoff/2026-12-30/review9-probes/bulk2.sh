. /tmp/rev9/t/env.sh; cd /tmp/rev9
while ! grep -q BULKDONE t/bulk.log; do sleep 2; done
for s in "head h" "base b" "base b2"; do set -- $s; rm -rf c/$2; CHATOUT=/tmp/rev9/c/$2 SEEDS=0:30 ./t/run.sh $1 -q --tb=line /tmp/rev9/t/test_chat.py 2>&1 | tail -4; done
x(){ rm -rf x; echo "## $*"; for p in $*; do t=${p%%:*}; ROLL=/tmp/rev9/x ENGINE=${p#*:} ./t/run.sh $t -q -s --tb=short /tmp/rev9/t/test_xroll.py 2>&1 | grep -E "X:|^E|FAILED"; done; }
C=claude_agent_sdk
x head:$C base:kimi base:kimi head:kimi head:$C base:$C head:$C
x base:$C head:kimi head:kimi head:$C
x base:$C head:$C head:kimi head:$C
x base:$C base:kimi base:$C base:react base:$C
x head:$C head:kimi head:$C head:react head:$C
x base:$C head:$C base:$C head:$C base:$C
roll(){ rm -rf r/$1; for i in 0 1 2 3 4 5; do [ ${1:$i:1} = h ] && T=head || T=base; ROLL=/tmp/rev9/r/$1 SEEDS=0:14 ./t/run.sh $T -q --tb=line /tmp/rev9/t/test_chat.py 2>&1 | tail -2; done; }
for p in bbbbbb hbhbhb bhbhbh hhhhhh; do echo "# $p"; roll $p; done
POOL=claude_agent_sdk,claude_agent_sdk,kimi,react SEEDS=100:124 ./t/run.sh head -q -s --tb=line /tmp/rev9/t/test_mix.py > t/mix_h.log 2>&1
SEEDS=200:240 ./t/run.sh head -q -s --tb=line /tmp/rev9/t/test_mix.py > t/mix_h2.log 2>&1
POOL=claude_agent_sdk,claude_agent_sdk,kimi,react SEEDS=100:124 ./t/run.sh base -q -s --tb=line -p no:randomly /tmp/rev9/t/test_mix.py > t/mix_b.log 2>&1
echo BULK2DONE
