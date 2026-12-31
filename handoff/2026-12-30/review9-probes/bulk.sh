. /tmp/rev9/t/env.sh; cd /tmp/rev9
A=fn-par,function,nested,nested3,par-children,react
B=react-sub,deep-sub,middleware,langgraph,deepagents,graph,react-deep,openai_agents,oai-astool,oai-handoff,oai-session,swarm
run(){ ENGDIFF_OUT=/tmp/rev9/o/$2 SEEDS=$3 ENGINES=$4 timeout 2400 ./t/run.sh $1 -q --tb=no /tmp/rev9/t/test_rdiff.py 2>&1 | tail -4; }
for s in "head h" "base b" "base b2"; do set -- $s; date; run $1 $2 3000:3030 $A; run $1 $2 3000:3012 $B; run $1 $2 3000:3005 openai-sandbox,kimi; done; echo BULKDONE
