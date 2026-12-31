while ! grep -q DONE /tmp/rev8/roll2.log; do sleep 2; done
export PATH=$PATH:/tmp/engsmall-kimi/node_modules/.bin
cd /tmp/rev8
A=fn-par,function,nested,nested3,par-children,react
B=react-sub,deep-sub,middleware,langgraph,deepagents,graph,react-deep,openai_agents,oai-astool,oai-handoff,oai-session,swarm
C=openai-sandbox,claude_agent_sdk,kimi
run(){ ENGDIFF_OUT=/tmp/rev8/o/$2 SEEDS=$3 ENGINES=$4 ./t/run.sh $1 -q --tb=line /tmp/rev8/t/test_rdiff.py 2>&1 | tail -4; }
run head h 1000:1022 $B; run head h 1000:1008 $C
run base b 1000:1045 $A; run base b 1000:1022 $B; run base b 1000:1008 $C
run base b2 1000:1022 $A,$B; run base b2 1000:1008 $C
echo BULKDONE
