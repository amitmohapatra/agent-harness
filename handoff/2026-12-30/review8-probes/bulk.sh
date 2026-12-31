export PATH=$PATH:/tmp/engsmall-kimi/node_modules/.bin
cd /tmp/rev8
F=function,fn-par,nested,nested3,par-children,react,react-sub,deep-sub,middleware,langgraph,deepagents,graph,react-deep,openai_agents,oai-astool,oai-handoff,oai-session,swarm
for r in "head h" "base b" "base b2"; do set -- $r
 ENGDIFF_OUT=/tmp/rev8/o/$2 SEEDS=1000:1045 ENGINES=$F ./t/run.sh $1 -q --tb=short /tmp/rev8/t/test_rdiff.py 2>&1 | tail -8
 ENGDIFF_OUT=/tmp/rev8/o/$2 SEEDS=1000:1012 ENGINES=openai-sandbox,claude_agent_sdk,kimi ./t/run.sh $1 -q --tb=short /tmp/rev8/t/test_rdiff.py 2>&1 | tail -8
done
echo BULKDONE
