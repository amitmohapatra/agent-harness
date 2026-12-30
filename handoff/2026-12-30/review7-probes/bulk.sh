export PATH=$PATH:/tmp/engsmall-kimi/node_modules/.bin
cd /tmp/rev7
F=function,fn-par,nested,nested3,par-children,react,react-sub,deep-sub,middleware,langgraph,deepagents,graph,react-deep,openai_agents,oai-astool,oai-handoff,oai-session,swarm
for r in "head h" "base b"; do set -- $r
 ENGDIFF_OUT=/tmp/rev7/o2/$2 SEEDS=0:60 ENGINES=$F ./run.sh $1 -q --tb=short /tmp/rev7/t/test_rdiff.py 2>&1 | tail -12
 ENGDIFF_OUT=/tmp/rev7/o2/$2 SEEDS=0:25 ENGINES=openai-sandbox,claude_agent_sdk,kimi ./run.sh $1 -q --tb=short /tmp/rev7/t/test_rdiff.py 2>&1 | tail -12
done
