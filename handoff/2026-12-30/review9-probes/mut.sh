. /tmp/rev9/t/env.sh; cd /tmp/rev9; git -C /home/user/ui-turns worktree add --detach /tmp/rev9/mut 488c85c >/dev/null 2>&1
P=mut/src/trellis/harness/pipeline.py; J=mut/src/trellis/harness/journal.py; cp $P P0; cp $J J0
G='kept.engine is not None and kept.engine != agent.adapter.name'
m(){ cp P0 $P; cp J0 $J; python3 - "$@" <<'Y'
import sys
n,f,a,b=sys.argv[1:5]; p="/tmp/rev9/mut/src/trellis/harness/"+f; s=open(p).read(); assert s.count(a)==1,(n,s.count(a)); open(p,"w").write(s.replace(a,b))
Y
echo "== $1: $(./t/run.sh mut -q --tb=no /tmp/rev9/mut/tests/integration/test_engine_between_turns.py 2>&1 | grep -E 'passed|failed' | tail -1)"; }
m drop-check pipeline.py "if $G:" "if False:"
m no-None-guard pipeline.py "$G" "kept.engine != agent.adapter.name"
m inverted pipeline.py "$G" "kept.engine is not None and kept.engine == agent.adapter.name"
m only-acp pipeline.py "$G" 'kept.engine is not None and agent.adapter.name == "acp"'
m not-recorded pipeline.py "        kept.engine = agent.adapter.name
" ""
m record-id pipeline.py "kept.engine = agent.adapter.name" "kept.engine = agent.id"
m constant pipeline.py "kept.engine = agent.adapter.name" 'kept.engine = "claude"'
m always-recorded pipeline.py "    kept.trail = record
" "    kept.trail = record; kept.engine = agent.adapter.name
"
m return-True pipeline.py "return False  # another engine's session: this turn is given the turns" "return True"
m continue pipeline.py "return False  # another engine's session: this turn is given the turns" "continue"
m no-field journal.py "    engine: str | None = None
" ""
m default-claude journal.py "    engine: str | None = None" '    engine: str | None = "claude_agent_sdk"'
