import subprocess,sys
R="/tmp/rev8/mut/src/trellis/harness/"
P,S,B,J,A="pipeline.py","subagents.py","background.py","journal.py","agent.py"
M=[
("own engine check off",P,"if engine is not None and engine != agent.adapter.name:","if False:"),
("changed-any gate always reads",P,"    if not any(now.get(agent_id, name) != name for agent_id, names in seen for name in names):\n        return None\n",""),
("pending background question not looked at",P,"        others[str(asked[\"run_id\"])] = None\n","        pass\n"),
("final child not skipped",P,"if child is None or child.final or not background","if child is None or not background"),
("gone child not skipped",P,"if child is None or child.final or","if child.final or"),
("of_this_harness off in check",P," or not background.of_this_harness(child):",":"),
("unknown agent not skipped",P,"        if on is None:\n            continue\n",""),
("copy preferred to child's checkpoint",P,"if kept is None or child.checkpoint:","if kept is None:"),
("never read child's when copy",P,"        kept = journal.children.get(run_id)  # at work: it saves none of its own\n","        kept = None\n"),
("first child only",P,"        if changed is not None:\n            return changed\n    return None\n","        return changed\n    return None\n"),
("stamp off",P,"        journal.engine = agent.adapter.name\n    changed","        pass\n    changed"),
("stamp when None",P,"if not journal.model_fields_set:","if journal.engine is None:"),
("no refusal in attempt",P,"unresumable = changed or gone","unresumable = gone"),
("session not dropped",P,"        journal.session, journal.transcripts = None, {}\n","        pass\n"),
("transcripts kept",P,"journal.session, journal.transcripts = None, {}","journal.session = None"),
("last turn's session continued",P,"if kept.engine is not None and kept.engine != agent.adapter.name:","if False:"),
("last turn's None refused",P,"if kept.engine is not None and kept.engine != agent.adapter.name:","if kept.engine != agent.adapter.name:"),
("history engine dropped",P,"        kept.engine = journal.engine\n",""),
("kept_question off",P,"kept = background.kept_question(runtime, interrupt)","kept = interrupt"),
("task_engines off",P,"        task_engines=background.engines_began(record),\n",""),
("cancel refused too",A,"if resolution.decision is not InterruptDecision.CANCEL:\n            changed","if True:\n            changed"),
("resume check off",A,"            if changed is not None:\n                log","            if False:\n                log"),
("rewind engine",A,"        seeded.engine = self.adapter.name  # a run of its own: it begins here\n",""),
("spent alone engine",J,"        engine=journal.engine,\n",""),
("began_on None guard",J,"        if self.engine is None:\n            return []\n",""),
("began_on own only",J,"return [(agent_id, self.engine), *((other, name) for other, on in others for name in on)]","return [(agent_id, self.engine)]"),
("lost always False",S,"lost = record.status is RunStatus.PAUSED and run_id not in parent.replay.journal.prefixes","lost = False"),
("lost ignores prefixes",S,"lost = record.status is RunStatus.PAUSED and run_id not in parent.replay.journal.prefixes","lost = record.status is RunStatus.PAUSED"),
("found: no prefix",S,"    _prefix(journal, agent, record)  # known from here\n",""),
("found: asked_by ignored",S,"if kept is None or asked_by(record.awaiting):","if kept is None:"),
("found: always read",S,"if kept is None or asked_by(record.awaiting):","if True:"),
("found: unread -> []",S,'return [(agent.id, "")]','return []'),
("found: fail raises",S,"        except Exception as exc:\n            log.warning(\"run %s: the engine","        except ZeroDivisionError as exc:\n            log.warning(\"run %s: the engine"),
("with_engines replaces",S,"seen = journal.engines = journal.engines or {}","seen = journal.engines = {}"),
("with_engines: now dropped",S,"for agent_id, engine in [*began, *now.items()]:","for agent_id, engine in began:"),
("with_engines: began dropped",S,"for agent_id, engine in [*began, *now.items()]:","for agent_id, engine in now.items():"),
("duplicates",S,"        if engine not in names:\n            names","        if True:\n            names"),
("ours always",S,"engine=agent.adapter.name if ours else None","engine=agent.adapter.name"),
("ours never",S,"engine=agent.adapter.name if ours else None","engine=None"),
("ours parent not root",S,"parent.root().agent.harness.agents","parent.agent.harness.agents"),
("after attempt with_engines off",S,"        with_engines(parent, journal.began_on(agent.id))  # it may have found a run of its own so\n",""),
("origin engines kept",B,"origin = {key: value for key, value in origin.items() if key != ENGINES}","origin = dict(origin)"),
("origin engines never",B,"        origin[ENGINES] = agent.harness._engines()\n","        pass\n"),
("origin engines always",B,"if runtime.agent.harness.agents.get(agent.id) is agent:  #","if True:  #"),
("_go journal None",B,"journal = None if of_this_harness(record) else Journal(engine=None)","journal = None"),
("ask: note not popped",B,"payload.pop(WENT_ON, [])","payload.get(WENT_ON, [])"),
("ask: since ignored",B,"[*origin.get(ENGINES, {}).items(), *since]","[*origin.get(ENGINES, {}).items()]"),
("ask: origin ignored",B,"[*origin.get(ENGINES, {}).items(), *since]","[*since]"),
("kept_question always",B,"if runtime.task_engines is None or runtime.task_engines.items() >= set(engines):","if runtime.task_engines is None:"),
("of_this_harness None",B,"return origin is None or ENGINES in origin","return origin is not None and ENGINES in origin"),
("agui code","agui/__init__.py","result, message, code = None, str(exc), exc.code","result, message, code = None, str(exc), RUN_ABORTED"),
("a2a","a2a/executor.py","except EngineChanged as exc:","except ZeroDivisionError as exc:"),
]
sel=sys.argv[1:] 
for name,f,a,b in M:
    s=open(R+f).read()
    if s.count(a)!=1: print("BADMUT",name,s.count(a),flush=True); continue
    open(R+f,"w").write(s.replace(a,b))
    r=subprocess.run(["/tmp/rev8/t/run.sh","mut","-q","-x","--tb=no","tests/integration/test_engine_change_families.py","tests/integration/test_engine_change.py"],capture_output=True,text=True)
    open(R+f,"w").write(s); L=r.stdout.strip().splitlines()
    print("SURVIVED" if r.returncode==0 else "killed",name,"->",L[-1],[l[:140] for l in L if l.startswith(("FAILED","ERROR"))][:1],flush=True)
print("MUTDONE")
