import subprocess,sys
R="/tmp/rev8/mut/src/trellis/harness/"
M=[("no session reset on refusal","pipeline.py","        journal.session, journal.transcripts = None, {}\n","        pass\n"),
("kept.engine dropped","pipeline.py","        kept.engine = journal.engine\n",""),
("last-turn engine check off","pipeline.py","if kept.engine is not None and kept.engine != agent.adapter.name:","if False:"),
("nested engines dropped","subagents.py","{agent.id: child.engine, **nested}","{agent.id: child.engine}"),
("finished child stays waiting","subagents.py","waiting = {k: v for k, v in (parent.waiting or {}).items() if k != result.run_id}","waiting = dict(parent.waiting or {})"),
("rewound engine dropped","journal.py","            engine=self.engine,\n",""),
("spent_alone engine dropped","journal.py","        engine=journal.engine,\n",""),
("child journal unstamped","subagents.py","Journal(engine=agent.adapter.name)","Journal()"),
("model_fields_set check off","pipeline.py","if not journal.model_fields_set:","if journal.engine is None:"),
("cancel refused too","agent.py"," and resolution.decision is not InterruptDecision.CANCEL",""),
("agui code dropped","agui/__init__.py","result, message, code = None, str(exc), exc.code","result, message, code = None, str(exc), RUN_ABORTED"),
("a2a ask again off","a2a/executor.py","except EngineChanged as exc:","except ZeroDivisionError as exc:")]
for name,f,a,b in M:
    s=open(R+f).read(); assert s.count(a)==1,(name,s.count(a)); open(R+f,"w").write(s.replace(a,b))
    r=subprocess.run(["/tmp/rev8/run.sh","mut","-q","-x","--tb=no","tests/integration/test_engine_change.py"],capture_output=True,text=True)
    open(R+f,"w").write(s); print(name,"->",r.stdout.strip().splitlines()[-1],[l for l in r.stdout.splitlines() if l.startswith("FAILED")][:1],flush=True)
