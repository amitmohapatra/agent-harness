import subprocess,os
R='/tmp/paidonce3/mut/src/trellis/harness/'
M=[("fence close","pipeline.py","waits on it\n    runtime.close()\n","waits on it\n"),
("saving_ended","pipeline.py","    await runtime.saving_ended()\n",""),
("cut_short","pipeline.py","if paused and runtime.cut_short:","if False:"),
("settles","pipeline.py","not (paused or _parent_over","not (_parent_over"),
("taken back at end","pipeline.py","record.awaiting and waits_with(record.awaiting):","False:"),
("rewind strips","pipeline.py",'kept = journal.model_copy(update={"children": {}})','kept = journal.model_copy()'),
("waits","subagents.py","    asking = pausing(parent)\n    if asking is None","    asking = pausing(parent)\n    if True"),
("failure closes","pipeline.py","        runtime.close()\n        failure","        failure"),
("graph pending","pipeline.py","    runtime.pending = pending  #","    pass  #"),
("parent failed","pipeline.py","late or any(run.closed for run in lineage(parent))","late"),
("again never","pipeline.py","runtime.again = not written.status.final","pass"),
("again as retryable","pipeline.py","runtime.again = not written.status.final","runtime.again = bool(runtime.worker_id and error and error.retryable)"),
("begins","tools/bridge.py","        runtime.begins(tool.name)\n",""),
("not begun","tools/bridge.py","        runtime.begins(tool.name, False)\n",""),
("over goes","runtime.py","        if not cut:\n            for asked_for","        if False:\n            for asked_for"),
("cut stays","runtime.py","        if not cut:\n            for asked_for","        if True:\n            for asked_for"),
("result drops","subagents.py","            del asked_for[key]  #","            pass  #"),
("only approved","journal.py","""            and self.answers[key][-1]["decision"]
            in (InterruptDecision.APPROVE, InterruptDecision.EDIT)
""",""),
("only asked","journal.py","            and key in self.answers\n            and self.answers[key][-1]","            and self.answers[key][-1]"),
("outwaits","subagents.py","deadline + OUTWAITS","deadline"),
("escalate","subagents.py","None if asked.escalate_to else deadline","deadline"),
("parent over after","subagents.py","            await _not_over(agent, asking, run_id)  #","            pass  #"),
("not over before","subagents.py","or not (await _not_over(agent, asking, run_id))",""),
("own calls","subagents.py","    if own.calls:\n","    if False:\n"),
("answer taken","subagents.py","    if journal.pending is None:\n        return None\n    asked, cursor","    if True:\n        return None\n    asked, cursor"),
("spent alone","subagents.py","    if record.run_id in children and not record.final:","    if False:"),
("hands_on fence","runtime.py",'''            if any(run.closed for run in lineage(self)):
                raise asyncio.CancelledError("the run paused or failed")
''',""),
("hands_on kept","runtime.py","            self.replay.journal.children[run_id] = journal\n",""),
("one turn refuse","runtime.py","        await asyncio.sleep(0)  # the run's own",  "        # the run's own"),
("one turn start","runtime.py","            await asyncio.sleep(0)  # a cancellation","            # a cancellation"),
("under way waits","runtime.py","                if any(stops.intersection(lineage(run)) for run, _, _ in root._making.values()):","                if False:"),
("inbox","harness.py","and (s.awaiting is None or waits_with(s.awaiting) is None)",""),
]
import sys
for n,f,a,b in M:
    if sys.argv[1:] and n not in sys.argv[1:]: continue
    s=open(R+f).read()
    if s.count(a)!=1: print(n,"NO MATCH",s.count(a)); continue
    open(R+f,'w').write(s.replace(a,b))
    o=subprocess.run(["/tmp/paidonce3/t.sh","-x","-o","timeout=20","tests/integration/test_paid_once.py","--tb=no"],env={**os.environ,"D":"/tmp/paidonce3/mut","T":"120"},capture_output=True,text=True).stdout
    open(R+f,'w').write(s)
    l=[x for x in o.splitlines() if x.startswith("FAILED")]
    print(f"{n:20}", "KILLED "+l[0][45:150] if l else "SURVIVED "+o.splitlines()[-1] if o else "timeout",flush=True)
