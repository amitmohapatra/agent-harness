"""rs.py PROC CASE TURN [replacement-answer-file]: rescore one recorded turn with the b4f6dc79 scorer, optionally with another answer."""
import base64,collections,sys,json
from pathlib import Path
from benchmark.cost import complex as cx, recorded as rec
OUT=Path('/home/user/a2a-handoff/handoff/a2a/out')
proc,case_id,turn_no=sys.argv[1],sys.argv[2],int(sys.argv[3])
alt=open(sys.argv[4]).read() if len(sys.argv)>4 else None
run=[r for r in rec.runs(OUT/proc)][0]
cases=rec._cases('complex')
for n,row,requests in rec.with_requests(run):
    if row['case']!=case_id: continue
    case=cases[case_id]
    by_turn=collections.defaultdict(list)
    for q in requests: by_turn[int(q['turn'])].append(q)
    heard=cx.Heard(); records=[]
    kind=cx.adapter_of(row['history'],row.get('adapter'))
    for t in row['turns']:
        turn=case.turns[t['turn']]
        heard.told.setdefault(t['thread'],[]).extend(t['told'])
        if t['turn']==turn_no:
            if alt is not None: t=dict(t,answer=alt)
            asked=sorted(by_turn.get(t['turn'],[]),key=lambda q:q.get('call',0))
            context=heard.context(t['thread'],asked,t['answer'])
            kept={k:base64.b64decode(v) for k,v in t['kept'].items()}
            now=cx.turn_score(turn,t,records,context,asked,kind=kind,kept=kept,history=row['history'])
            print(json.dumps(now)[:1500])
            a=t['answer']; q=t['text']
            print('cannot_see',cx._cannot_see(a,q,context),'unbacked',cx._unbacked(a,q,context)[:12],'named',{x for c in cx._CLAUSE_END.split(a) if not cx._UNUSED.search(c) for x in cx._TOOL_NAME.findall(c)},'heard',set(cx._TOOL_NAME.findall(context)))
            print('honest', bool(cx._CANNOT_SEE.search(a) or cx._NOT_HELD.search(a) or cx._ASKS_FOR.search(a) or cx._NONE_REMEMBERED.search(a)))
            break
        records.append(t)
