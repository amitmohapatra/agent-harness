# How stage4_cases.json was chosen (run once, by hand): r10 rows from the a2a scratch folder
# (rep-final/questions.jsonl, not in this repository); usage: python3 stage4_select.py <out.json>
import json,collections,sys
rows=[json.loads(l) for l in open('/home/user/a2a-scratch/verdicts/rep-final/questions.jsonl')]
r10=[r for r in rows if '-r10-' in r['process']]
def arm_of(r):
    head=r['process'].split('-r10-')[0]; return head[len(r['suite'])+1:]
cases=collections.defaultdict(lambda: collections.defaultdict(list))
for r in r10:
    cases[(r['suite'],r['case'],r['category'],r['process'].split('-r10-')[1])][arm_of(r)].append(r)
arms=collections.Counter(arm_of(r) for r in r10)
print(arms)
MAIN=['react','react-deep','langgraph','graph','deepagents','openai','openai-sandbox','claude','kimi']
GROUPS={
 'skills': lambda s,c,cat,n: s=='skills',
 'asking': lambda s,c,cat,n: s=='asking',
 'schedules': lambda s,c,cat,n: s=='schedules',
 'large-data': lambda s,c,cat,n: s=='complex' and cat in ('long_data','layers','skill_tables','adv_data'),
}
for g,f in GROUPS.items():
    by=collections.defaultdict(list)
    for (s,c,cat,n),per in cases.items():
        if not f(s,c,cat,n): continue
        ran=[a for a in MAIN if a in per]
        ok=[a for a in ran if all(x['passed'] for x in per[a])]
        by[cat].append((c,n,len(ran),len(ok),ran))
    for cat,l in sorted(by.items()):
        full=[x for x in l if x[2]==x[3]]
        print(g,cat,'cases',len(l),'passed on every arm that ran it',len(full),'arms',sorted(set(len(x[2] if False else x[4]) for x in l)))
PICK={'skills':['pick','reworded','follow','tools','scope'],
      'asking':['ask','act','shape','risky','frontend'],
      'schedules':['schedule','manage','hard','fired','ends'],
      'large-data':['long_data','long_data','layers','skill_tables','adv_data']}
chosen=[]
for g,cats in PICK.items():
    used=set()
    for cat in cats:
        pool=sorted((c,n,per) for (s,c,ct,n),per in cases.items() if GROUPS[g](s,c,ct,n) and ct==cat
                    and all(all(x['passed'] for x in per[a]) for a in MAIN if a in per)
                    and sum(a in per for a in MAIN)>=8 and c not in used)
        pool.sort(key=lambda x: (cat=='layers' and 'large' not in x[0], x[0]))
        c,n,per=pool[0]; used.add(c)
        suite=next(iter(per.values()))[0]['suite']
        chosen.append({'group':g,'suite':suite,'category':cat,'case':c,'r10_process':n,
          'r10':{a:{'passed':all(x['passed'] for x in per[a]),'turns':len(per[a]),
                    'usd':round(sum(x['cost_usd'] or 0 for x in per[a]),6)} for a in MAIN if a in per}})
tot=collections.Counter()
for x in chosen:
    for a,v in x['r10'].items(): tot[a]+=v['usd']
print(json.dumps([(x['group'],x['case'],x['r10_process'],len(x['r10'])) for x in chosen]))
print({a:round(v,3) for a,v in tot.items()}, round(sum(tot.values()),3))
json.dump(chosen,open(sys.argv[1],'w'),indent=1)
