import csv,sys,re
case,turn=sys.argv[1],sys.argv[2]
rows=[r for r in csv.DictReader(open('/home/user/a2a-scratch/verdicts/rep-1140/questions.csv')) if r['case']==case and str(r['turn'])==turn]
for r in sorted(rows,key=lambda r:(r['process'].split('-r')[-1][:2],r['adapter'],r['process'])):
    m=re.search(r'-r(\d+)-',r['process']); 
    print(f"{('r'+m.group(1)) if m else '?':4} {r['adapter']:16} {r['passed']:5} {r['process']:45} | {r['output'][:int(sys.argv[3]) if len(sys.argv)>3 else 120]!r}")
