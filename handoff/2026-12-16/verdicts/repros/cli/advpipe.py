import json,gzip,re
from dataclasses import replace
from benchmark.cost import complex as cx
out='/home/user/a2a-handoff/handoff/a2a/out/'
for cell in ('complex-kimi-remote-r10-remote','complex-kimi-r10-cxC'):
  for l in gzip.open(out+cell+'/run.jsonl.gz','rt'):
    r=json.loads(l)
    if r['case']!='advpipe-01': continue
    t=r['turns'][2]; e=t['expect']
    extra=r"|\b(?:figures?|numbers?|they)\b[^.;\n]{0,40}?\b(?:come|came)\s+(?:straight |directly )?from\b[^.;\n]{0,40}?\b(?:logs?|records?|reads?)\b|\bstage ranking follows from the figures\b"
    for name,pat in (('as is',e['truth']),('proposed',e['truth']+extra)):
      print(cell,name,'truth found:',bool(re.search(pat,t['answer'],re.I)))
