cd /tmp/rev8
for i in 1 2 3 4 5 6 7 8; do for r in "head h" "base b"; do set -- $r; ENGDIFF_OUT=/tmp/rev8/rep/$2$i SEEDS=1005:1006 ENGINES=par-children ./t/run.sh $1 -q --tb=no /tmp/rev8/t/test_rdiff.py >/dev/null 2>&1; echo $2 $(python3 -c "
import json;x=json.load(open('/tmp/rev8/rep/$2$i/par-children-1005.json'));print([o[1:] for o in x['out'] if o[0] in('end',)], sorted(map(str,x['fx'])))" | cut -c1-330); done; done
