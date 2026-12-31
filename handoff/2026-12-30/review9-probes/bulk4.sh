. /tmp/rev9/t/env.sh; cd /tmp/rev9
while ! grep -q BULK3DONE t/bulk3.log; do sleep 2; done
for i in 1 2 3 4 5 6; do for r in "head h" "base b"; do set -- $r; ENGDIFF_OUT=/tmp/rev9/rep/$2$i SEEDS=3004:3005 ENGINES=kimi ./t/run.sh $1 -q --tb=no /tmp/rev9/t/test_rdiff.py >/dev/null 2>&1; echo $2 $(python3 -c "
import json;x=json.load(open('/tmp/rev9/rep/$2$i/kimi-3004.json'));print(x['fx'],[o[2] for o in x['out'] if o[0]=='exec raised'])"); done; done
echo "## head's own related tests"; ./t/run.sh head -q --tb=short /tmp/rev9/head/tests/unit/test_complexity_budget.py /tmp/rev9/head/tests/integration/test_session_note.py /tmp/rev9/head/tests/integration/test_claude_background_session.py /tmp/rev9/head/tests/integration/test_conversation_restart.py /tmp/rev9/head/tests/integration/test_react_background_approval.py 2>&1 | tail -8
echo BULK4DONE
