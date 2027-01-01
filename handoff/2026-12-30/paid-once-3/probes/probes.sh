cd /tmp/paidonce3
t=$1
p(){ echo "=== $*"; T=${TT:-25} ./run.sh $t "$@" 2>&1 | grep -v "no desc" | cut -c1-330 | tail -6; }
V=/tmp/rev16/p; W=/tmp/rev15/p
p $V/elicit_default.py; p $V/tool_ask.py read; p $V/tool_ask_ok.py write; p $V/tool_ask_ok.py irreversible
p $V/limit_raw.py x; p $V/raw_third.py .3 .1; p $V/desk.py
p $W/sibling_dep.py; for m in depends own_question_closure gone; do p $W/misc.py $m; done
p $W/growth.py; p $W/sub_again2.py node .1
