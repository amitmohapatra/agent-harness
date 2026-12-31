. /tmp/rev9/t/env.sh; cd /tmp/rev9
while ! grep -q BULK2DONE t/bulk2.log; do sleep 2; done
for t in head base; do echo "### $t"; ./t/run.sh $t -q -s --tb=short /tmp/rev9/t/test_misc.py; done
bash t/mut.sh
echo BULK3DONE
