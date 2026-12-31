# rollrep.sh label tree1 tree2 seed reps
for k in $(seq $5); do rm -rf /tmp/engsmall/roll/z; for i in $(seq 0 13); do T=$2; [ $((i%2)) = 1 ] && T=$3
ONLY=$4 OPSF=/dev/null EN=par-children ROLL=/tmp/engsmall/roll/z PHASE=$i /tmp/engprobe.sh $T -q --tb=line /tmp/engprobes/test_rollops.py >/dev/null 2>&1; done
python3 -c "
import json,hashlib;x=json.load(open('/tmp/engsmall/roll/z/par-children-$4/m.json'));print('$1',$4,hashlib.md5(json.dumps([x['out'],sorted(map(str,x['fx']))]).encode()).hexdigest()[:6])"; done
