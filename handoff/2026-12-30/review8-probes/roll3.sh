cd /tmp/rev8
roll(){ n=$1-$2-$3; rm -rf roll2/$n; echo "## shape=$1 trees=$2 changed=$3"; for i in 0 1 2; do c=${2:$i:1}; [ $c = h ] && T=head || T=base
 SHAPE=$1 PHASE=$i NAME=$n CHG=$3 timeout 100 ./t/run.sh $T -q -s --tb=short /tmp/rev8/t/test_p4.py 2>&1 | grep -E "P:|FAILED|^E " | cut -c1-300; done; }
for a in "late hbh 0" "late hhh 0" "late bbb 0"; do roll $a; done
