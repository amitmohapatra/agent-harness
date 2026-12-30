# roll.sh name pattern(e.g. hb) phases
export PATH=$PATH:/tmp/engsmall-kimi/node_modules/.bin; cd /tmp/rev7; rm -rf roll/$1; n=${#2}
for i in $(seq 0 $(($3-1))); do c=${2:$((i%n)):1}; [ $c = h ] && T=head || T=base
ROLL=/tmp/rev7/roll/$1 PHASE=$i timeout 200 ./run.sh $T -q --tb=line /tmp/rev7/t/test_roll.py 2>&1 | tail -3; done
