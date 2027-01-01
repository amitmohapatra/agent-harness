# rep.sh tree mode shape point N  -> tallies
for i in $(seq $5); do /tmp/paidonce3/run.sh $1 /tmp/paidonce3/p/steps.py $2 $3 $4; done | awk '{k=$3; for(i=4;i<=8;i++)k=k" "$i; print k, $9, $10}' | cut -c1-120 | sort | uniq -c
