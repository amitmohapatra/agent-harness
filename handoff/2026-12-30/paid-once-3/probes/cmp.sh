cd /tmp/paidonce3
for t in main tip turns; do
 { for s in gather group openai nest graph; do T=170 ./run.sh $t /tmp/paidonce3/p/sweep.py $s | cut -c1-500; done; } > sw_$t.txt &
done; wait; echo sweep done
