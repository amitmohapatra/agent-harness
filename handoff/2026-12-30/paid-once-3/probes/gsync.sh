cd /tmp/paidonce3; for t in $*; do for L in 0 1; do
for m in worker inproc; do f=g_${t}_graphsync_${m}_$L.txt; : > $f; for sh in gather group; do for p in resuming resumed before saving executing after recorded; do [ $m$p = inprocsaving ] && continue
KID=graphsync LAPSE=$L T=150 ./run.sh $t $PWD/p/steps4.py $m $sh $p >> $f; done; done
echo "$t graphsync $m lapse=$L rows $(wc -l <$f) unreached $(grep -c 'NOT REACHED' $f) again $(grep -v 'NOT REACHED' $f|grep -c AGAIN) twice $(grep -v 'NOT REACHED' $f|grep -c TWICE) notpaid $(grep -v 'NOT REACHED' $f|grep -c NOT-PAID) left $(grep -v 'NOT REACHED' $f|grep -cE 'LEFT|ORPH') err $(grep -cE 'Trace| ERR |TimeoutError' $f)"; done; done; done
