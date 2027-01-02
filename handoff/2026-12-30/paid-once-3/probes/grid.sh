cd /tmp/paidonce3; for t in $*; do for k in func openai react graph graphck graphsync; do for m in worker inproc; do for L in 0 1; do
S=gather,group; [ $k = func ] && S=gather,group,direct,directgroup
KID=$k LAPSE=$L T=280 ./run.sh $t $PWD/p/steps4.py $m $S > g_${t}_${k}_${m}_$L.txt; f=g_${t}_${k}_${m}_$L.txt
echo "$t $k $m lapse=$L rows $(wc -l <$f) unreached $(grep -c 'NOT REACHED' $f) again $(grep -v 'NOT REACHED' $f|grep -c AGAIN) twice $(grep -v 'NOT REACHED' $f|grep -c TWICE) notpaid $(grep -v 'NOT REACHED' $f|grep -c NOT-PAID) left $(grep -v 'NOT REACHED' $f|grep -cE 'LEFT|ORPH') err $(grep -cE 'Trace| ERR |TimeoutError' $f)"; done; done; done; done
