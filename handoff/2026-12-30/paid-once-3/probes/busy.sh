# busy.sh N SECONDS : N busy loops, which end themselves
for i in $(seq $1); do timeout $2 python3 -c "while True: pass" & done; wait
