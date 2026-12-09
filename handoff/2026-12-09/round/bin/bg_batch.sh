#!/bin/bash
# usage: bg_batch.sh <tag> <batch.sh args...>  detached; pid in $A/pids/batch-<tag>.pid, log $A/log/batch-<tag>.log
A=/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a
tag=$1; shift
mkdir -p "$A/pids" "$A/log"
setsid nohup bash -c 'echo $$ > "$0"; exec "$@"' "$A/pids/batch-$tag.pid" "$A/bin/batch.sh" "$@" >> "$A/log/batch-$tag.log" 2>&1 < /dev/null &
