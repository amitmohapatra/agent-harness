#!/bin/bash
# usage: bg_batch.sh <tag> <batch.sh args...>  detached; pid in $A/pids/batch-<tag>.pid, log $A/log/batch-<tag>.log
A=${A2A_HOME:?set A2A_HOME}
tag=$1; shift
mkdir -p "$A/pids" "$A/log"
setsid nohup bash -c 'echo $$ > "$0"; exec "$@"' "$A/pids/batch-$tag.pid" "$A/bin/batch.sh" "$@" >> "$A/log/batch-$tag.log" 2>&1 < /dev/null &
