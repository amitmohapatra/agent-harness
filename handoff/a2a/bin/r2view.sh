#!/bin/bash
# usage: r2view.sh <view-dir> <name-glob>...   e.g. r2view.sh $A/view-r2 'complex-*-r2-*' 'schedules-*-r2-*'
# A folder of symlinks to the matching runs' own files (rows, report, requests, replaced), for
# `python -m benchmark.cost.recorded report <view-dir> <round>`: only those runs, nothing copied.
# A freeconv run's run.cells/ is left out (its rows are in run.jsonl).
A=${A2A_HOME:?set A2A_HOME}
V=${1:?view dir}; shift; [ $# -gt 0 ] || { echo "no name glob"; exit 2; }
rm -rf "$V"; mkdir -p "$V"
for glob in "$@"; do for d in "$A"/out/$glob/; do
  [ -d "$d" ] || continue
  n=$(basename "$d"); mkdir -p "$V/$n"
  for f in "$d"run.json "$d"run.jsonl "$d"run.jsonl.gz "$d"run.requests.jsonl "$d"run.requests.jsonl.gz "$d"run.replaced.jsonl "$d"run.replaced.jsonl.gz; do
    [ -f "$f" ] && ln -s "$f" "$V/$n/"
  done
done; done
echo "$(ls "$V" | wc -l) runs in $V"
