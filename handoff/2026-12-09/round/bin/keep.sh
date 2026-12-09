#!/bin/bash
# Copy what is paid for to /var/tmp/a2a-keep/ (same layout as $A). Never deletes anything.
A=/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a
K=/var/tmp/a2a-keep
mkdir -p "$K/out" "$K/run" "$K/report"
free=$(df -Pm /home/user | awk 'NR==2{print $4}')
for d in "$A"/out/*/; do
  n=$(basename "$d"); mkdir -p "$K/out/$n"
  for f in "$d"run.json "$d"run.jsonl "$d"run.md "$d"run.replaced.jsonl "$d"run.folders.json; do
    [ -f "$f" ] && cp -p "$f" "$K/out/$n/"
  done
  [ -d "$d"run.cells ] && cp -rp "$d"run.cells "$K/out/$n/"
  if [ "$free" -gt 600 ]; then
    for f in "$d"*.requests.jsonl.gz; do [ -f "$f" ] && cp -p "$f" "$K/out/$n/"; done
  fi
done
for r in "$A"/run/*/; do
  n=$(basename "$r")
  for f in "$r"kimi-models.txt "$r"kimi-reply-models.txt "$r"kimi-usage.jsonl "$r"kimi-tools.jsonl "$r"kimi-record-kinds.txt; do [ -f "$f" ] && { mkdir -p "$K/run/$n"; cp -p "$f" "$K/run/$n/"; }; done
  if [ -d "$r"xdg-data/trellis/claude ]; then
    mkdir -p "$K/run/$n"
    (cd "$r" && find xdg-data/trellis/claude -name '*.jsonl' -path '*projects*' -print0 | tar --null -czf "$K/run/$n/claude-sessions.tgz" -T - 2>/dev/null)
  fi
done
for f in status status.smoke load.txt waves.txt accept.jsonl PLAN.txt; do [ -f "$A/$f" ] && cp -p "$A/$f" "$K/"; done
cp -rp "$A/bin" "$K/"
cp -rp "$A/report/." "$K/report/"
echo "kept -> $K ($(du -sh $K | cut -f1)), free ${free} MB"
