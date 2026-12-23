"""trigger.txt as the workflow's job matrix: one job per ``stage:`` line.

Format (one item a line; blank lines and lines starting ``#`` are skipped):

    parallel: 8            # optional, first: how many jobs run at once (1-10, default 6)
    stage: 2b              # a job: this stage...
    args: --sizes medium   # ...with these args (optional; binds to the stage line above it)
    stage: 7

Strict: a stage must be a known one, args only letters, digits, ``-_,=.`` and spaces (run.sh
checks each again), at most 60 jobs; anything else is refused with the line it is on.

    python3 matrix.py <trigger.txt>   -> prints {"parallel": N, "include": [...]} as one line
"""

from __future__ import annotations

import json
import re
import sys

STAGES = ("1", "1b", "2", "2b", "3", "4", "5", "6", "7", "7b", "8", "9", "10", "11")
ARGS = re.compile(r"^[A-Za-z0-9_,=. -]+$")
MOST_JOBS = 60


class Refused(ValueError):
    pass


def parse(text: str) -> dict[str, object]:
    parallel, jobs = 6, []
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if not sep:
            raise Refused(f"line {n}: not 'key: value'")
        if key == "parallel":
            if jobs or not re.fullmatch(r"[0-9]{1,2}", value) or not 1 <= int(value) <= 10:
                raise Refused(f"line {n}: 'parallel: N' comes first, N from 1 to 10")
            parallel = int(value)
        elif key == "stage":
            if value not in STAGES:
                raise Refused(f"line {n}: no stage {value[:20]!r} (one of {', '.join(STAGES)})")
            jobs.append({"stage": value, "args": ""})
        elif key == "args":
            if not jobs or jobs[-1]["args"]:
                raise Refused(f"line {n}: 'args:' follows its 'stage:' line, once")
            if not ARGS.fullmatch(value) or len(value) > 300:
                raise Refused(f"line {n}: args may hold only letters, digits, - _ , = . and spaces")
            jobs[-1]["args"] = value
        else:
            raise Refused(f"line {n}: unknown key {key[:20]!r} (parallel, stage, args)")
    if not jobs:
        raise Refused("no 'stage:' line")
    if len(jobs) > MOST_JOBS:
        raise Refused(f"{len(jobs)} jobs: at most {MOST_JOBS}")
    seen = set()
    for i, job in enumerate(jobs, start=1):
        # the concurrency group: the same stage with the same args never runs twice at once
        key = re.sub(r"[^A-Za-z0-9]+", "-", f"{job['stage']} {job['args']}").strip("-").lower()
        if key in seen:
            raise Refused(f"stage {job['stage']} with args {job['args']!r} twice in one trigger")
        seen.add(key)
        job |= {"i": i, "key": key[:120]}
    return {"parallel": parallel, "include": jobs}


if __name__ == "__main__":
    try:
        with open(sys.argv[1], encoding="utf-8") as f:
            print(json.dumps(parse(f.read())))
    except (Refused, UnicodeDecodeError) as exc:
        print(f"::error::trigger.txt refused: {exc}")
        sys.exit(1)
