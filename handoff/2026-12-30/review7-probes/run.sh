#!/bin/bash
# run.sh <head|base> pytest args
t=$1; shift
cd /tmp/rev7/$t && TMPDIR=/tmp/rev7/tmp PYTHONPATH=/tmp/rev7/$t/src:/tmp/rev7/$t:/tmp/rev7/t /tmp/engsmall-venv/bin/python -m pytest -c /tmp/rev7/$t/pyproject.toml --rootdir=/tmp/rev7 -p no:cacheprovider "$@"
