#!/bin/bash
# run.sh <head|base> pytest args
t=$1; shift
cd /tmp/rev8/$t && PYTHONPATH=/tmp/rev8/$t/src:/tmp/rev8/$t:/tmp/rev8/t TMPDIR=/tmp/rev8/tmp TRELLIS_MEMORY_OPENAPI=/tmp/engsmall-memory/docs/openapi.json /tmp/engsmall-venv/bin/python -m pytest -c /tmp/rev8/$t/pyproject.toml --rootdir=/tmp/rev8 -p no:cacheprovider "$@"
