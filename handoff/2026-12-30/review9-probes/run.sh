#!/bin/bash
# run.sh <head|base> pytest args
t=$1; shift
cd /tmp/rev9/$t && TREE=/tmp/rev9/$t PYTHONPATH=/tmp/rev9/$t/src:/tmp/rev9/$t:/tmp/rev9/t TMPDIR=/tmp/rev9/tmp TRELLIS_MEMORY_OPENAPI=/tmp/engsmall-memory/docs/openapi.json /tmp/engsmall-venv/bin/python -m pytest -c /tmp/rev9/$t/pyproject.toml --rootdir=/tmp/rev9 -p no:cacheprovider "$@"
