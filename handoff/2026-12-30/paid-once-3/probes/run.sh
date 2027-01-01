#!/bin/bash
# run.sh tip|main script args
case $1 in tip) cd /home/user/ui-paidonce3;; main) cd /tmp/paidonce3/main;; wip) cd /tmp/paidonce3/wip;; mina|minb) cd /tmp/paidonce3/$1;; old) cd /home/user/ui-paidonce2;; esac; shift
TRELLIS_MEMORY_OPENAPI=/tmp/engsmall-memory/docs/openapi.json TMPDIR=/tmp/paidonce3/tmp PYTHONPATH=src:.:/tmp/paidonce3/lib timeout ${T:-60} /tmp/engsmall-venv/bin/python "$@" 2>&1
