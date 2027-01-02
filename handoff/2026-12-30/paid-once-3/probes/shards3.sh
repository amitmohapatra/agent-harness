cd /home/user/ui-paidonce3
export TRELLIS_MEMORY_OPENAPI=/tmp/engsmall-memory/docs/openapi.json TMPDIR=/tmp/paidonce3/tmp PYTHONPATH=src:.
for i in 1 2 3 4 5 6; do
TEST_SHARD=$i/6 COVERAGE_FILE=/tmp/paidonce3/cov.$i /tmp/engsmall-venv/bin/python -m pytest -q -p no:cacheprovider --timeout 180 -m "not performance and not live and not matrix and not features and not scenario" --cov=trellis.harness --cov-branch --cov-report= --ignore tests/contract/test_native_claude.py --ignore tests/unit/test_bench_complex.py > /tmp/paidonce3/fs$i.txt 2>&1
tail -1 /tmp/paidonce3/fs$i.txt; grep -E "^(FAILED|ERROR)" /tmp/paidonce3/fs$i.txt | cut -c1-200
done
