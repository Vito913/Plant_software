#!/bin/sh
# Run every test file, three at a time. Usage, from Software/: sh _tools/test.sh
# Exits non-zero if any file fails; an empty test file does not count as a failure.
find tests -name '*_test.py' | sort | xargs -P 3 -I{} sh -c '
out=$(timeout 100 .venv/bin/python -m pytest -q -p no:cacheprovider --tb=line {} 2>&1); code=$?
[ $code -eq 5 ] && code=0
printf "%s\n%s\n" "== {}" "$(printf "%s\n" "$out" | grep -E "^(FAILED|ERROR)|(passed|failed|error|no tests ran).* in ")"
[ $code -eq 0 ]'
