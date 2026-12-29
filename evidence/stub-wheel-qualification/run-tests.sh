#!/bin/bash
# Runs the CPU tests of dinkster-inference 17d37945 that touch dinkster_aimdo, once per wheel kind.
LANE=$LANE
cd $LANE/aimdo-stub/inference-17d3
FILES=$(grep -l 'dinkster_aimdo' tests-unit/*_test.py tests-unit/comfy_test/*_test.py tests-unit/comfy_test/test_*.py | sort -u | tr '\n' ' ')
for k in stub native; do
  timeout 1500 bwrap --ro-bind / / --dev /dev --tmpfs /tmp --unshare-net --die-with-parent \
    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
    $LANE/aimdo-stub/venv-$k/bin/python -m pytest -q -p no:cacheprovider -o console_output_style=classic -rfE $FILES \
    > $LANE/aimdo-stub/logs/tests-$k.log 2>&1
  echo "$k exit=$?" >> $LANE/aimdo-stub/logs/tests-exit.txt
done
