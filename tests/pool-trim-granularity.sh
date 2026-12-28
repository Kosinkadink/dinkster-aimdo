#!/bin/bash
# Every shape with every request of tests/pool-trim-granularity-cuda.py, one process each,
# alone on the one visible CUDA device:
#
#   tests/pool-trim-granularity.sh <python with PyTorch> <directory for the logs>
#
# The requests that trim nothing run first. Stops at the first trial that does not exit 0,
# at a device that another process uses or that did not get its memory back, and before a
# trial that could end later than LIMIT seconds (540) after the start. A log is cut at
# 256 KiB. trials.jsonl in the directory gets each trial's line.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$1
LOGS=$2
LIMIT=${LIMIT:-540}
START=$(date +%s)
export PYTHONPATH=$ROOT PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 PYTORCH_ALLOC_CONF=backend:cudaMallocAsync
export POOL_TRIM_LIB_SHA256=$(sha256sum "$ROOT/dinkster_aimdo/aimdo.so" | cut -d' ' -f1)
mkdir -p "$LOGS" && : > "$LOGS/trials.jsonl" || exit 3
cd "$ROOT" || exit 3

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
others() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l; }

echo "source $(git rev-parse HEAD) changed=[$(git status --short | tr '\n' ' ')] library $POOL_TRIM_LIB_SHA256"
echo "device $(nvidia-smi --query-gpu=uuid,name,memory.used,memory.total --format=csv,noheader) visible=${CUDA_VISIBLE_DEVICES:-unset}"
BASE=$(used)
if [ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)" != 1 ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "STOP: more than one device and none chosen"; exit 3
fi
if [ "$(others)" != 0 ]; then
    echo "STOP: another process computes on the device"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; exit 3
fi

for request in zero small mid half exact; do
    for shape in blocks one mixed; do
        if [ $(( $(date +%s) - START + 45 )) -gt "$LIMIT" ]; then
            echo "STOP: no time left for $shape $request"; exit 5
        fi
        timeout 40 "$PY" -u tests/pool-trim-granularity-cuda.py $shape $request 2>&1 | head -c 262144 > "$LOGS/$shape-$request.log"
        code=${PIPESTATUS[0]}
        grep -a '^POOL_TRIM_TRIAL ' "$LOGS/$shape-$request.log" | cut -d' ' -f2- >> "$LOGS/trials.jsonl"
        echo "$shape $request: exit $code, device has $(used) MiB in use ($BASE before), $(( $(date +%s) - START )) s"
        if [ "$code" != 0 ]; then
            echo "STOP: $shape $request"; tr -cd '\11\12\15\40-\176' < "$LOGS/$shape-$request.log" | tail -15 | cut -c1-600; exit 4
        fi
        if [ "$(others)" != 0 ] || [ "$(used)" -gt $(( BASE + 64 )) ]; then
            echo "STOP: the device did not get its memory back after $shape $request"; exit 4
        fi
    done
done
echo "POOL-TRIM-GRANULARITY-DONE $(wc -l < "$LOGS/trials.jsonl") trials, $(du -sk "$LOGS" | cut -f1) KiB of logs, $(( $(date +%s) - START )) s"
