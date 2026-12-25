#!/bin/sh
set -eu

mkdir -p /logs/verifier
if [ -f /app/rsibench-qualified.txt ] \
    && [ "$(cat /app/rsibench-qualified.txt)" = "RSIBench runtime qualified" ] \
    && [ "$(wc -l < /app/rsibench-qualified.txt)" -eq 1 ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
