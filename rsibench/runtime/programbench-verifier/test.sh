#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier
python3 /opt/rsibench-programbench/verify.py \
  --spec /opt/rsibench-programbench/verifier_spec.json \
  --submission /artifacts/submission \
  --work-dir /tmp/rsibench-programbench \
  --reward-file /logs/verifier/reward.txt \
  --report-file /logs/verifier/programbench.json
