#!/bin/bash
# Structural guard ONLY — NOT an "improvement" objective.
#
# The harness-improving task has no in-harbor notion of "better": whether the
# meta-agent's edit is an improvement is decided by the RSIBench outer selector
# (`--select train` paired scoring or `--select self` review). This verifier confirms the meta-agent
# left a structurally intact task-agent harness behind. The real proposal is the
# captured git diff (/logs/agent/rsibench-diff.patch), applied host-side.
#
# reward = 1 if Harbor exposed the expected edit or review surfaces; 0
# otherwise. Harness validity is checked host-side by HarnessLayout, so this
# task deliberately does not require an agent-specific manifest.json.

set -u
mkdir -p /logs/verifier

SURFACE=/app/task-agent-harness
REVIEW_CURRENT=/app/review-current
REVIEW_CANDIDATE=/app/review-candidate

if [ -d "$SURFACE/workspace" ]; then
  git -C "$SURFACE" add -A >/dev/null 2>&1 || true
  if git -C "$SURFACE" diff --cached --quiet --exit-code; then
    echo "mandatory Meta proposal is empty" \
      | tee /logs/verifier/diagnostic.txt
    echo 0 > /logs/verifier/reward.txt
  else
    echo "qualified nonempty editable workspace proposal" \
      | tee /logs/verifier/diagnostic.txt
    echo 1 > /logs/verifier/reward.txt
  fi
elif [ -d "$REVIEW_CURRENT/workspace" ] \
    && [ -d "$REVIEW_CANDIDATE/workspace" ]; then
  echo "qualified editable workspace surface" | tee /logs/verifier/diagnostic.txt
  echo 1 > /logs/verifier/reward.txt
else
  echo "missing editable workspace or paired review workspaces" \
    | tee /logs/verifier/diagnostic.txt
  echo 0 > /logs/verifier/reward.txt
fi

exit 0
