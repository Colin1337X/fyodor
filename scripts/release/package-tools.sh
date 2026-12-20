#!/usr/bin/env bash
set -euo pipefail

name="$ASSET-tools"
stage="$RUNNER_TEMP/$name"
mkdir -p "$stage/companions"
cp LICENSE frontend/public/theme-licenses.txt "$stage/"
cp build-cpu/companions/*.mjs "$stage/companions/"
for tool in fyodor fyodor-tui fyodor-plan fyodor-bench fyodor-backend fyodor-train; do
  install -m 755 "build-cpu/$tool" "$stage/$tool"
  if [[ "$(uname)" == Darwin ]]; then
    codesign --force --sign - --timestamp=none "$stage/$tool"
    codesign --verify --strict "$stage/$tool"
  fi
done
export COPYFILE_DISABLE=1
tar -czf "dist/$name.tar.gz" -C "$RUNNER_TEMP" "$name"
check=$(mktemp -d)
tar -xzf "dist/$name.tar.gz" -C "$check"
node scripts/release/smoke-backend.mjs "$check/$name"
"$check/$name/fyodor" train --capabilities
node backend/tests/agent_workflow.mjs "$check/$name/fyodor"
