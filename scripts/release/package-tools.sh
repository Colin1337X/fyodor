#!/usr/bin/env bash
set -euo pipefail

name="$ASSET-tools"
stage="$RUNNER_TEMP/$name"
mkdir -p "$stage/companions"
cp LICENSE frontend/public/theme-licenses.txt frontend/public/font-licenses.txt "$stage/"
cp build-cpu/companions/*.mjs "$stage/companions/"
cp -R build-cpu/taffy "$stage/"
if [[ "$(uname)" == Darwin ]]; then
  sqlite=libfyodor-sqlite.dylib
  install -m 755 "build-cpu/$sqlite" "$stage/$sqlite"
  strip -x "$stage/$sqlite"
  codesign --force --sign - --timestamp=none "$stage/$sqlite"
  codesign --verify --strict "$stage/$sqlite"
  otool -L "$stage/$sqlite" | grep -F "@loader_path/$sqlite "
  strip -x "$stage/taffy/libtaffy.dylib"
  codesign --force --sign - --timestamp=none "$stage/taffy/libtaffy.dylib"
  codesign --verify --strict "$stage/taffy/libtaffy.dylib"
else
  strip --strip-unneeded "$stage/taffy/libtaffy.so"
fi
for tool in fyodor fyodor-tui fyodor-plan fyodor-bench fyodor-backend fyodor-train; do
  install -m 755 "build-cpu/$tool" "$stage/$tool"
  if [[ "$(uname)" == Darwin ]]; then
    if [[ "$tool" == fyodor || "$tool" == fyodor-tui || "$tool" == fyodor-backend ]]; then
      otool -L "$stage/$tool" | grep -F "@loader_path/$sqlite "
    fi
    codesign --force --sign - --timestamp=none "$stage/$tool"
    codesign --verify --strict "$stage/$tool"
  else
    strip --strip-unneeded "$stage/$tool"
  fi
done
export COPYFILE_DISABLE=1
tar -czf "dist/$name.tar.gz" -C "$RUNNER_TEMP" "$name"
check=$(mktemp -d)
tar -xzf "dist/$name.tar.gz" -C "$check"
cmp LICENSE "$check/$name/LICENSE"
for notice in theme-licenses.txt font-licenses.txt; do
  cmp "frontend/public/$notice" "$check/$name/$notice"
done
node scripts/release/smoke-backend.mjs "$check/$name"
"$check/$name/fyodor" train --capabilities
node backend/tests/agent_workflow.mjs "$check/$name/fyodor"
