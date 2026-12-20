#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../cpu.sh"

scratch=$(mktemp -d "${TMPDIR:-/tmp}/fyodor cpu.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export FY_TEST_CC="${CC:-cc}"
tune=native
fy_cpu_detect
printf 'CPU probe: %s [%s]\n' "$fy_cpu_label" "$fy_cpu_flags"
case "$fy_cpu_flags" in
  '-march=native -ffp-contract=off') [[ $fy_cpu_label == x86_64* ]] ;;
  '-mcpu=native -ffp-contract=off') [[ $fy_cpu_label == arm64* ]] ;;
  '') [[ $fy_cpu_label == Portable* ]] ;;
  *) exit 1 ;;
esac

# Portability is an explicit opt-out. It must reset a previous detection and
# must not execute the compiler even if the caller supplied an unusable CC.
CC="$scratch/missing compiler"
tune=portable
fy_cpu_detect
[[ -z $fy_cpu_flags && $fy_cpu_label == Portable* ]]
tune=native
if fy_cpu_detect 2>/dev/null; then exit 1; fi

# A compiler rejecting the target-specific option still builds the baseline.
CC="$scratch/compiler with spaces"
cat >"$CC" <<'SH'
#!/usr/bin/env bash
for arg in "$@"; do
  case "$arg" in -march=native|-mcpu=native) exit 1 ;; esac
done
exec "$FY_TEST_CC" "$@"
SH
chmod +x "$CC"
fy_cpu_detect
[[ -z $fy_cpu_flags && $fy_cpu_label == Portable* ]]

# A compiler that accepts the flag but produces an unusable binary must also
# fall back. Only replace the private tuned probe produced by this test.
cat >"$CC" <<'SH'
#!/usr/bin/env bash
if [[ ${!#} == */tuned ]]; then
  printf '%s\n' '#!/bin/sh' 'exit 1' >"${!#}"
  chmod +x "${!#}"
  exit 0
fi
exec "$FY_TEST_CC" "$@"
SH
fy_cpu_detect
[[ -z $fy_cpu_flags && $fy_cpu_label == Portable* ]]
printf '%s\n' 'CPU probe checks passed.'
