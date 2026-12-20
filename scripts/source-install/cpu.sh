#!/usr/bin/env bash
# Sourced by the Linux and macOS installers. The caller owns and cleans $scratch.
# Pass fy_cpu_flags to CMake as one C_FLAGS string, never as shell source.
fy_cpu_detect() {
  local compiler="${CC:-cc}" dir arch flag label
  fy_cpu_flags=''
  fy_cpu_label='Portable (runtime CPU dispatch)'
  if [[ ${tune:-native} == portable ]]; then
    return 0
  fi
  if [[ -z ${scratch:-} || ! -d $scratch ]]; then
    printf '%s\n' 'CPU detection requires an existing scratch directory.' >&2
    return 1
  fi
  dir=$(mktemp -d "$scratch/cpu-probe.XXXXXXXX") || return 1
  cat >"$dir/probe.c" <<'C' || return 1
#include <stdio.h>

/* Identify the compiler target first. Then exercise actual instructions in
   the tuned build, even under optimization or process translation. */
#if defined(__x86_64__)
#define ARCH "x86_64"
#include <immintrin.h>
#elif defined(__aarch64__) || defined(__arm64__)
#define ARCH "arm64"
#include <arm_neon.h>
#else
#define ARCH "other"
#endif

int main(void) {
#ifndef FY_TUNED
    puts(ARCH);
#elif defined(__AVX2__) && defined(__F16C__)
    /* Match the x86 dispatch prerequisites in backend/core/cpu_kernels.c. */
    volatile __m128i half = _mm_set1_epi16(0x3c00);
    __m256 x = _mm256_cvtph_ps(half);
#if defined(__FMA__)
    x = _mm256_fmadd_ps(x, x, _mm256_setzero_ps());
#define EXTRA " + FMA"
#else
#define EXTRA ""
#endif
    volatile __m256i y = _mm256_add_epi32(_mm256_cvtps_epi32(x), _mm256_set1_epi32(1));
    if (_mm256_extract_epi32(y, 7) != 2) return 1;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    volatile __m512i z = _mm512_set1_epi16(1);
    if (_mm512_cmpeq_epi16_mask(_mm512_add_epi16(z, z), _mm512_set1_epi16(2)) != 0xffffffffU)
        return 1;
    puts(ARCH " AVX-512F/BW + AVX2 + F16C" EXTRA);
#else
    puts(ARCH " AVX2 + F16C" EXTRA);
#endif
#elif defined(__AVX__)
    /* Older Intel CPUs still get compiler tuning and portable kernels. */
    volatile __m256 x = _mm256_set1_ps(1.0f);
    volatile __m256 y = _mm256_add_ps(x, x);
    if (_mm256_movemask_ps(_mm256_cmp_ps(y, _mm256_set1_ps(2.0f), _CMP_EQ_OQ)) != 255)
        return 1;
    puts(ARCH " AVX (portable kernels)");
#elif defined(__SSE2__)
    volatile __m128i x = _mm_set1_epi32(1);
    volatile __m128i y = _mm_add_epi32(x, x);
    if (_mm_cvtsi128_si32(y) != 2) return 1;
    puts(ARCH " SSE2 (portable kernels)");
#elif defined(__ARM_NEON)
    volatile int32x4_t x = vdupq_n_s32(1);
    volatile int32x4_t y = vaddq_s32(x, x);
    if (vgetq_lane_s32(y, 3) != 2) return 1;
    puts(ARCH " NEON");
#else
    puts(ARCH " native");
#endif
    return 0;
}
C

  if ! "$compiler" -std=c17 -O2 "$dir/probe.c" -o "$dir/baseline" ||
     ! arch=$("$dir/baseline"); then
    printf 'Cannot compile and run a C probe with "%s". Check CC and execute permissions in %s.\n' "$compiler" "$scratch" >&2
    return 1
  fi
  case "$arch" in
    x86_64) flag=-march=native ;;
    arm64)  flag=-mcpu=native ;;
    *) return 0 ;;
  esac

  # Keep the backend's NaN checks and rounding behavior. Only the local build
  # gets native flags. Portable builds retain the backend's runtime dispatch.
  if "$compiler" -std=c17 -O2 -Werror "$flag" -ffp-contract=off -DFY_TUNED \
       "$dir/probe.c" -o "$dir/tuned" 2>"$dir/tuned.log" &&
     label=$(ulimit -c 0 && "$dir/tuned") && [[ $label == "$arch "* ]]; then
    fy_cpu_flags="$flag -ffp-contract=off"
    fy_cpu_label=$label
  else
    printf 'Native CPU probe failed for %s. Using portable CPU dispatch.\n' "$flag" >&2
  fi
}
