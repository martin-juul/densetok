#!/usr/bin/env bash
# Full test matrix: GCC and Clang, every SIMD level, a no-SIMD build,
# AddressSanitizer + UBSan, ThreadSanitizer, simulated CPU layouts, and ARM64
# under QEMU when a cross compiler is installed.
#
#   scripts/check.sh            (from the repository root; about 10 minutes on two cores)
#
# Needs: g++ (13+), libzstd-dev. Optional: clang++, aarch64-linux-gnu-g++ and
# qemu-aarch64. Builds go to build/check/.
set -u
cd "$(dirname "$0")/.."
B=build/check; mkdir -p $B
V=vocab; P=$V/prefix-8k.json; S=$V/suffix-8k.json
# Test text: this repository's own sources, a few hundred KB of mixed code and prose.
cat include/*.hpp tests/*.cpp examples/*.cpp README.md reference/bpe.ts | sed "s/<|endoftext|>//g" > $B/text.txt  # special tokens are encoded separately; ref wants plain text
CXXF="-std=c++20 -O3 -Wall -Wextra -Wpedantic -pthread -Iinclude"
fail=0
build() { local out=$1; shift; "$@" -o $B/$out 2>$B/$out.log || { echo "BUILD FAILED: $out"; cat $B/$out.log | head -20; exit 1; }
          grep -q "warning:" $B/$out.log && { echo "WARNINGS: $out"; fail=1; }; true; }
run() { "$@" >$B/out.txt 2>&1 || { echo "FAIL: $*"; tail -3 $B/out.txt; fail=1; }; }
tsan_ok() { grep -q "WARNING: ThreadSanitizer" $B/out.txt && { echo "TSAN RACE: $1"; fail=1; }; true; }

build dtk g++ $CXXF tests/dtk_test.cpp -lzstd
build bpe g++ $CXXF tests/bpe_test.cpp
build dtk_nosimd g++ $CXXF -DBPE_NO_SIMD tests/dtk_test.cpp -lzstd
build dtk_asan g++ -std=c++20 -O1 -g -Iinclude -pthread -fsanitize=address,undefined -fno-sanitize-recover=all tests/dtk_test.cpp -lzstd
build dtk_tsan g++ -std=c++20 -O1 -g -Iinclude -pthread -fsanitize=thread tests/dtk_test.cpp -lzstd
bins="dtk"
if command -v clang++ >/dev/null; then build dtk_clang clang++ $CXXF tests/dtk_test.cpp -lzstd; bins="dtk dtk_clang"; fi

for b in $bins; do for l in avx512 avx2 sse2 scalar; do
  BPE_SIMD=$l $B/$b crc >/dev/null 2>&1 || { [ $? = 3 ] && continue; }   # level not supported by this CPU
  export BPE_SIMD=$l
  run $B/$b crc; run $B/$b fuzz; run $B/$b codec $P
  run $B/$b ref $P $B/text.txt; run $B/$b ref $S $B/text.txt
  run $B/$b par $P $B/text.txt $S
  unset BPE_SIMD
done; done
run $B/bpe fuzz
run $B/dtk_nosimd fuzz; run $B/dtk_nosimd codec $P; run $B/dtk_nosimd par $P $B/text.txt $S
run $B/dtk_asan fuzz; run $B/dtk_asan codec $P; run $B/dtk_asan par $P $B/text.txt $S
run $B/dtk_tsan topo; tsan_ok topo
run $B/dtk_tsan par $P $B/text.txt $S; tsan_ok par
# Simulated layouts: hybrid P/E-core chips ("e:" = E-core cluster), several cache domains ("|").
for topo in "0;1;e:2-5" "0,1;e:2-3;e:4-7;8" "0|1" "0;e:2-5|1;e:6-9"; do
  BPE_TOPOLOGY="$topo" run $B/dtk topo
  BPE_TOPOLOGY="$topo" run $B/dtk par $P $B/text.txt $S
  BPE_TOPOLOGY="$topo" run $B/dtk_tsan par $P $B/text.txt $S; tsan_ok "$topo"
done

if command -v aarch64-linux-gnu-g++ >/dev/null && command -v qemu-aarch64 >/dev/null; then
  build dtk_arm64 aarch64-linux-gnu-g++ $CXXF -static -DDTK_NO_ZSTD tests/dtk_test.cpp
  for l in neon scalar; do
    export BPE_SIMD=$l
    run qemu-aarch64 $B/dtk_arm64 crc; run qemu-aarch64 $B/dtk_arm64 codec $P
    run qemu-aarch64 $B/dtk_arm64 ref $P $B/text.txt; run qemu-aarch64 $B/dtk_arm64 par $P $B/text.txt $S
    unset BPE_SIMD
  done
else
  echo "(ARM64 skipped: needs aarch64-linux-gnu-g++ and qemu-aarch64)"
fi
echo "ALL CHECKS: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
