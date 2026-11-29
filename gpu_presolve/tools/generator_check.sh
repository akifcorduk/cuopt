#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The models and the results of the campaign tools of one build, written so that two builds
# (two machines, two compilers, two commits) can be compared file by file: a failing seed of a
# campaign on one machine is reproduced on another only when both generate the same model for it.
#
#   generator_check.sh <build dir> <out dir> [jobs]
#
# <build dir> holds gprs_ident and gprs_fuzz. With GENERATOR_CHECK_SEEDS (default 20000) seeds
# per profile:
#   <out dir>/ident/<first seed>.<mode>.<set>.txt  gprs_ident random, one hash per profile and
#       1,000 seeds over the lines of the chunk (each line starts with the hash of the input
#       model), for three first seeds, the modes default, primal and off and the sets plain,
#       singletons, columns, probing, probing_wide and singletons_columns_probing
#   <out dir>/ident_chunks.txt   all of them in one file, each line with the name of its file
#   <out dir>/fuzz/<set>.txt     the complete output of gprs_fuzz with GPRS_FUZZ_LIST=1 from the
#       first of the first seeds for the nine sets plain, columns, singletons, probing_switches,
#       skew, skew_singletons, skew_kept, probing_wide and skew_columns; <set>.exit has the
#       exit code
#   <out dir>/sha256.txt         the SHA-256 of ident_chunks.txt and of every file of fuzz/
# Two builds agree when their sha256.txt are equal. Where a line of ident_chunks.txt differs,
#   gprs_ident random <chunk first seed> 1000 <mode> <flags of the set> --verbose
# on both builds shows whether it is the model (the hash behind "in") or the result.
# At most [jobs] processes at a time (default 2).

set -u -o pipefail
# The order of the files in ident_chunks.txt and sha256.txt is that of their names as bytes.
export LC_ALL=C

BUILD=${1:?usage: generator_check.sh <build dir> <out dir> [jobs]}
OUT=${2:?usage: generator_check.sh <build dir> <out dir> [jobs]}
JOBS=${3:-2}
COUNT=${GENERATOR_CHECK_SEEDS:-20000}
FIRSTS="5500000000000 8100000000000 20261129000000"

if [ ! -x "$BUILD/gprs_ident" ] || [ ! -x "$BUILD/gprs_fuzz" ]; then
  echo "generator_check.sh: no gprs_ident or gprs_fuzz in $BUILD" >&2
  exit 2
fi
mkdir -p "$OUT/ident" "$OUT/fuzz"
rm -f "$OUT"/ident/*.txt "$OUT"/fuzz/*.txt "$OUT"/fuzz/*.exit "$OUT/ident_chunks.txt" \
  "$OUT/sha256.txt"

ident_sets=(plain singletons columns probing probing_wide singletons_columns_probing)
ident_flags=("" "--singletons" "--columns" "--probing" "--probing-wide"
  "--singletons --columns --probing")
fuzz_sets=(plain columns singletons probing_switches skew skew_singletons skew_kept probing_wide
  skew_columns)
fuzz_flags=("" "--columns" "--singletons" "--probing --switches" "--skew" "--skew-singletons"
  "--skew-kept" "--probing-wide" "--skew --columns")

commands=$OUT/commands.txt
: > "$commands"
for first in $FIRSTS; do
  for mode in default primal off; do
    for k in "${!ident_sets[@]}"; do
      echo "'$BUILD/gprs_ident' random $first $COUNT $mode ${ident_flags[$k]}" \
        "> '$OUT/ident/$first.$mode.${ident_sets[$k]}.txt' 2> /dev/null" >> "$commands"
    done
  done
done
first=${FIRSTS%% *}
for k in "${!fuzz_sets[@]}"; do
  echo "GPRS_FUZZ_LIST=1 '$BUILD/gprs_fuzz' $first $COUNT ${fuzz_flags[$k]}" \
    "> '$OUT/fuzz/${fuzz_sets[$k]}.txt' 2>&1; echo \$? > '$OUT/fuzz/${fuzz_sets[$k]}.exit'" \
    >> "$commands"
done
tr '\n' '\0' < "$commands" | xargs -0 -P "$JOBS" -n 1 bash -c

(cd "$OUT/ident" && for f in *.txt; do sed "s/^/${f%.txt} /" "$f"; done) > "$OUT/ident_chunks.txt"
if command -v sha256sum > /dev/null; then sum="sha256sum"; else sum="shasum -a 256"; fi
(cd "$OUT" && $sum ident_chunks.txt fuzz/*.txt fuzz/*.exit) > "$OUT/sha256.txt"
echo "ENDED $(wc -l < "$OUT/ident_chunks.txt") chunk lines, $(ls "$OUT/fuzz" | wc -l) files of fuzz"
