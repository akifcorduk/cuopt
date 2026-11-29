#!/usr/bin/env bash
# scan_factor.sh <driver>: the factor of the scaled row (row 2 of the seed's model, row 1 of the minimal
# model) under the failing options and under defaults + max_rounds 1: oracle verdict and the side that
# the kept row has in the reduced model.
D="$1"; S=7000268437029
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for f in 1 3 1000 12345 65537 262144 524288 562949 562950 600000 999999 1000003 1048576 2097152 1000000007; do
  a=$("$D" run --model "$here/models/base.txt" --row-scale 0 262144 --row-scale 2 $f --row-scale 3 3 --variant $S --draw $S)
  b=$("$D" run --model "$here/models/minimal.txt" --row-scale 1 $f --defaults --max-rounds 1)
  va=$(echo "$a" | grep '^ORACLE' | cut -c1-70); sa=$(echo "$a" | grep 'model row 2' | sed -E 's/^.*: ([^ ]+) \(.*$/\1/')
  vb=$(echo "$b" | grep '^ORACLE' | cut -c1-70); sb=$(echo "$b" | grep 'model row 1' | sed -E 's/^.*: ([^ ]+) \(.*$/\1/')
  printf 'factor %-11s | seed model, failing options: %-72s side %-24s | minimal, max_rounds 1: %-72s side %s\n' "$f" "$va" "${sa:-none}" "$vb" "${sb:-none}"
done
