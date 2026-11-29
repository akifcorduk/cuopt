#!/usr/bin/env bash
# scan_factor.sh: the factor of the row that carries the failing residue, from 1 to 1e9, for each seed's base model
# (the other row factors as in the seed): status and verdict at the campaign options of the seed and at the defaults,
# and the sides of that row in the reduced model at the campaign options.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="$here/build/release/b10_driver"
scan() { # seed, row index of the factor row, other --row-scale args
  S=$1; R=$2; shift 2
  echo "######## seed $S: factor of model row $R (other factors: $*)"
  for f in 1 3 1000 65537 524288 562949 562950 999999 1000003 1048576 10000000 100000000 500000000 562949954 700000000 1000000007; do
    a=$("$D" run --model "$here/models/$S.base_clean.txt" "$@" --row-scale $R $f --variant $S --draw $S)
    va=$(echo "$a" | grep '^ORACLE' | cut -c1-72); st=$(echo "$a" | grep '^RESULT' | sed -E 's/RESULT: status ([a-z_]+),.*/\1/')
    sa=$(echo "$a" | grep "(model row $R)" | sed -E 's/^.*\): ([^ ]+) \(.*<= ([^ ]+) \(.*$/\1 .. \2/')
    b=$("$D" run --model "$here/models/$S.base_clean.txt" "$@" --row-scale $R $f --defaults --quiet | cut -c1-110 | sed -E 's/ \| findings.*//')
    printf 'factor %-11s | campaign options: %-18s %-70s sides %-52s | defaults: %s\n' "$f" "$st" "$va" "${sa:-row gone}" "$b"
  done
}
scan 7100015400985 1
scan 7100127812169 1
scan 7100541412075 1 --row-scale 0 64 --row-scale 4 999999
scan 7100548915655 3 --row-scale 0 32 --row-scale 4 16
