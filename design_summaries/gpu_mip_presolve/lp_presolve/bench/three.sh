#!/bin/bash
# usage: three.sh <tag> <time-limit> <list with "name path" lines>
# Per model, one after the other: cuOpt with PSLP, cuOpt with the GPU presolve as built,
# GPU-Preprocessor followed by cuOpt without presolve. Needs uncompressed MPS files.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tag=$1; tl=$2; list=$3
while read -r name path; do
  one=/tmp/lpp/one_${tag}_$name.txt
  echo "$name $path" > "$one"
  bash "$here/arms.sh" "$tag" "$tl" "$one" pslp gpu
  bash "$here/hpr.sh" "$tag" "$tl" "$one" hpr
done < "$list"
echo finished > "$here/results/$tag/done_three"
