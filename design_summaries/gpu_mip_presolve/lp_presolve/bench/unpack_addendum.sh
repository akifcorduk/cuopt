#!/bin/bash
# usage: unpack_addendum.sh <list with "name path" lines, paths under /tmp/lpp/addendum>
# Unpacks <name>.mps.gz of the addendum folder to the node's local disk, smallest first as listed.
src=/home/cuOptProject/datasets/lpfeas-addendum
mkdir -p /tmp/lpp/addendum
while read -r name path; do
  [ -s "$path" ] && continue
  gunzip -c "$src/$name.mps.gz" > "$path.tmp" && mv "$path.tmp" "$path"
  echo "$name $(du -m "$path" | cut -f1) MB $(date +%T)" >> /tmp/lpp/addendum/unpack.log
done < "$1"
echo finished >> /tmp/lpp/addendum/unpack.log
