#!/bin/bash
# usage: get_lpfeas.sh <list with "name url type" lines> <data root> <sha256 of emps.c>
# Fetches each model into <root>/<name>/<name>.mps the way
# benchmarks/linear_programming/utils/get_datasets.py does, with one difference: the netlib
# expander emps.c is fetched and compiled once, and only if its checksum is the given one.
list=$1
root=$2
sha=$3
mkdir -p "$root/_emps"
cd "$root/_emps" || exit 1
if [ ! -x emps ]; then
  curl -sL --fail --max-time 120 -A curl -o emps.c \
    "https://old.sztaki.hu/~meszaros/public_ftp/lptestset/emps.c" || { echo "emps.c: download failed"; exit 1; }
  got=$(sha256sum emps.c | cut -d" " -f1)
  if [ "$got" != "$sha" ]; then
    echo "emps.c: checksum $got is not the expected one"
    exit 1
  fi
  gcc -w -Wno-implicit-int emps.c -o emps || gcc -w -std=gnu89 emps.c -o emps || { echo "emps.c: compile failed"; exit 1; }
fi
while read -r name url type; do
  d="$root/$name"
  if [ -s "$d/$name.mps" ]; then
    echo "$name: exists"
    continue
  fi
  mkdir -p "$d"
  cd "$d" || continue
  base=$(basename "$url")
  s=$(date +%s)
  rm -f "$base"
  if ! curl -sL --fail --retry 3 --max-time 7200 -A curl -o "$base" "$url"; then
    echo "$name: DOWNLOAD FAILED"
    continue
  fi
  packed=$(du -m "$base" | cut -f1)
  case "$base" in
    *.bz2) bzip2 -d "$base" && un="${base%.bz2}" ;;
    *.gz) gunzip "$base" && un="${base%.gz}" ;;
    *) echo "$name: unknown extension"; continue ;;
  esac
  if [ "$type" = netlib ]; then
    "$root/_emps/emps" "$un" > "$name.mps.tmp" && mv "$name.mps.tmp" "$name.mps" && rm -f "$un"
  elif [ "$un" != "$name.mps" ]; then
    mv "$un" "$name.mps"
  fi
  if [ -s "$name.mps" ]; then
    echo "$name: packed ${packed} MB, mps $(du -m "$name.mps" | cut -f1) MB, $(($(date +%s) - s)) s"
  else
    echo "$name: EXTRACT FAILED"
  fi
done < "$list"
echo finished > "$root/download.done"
