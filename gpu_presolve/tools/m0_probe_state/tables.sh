#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# M0 probe "state without history": the tables of one run directory of run_modes.py.
#
#   tables.sh <run directory> <stored summary.json> <name of the set and machine> <out prefix>
#
# Writes <out prefix>.txt (compare.py: every mode against the base, per size class and per
# family, the instances that differ), <out prefix>.reduced.json (what the tables are made of)
# and <out prefix>.brief.txt (brief.py: the modes side by side), and prints the last one.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runs="${1:?usage: tables.sh <run directory> <stored summary.json> <set name> <out prefix>}"
stored="${2:?}"
name="${3:?}"
out="${4:?}"
modes=act_lazy,act_lazyrow,lists_scan,lists_sort,rowsums,storage,all,allrow,unpatched
names=var-smallemery-m6j6,ns1644855,supportcase12,square41,square47,neos-1122047

python3 "$here/compare.py" "$runs" --stored "$stored" --top 8 --set-name "$name" \
  --reduced "$out.reduced.json" > "$out.txt" 2>&1
python3 "$here/brief.py" "$out.reduced.json" --modes "$modes" --names "$names" \
  > "$out.brief.txt"
cat "$out.brief.txt"
