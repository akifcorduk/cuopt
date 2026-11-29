#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_tables.sh <out dir of campaign_all.sh>
# campaign_table.py for every flag set of the directory, in the order of campaign_all.sh,
# without the lines that name single seeds.
set -uo pipefail
out="$1"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for name in plain columns singletons singletons_switches probing_switches skew skew_singletons \
  skew_kept probing_wide columns_switches skew_switches probing free free_switches \
  free_singletons free_columns free_skew_singletons free_probing_switches; do
  if [[ ! -d "$out/$name" ]]; then continue; fi
  echo "== $name"
  if [[ -d "$out/$name/base" ]]; then
    same=identical
    for part in "$out/$name"/base/part.*.txt; do
      cmp -s "$part" "$out/$name/factor/$(basename "$part")" || same=DIFFERENT
    done
    echo "factor against the tool before, byte for byte: $same"
  fi
  python3 "$here/campaign_table.py" "$out/$name" | grep -v "^   seed"
done
