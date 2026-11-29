#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ident_random.sh: random models through gprs_ident (the tool of the hold tree against each
# library), two processes at a time, every result one line (vrandom.py). 9,000 seeds per
# profile, 15 profiles, plain / --singletons / --columns / --probing, default and primal-only:
# 1,080,000 results per comparison.
#   a3      the base as it is  |  the merged engine with its four switches set back
#   a3h     the base as it is  |  the hold tip with the three switches of M1 set back
#   b5pin   the merged engine as it is  |  the hold tip with --set implied_band=0
#   b5m1    M1 alone as it is  |  the hold tip as it is
# and controls on 300 seeds per profile: the merged engine as it is against the base, the hold
# tip as it is against the merged engine, the hold tip as it is against the base (each must
# differ).
set -uo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
log="$V/logs/ident_random.log"
I="$V/ident"
back="--set singleton_rounding=1 --set column_crossing=1 --set rest_error=1"
if [[ ! -x "$I/ident_hold_assert" ]]; then bash "$V/scripts/build_ident.sh" >> "$log" 2>&1; fi
cmp() { # <tag> <first seed> <count> <a> <args a> <b> <args b>
  echo "== $1: first seed $2, $3 seeds per profile; a = $4 $5; b = $6 $7" >> "$log"
  python3 "$V/scripts/vrandom.py" "$V/ident_random/$1" "$2" "$3" "$I/ident_$4" "$5" "$I/ident_$6" "$7" >> "$log" 2>&1
  echo "   exit $? at $(date +%H:%M:%S)" >> "$log"
}
cmp a3 5600000000000 9000 base "" merged "$back --set implied_band=1"
cmp a3h 5600000000000 9000 base "" hold "$back"
cmp b5pin 5610000000000 9000 merged "" hold "--set implied_band=0"
cmp b5m1 5620000000000 9000 m1 "" hold ""
cmp control_merged_base 5600000000000 300 base "" merged ""
cmp control_hold_merged 5610000000000 300 merged "" hold ""
cmp control_hold_base 5600000000000 300 base "" hold ""
cmp control_m3_m1 5620000000000 300 m1 "" merged ""
echo "$(date +%H:%M:%S) end" >> "$log"
