#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# chain2.sh: the measurements after gate G4, one after the other, two processes at a time (the third is kept for single short commands).
set -uo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
log="$V/logs/chain2.log"
until grep -q " end$" "$V/logs/g4.log" 2> /dev/null; do sleep 5; done
step() { # <name> <command...>
  local name="$1"
  shift
  local t0=$SECONDS
  echo "$(date +%H:%M:%S) start $name" >> "$log"
  "$@" >> "$V/logs/$name.out" 2>&1
  echo "$(date +%H:%M:%S) end $name: exit $? in $((SECONDS - t0)) s" >> "$log"
}
step make_cmds python3 "$V/scripts/make_cmds.py"
step catalogue python3 "$V/scripts/pool.py" 2 "$V/scripts/catalogue.cmds" "$V/logs/catalogue_pool.log"
step ident_random bash "$V/scripts/ident_random.sh"
step planted python3 "$V/scripts/pool.py" 2 "$V/scripts/planted.cmds" "$V/logs/planted_pool.log"
step ident_dumps bash "$V/scripts/ident_dumps.sh"
echo "$(date +%H:%M:%S) chain2 done" >> "$log"
