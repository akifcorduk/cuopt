#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# scans.sh <name>=<subdrv binary> ...
# The four scans of hand-built families on each engine: scan_fixcore.py, scan_nice.py,
# scan_fixlarge.py with classify_fixlarge.py, and scan_rounded.py. One process.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for item in "$@"; do
  name="${item%%=*}"
  drv="${item#*=}"
  echo "== engine $name: a fixed column in both rows, 4,000 models (scan_fixcore.py)"
  python3 "$here/scan_fixcore.py" "$drv" | grep "^("
  echo "== engine $name: its round-number forms, 136 models (scan_nice.py): infeasible at the" \
    "defaults on $(python3 "$here/scan_nice.py" "$drv" d=default | grep -c "'d': 'infeasible'")"
  echo "== engine $name: large fixed values, 4,000 models (scan_fixlarge.py, classify_fixlarge.py)"
  python3 "$here/scan_fixlarge.py" "$drv" d=default f=factor | grep "^("
  python3 "$here/classify_fixlarge.py" "$drv" | grep "^("
  echo "== engine $name: a target side that is the rounded multiple, 6,000 models (scan_rounded.py)"
  python3 "$here/scan_rounded.py" "$drv"
done
