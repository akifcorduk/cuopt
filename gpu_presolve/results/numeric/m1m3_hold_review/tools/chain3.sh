#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# chain3.sh: waits for the wrong engines, then the single-process checks, then the fuzz of the
# hold tip and of the base on the seeds of the merge's gate for --skew-singletons (a stored
# figure reproduced), then the wrong engine ib_share once more on the tree as it then is.
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
until [[ "$(grep -c ' tests, ' "$V/logs/mutants.txt")" -ge 18 ]]; do sleep 5; done
sleep 3
bash "$V/scripts/after_mutants.sh"
mkdir -p "$V/fuzz_stored"
python3 "$V/scripts/vfuzz.py" run "$V/build_hold/release/gprs_fuzz" "$V/fuzz_stored/hold_skew_singletons" 9200500000000 200001 3 --skew-singletons > "$V/logs/fuzz_stored.txt" 2>&1
python3 "$V/scripts/vfuzz.py" run "$V/build_base/release/gprs_fuzz" "$V/fuzz_stored/base_skew_singletons" 9200500000000 200001 3 --skew-singletons >> "$V/logs/fuzz_stored.txt" 2>&1
python3 "$V/scripts/vfuzz.py" new "$V/fuzz_stored/base_skew_singletons" "$V/fuzz_stored/hold_skew_singletons" >> "$V/logs/fuzz_stored.txt" 2>&1
echo "$(date +%H:%M:%S) chain3 done" >> "$V/logs/after_mutants.log"
