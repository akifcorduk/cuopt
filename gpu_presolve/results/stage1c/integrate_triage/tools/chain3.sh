#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# chain3.sh: part 3 after the release dump runs: the dump runs of the assertion builds, the
# builds of the identity tool, and the identity runs on random models. At most 3 processes.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
log="$S/logs/chain3.log"
say() { echo "$(date +%H:%M:%S) $*" >> "$log"; }
bash "$S/scripts/bench_all.sh" assert > "$S/logs/bench_all_assert.log" 2>&1
say "bench assert exit $?"
bash "$S/scripts/ident_build.sh" > "$S/logs/ident_build.log" 2>&1
say "ident build exit $?"
# The integrated engine at its defaults against the engine of the project branch.
bash "$S/scripts/ident_random.sh" release 181000000000 35000 default ""
say "ident release default done"
# The same with the limit off: the engine of the project branch, if nothing else changed.
bash "$S/scripts/ident_random.sh" release 181000000000 35000 inf "--set parallel_skew_units=inf"
say "ident release inf done"
bash "$S/scripts/ident_random.sh" assert 183000000000 35000 default ""
say "ident assert default done"
bash "$S/scripts/ident_random.sh" assert 183000000000 35000 inf "--set parallel_skew_units=inf"
say "ident assert inf done"
say finished
