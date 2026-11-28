#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# skew_triage_all.sh: the exact triage of every oracle failure of the three skew runs of the
# integrated engine at the default limit (skew_triage.sh), three processes.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
T="$S/scripts/skew_triage.sh"
C="$S/camp"
(
  bash "$T" "$C/skew.64" skew 64 "$C/skew.64.triage.txt"
  bash "$T" "$C/skew-kept.64" skew-kept 64 "$C/skew-kept.64.triage.txt"
) &
bash "$T" "$C/skew-singletons.64/part.0.txt" skew-singletons 64 "$C/skew-singletons.64.triage.0.txt" &
bash "$T" "$C/skew-singletons.64/part.1.txt" skew-singletons 64 "$C/skew-singletons.64.triage.1.txt" &
wait
cat "$C/skew-singletons.64.triage.0.txt" "$C/skew-singletons.64.triage.1.txt" > "$C/skew-singletons.64.triage.txt"
echo "$(date +%H:%M:%S) finished" >> "$C/triage_log.txt"
