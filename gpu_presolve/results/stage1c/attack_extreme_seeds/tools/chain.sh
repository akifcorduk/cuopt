#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# One process: waits for the release campaign, then the small jobs of parts 3 and 4 (post.sh),
# then the assertion campaign with the skew knob (15 profiles, 260,000 seeds each, six runs).
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
until grep -q "release finished" "$S/part5/camp/log.txt" 2> /dev/null; do
  sleep 5
done
bash "$S/post.sh"
bash "$S/part5/campaign.sh" assert 260000 1
echo "chain finished $(date +%H:%M:%S)" >> "$S/post.log"
