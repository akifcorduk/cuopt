# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The 51 stored campaign seeds through gprs_fuzz of given builds.

stored_seeds.py <results/stage1c dir> <name=build dir> ... [-- extra gprs_fuzz flags]
Seeds: triage_extreme_seeds/seeds/list.txt (22), the FAIL lines of campaign/s1c_m1_big1 (18)
and campaign/s1c_m1sw_sw1 (11, with --switches). The flag set of a FAIL line is that of its
file (plain, singletons, columns).
"""

import os
import re
import subprocess
import sys

root = sys.argv[1]
args = sys.argv[2:]
extra = []
if "--" in args:
    k = args.index("--")
    extra = args[k + 1 :]
    args = args[:k]
builds = [a.split("=", 1) for a in args]
seeds = []
for line in open(os.path.join(root, "triage_extreme_seeds/seeds/list.txt")):
    w = line.split()
    seeds.append(
        ("triage " + w[0], w[1], w[2], [] if w[3] == "-" else [w[3]], "")
    )
for camp, sw in (("s1c_m1_big1", []), ("s1c_m1sw_sw1", ["--switches"])):
    d = os.path.join(root, "campaign", camp)
    for name in sorted(os.listdir(d)):
        if not name.endswith(".failures.txt"):
            continue
        kind = name.split(".")[0].split("_")[1]
        flags = {
            "plain": [],
            "singletons": ["--singletons"],
            "columns": ["--columns"],
        }[kind]
        for line in open(os.path.join(d, name)):
            m = re.match(
                r"FAIL profile (\w+) seed (\d+) variant (\d+)( switches ([\w,.]+))?:",
                line,
            )
            if m:
                seeds.append(
                    (
                        camp + " " + name.split(".")[0],
                        m.group(1),
                        m.group(2),
                        flags + sw,
                        "variant %s switches %s"
                        % (m.group(3), m.group(5) or "-"),
                    )
                )
print(len(seeds), "seeds")
for bname, bdir in builds:
    bad = 0
    for src, profile, seed, flags, drawn in seeds:
        cmd = (
            [os.path.join(bdir, "gprs_fuzz"), seed, "1", "--profile", profile]
            + flags
            + extra
        )
        env = dict(os.environ, GPRS_FUZZ_SHOW="5")
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        out = r.stdout + r.stderr
        fails = re.search(r" failures (\d+)", out)
        fl = re.findall(r"^FAIL.*", out, re.M)
        st = re.search(r"^structure .*? failed (\d+)", out, re.M)
        ok = r.returncode == 0 and fails and fails.group(1) == "0" and not fl
        if not ok:
            bad += 1
        print(
            "%s | %s | %s %s %s | exit %d | oracle failures %s | structure failed %s | %s%s"
            % (
                bname,
                src,
                profile,
                seed,
                " ".join(flags),
                r.returncode,
                fails.group(1) if fails else "?",
                st.group(1) if st else "?",
                drawn,
                (" | " + fl[0][:200]) if fl else "",
            )
        )
    print("%s: %d of %d seeds fail" % (bname, bad, len(seeds)))
