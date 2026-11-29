#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vjudge.py <fuzz dir> <work dir> <set name> "<flags of the set>" <position>[,<position>...]

Own caller of the exact judge of the campaign (attack_dump.cpp and exact_judge.py of
results/stage1c/campaign/s1c_switch_table_attack/tools): every seed with an oracle failure in a
run of the set (base_<set>, hold_<set> and, where they exist, holdpin_<set>, merged_<set>,
m1_<set>), judged for the model that the presolve got, in the positions
  base   attack_dump of the export of the base against its release library
  hold   attack_dump of the export of the hold tip against its release library, as it is
  pin    the same with --set implied_band_rounding
One process. Writes <work dir>/<set>.judged.txt (one line per seed and position) and prints
the counts.
"""

import os
import subprocess
import sys
from collections import Counter

V = (
    "/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/"
    "c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify"
)
TOOLS = "results/stage1c/campaign/s1c_switch_table_attack/tools"


def dump_tool(name, work):
    exe = os.path.join(work, "attack_dump_" + name)
    if os.path.exists(exe):
        return exe
    tree = "%s/export_%s/gpu_presolve" % (V, name)
    build = "%s/build_%s/release" % (V, name)
    cmd = [
        "c++",
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-ffp-contract=off",
        "-I%s/include" % tree,
        "-I%s/tools" % tree,
        "-Wno-unused-function",
        '-DNEW_FUZZ="%s/tools/gprs_fuzz.cpp"' % tree,
        "%s/%s/attack_dump.cpp" % (tree, TOOLS),
        "%s/obj/tests_oracle.o" % build,
        "%s/libgprs_host.a" % build,
        "-o",
        exe,
    ]
    if subprocess.run(cmd).returncode != 0:
        sys.exit("attack_dump of %s does not build" % name)
    return exe


def listed(d):
    found = set()
    if not os.path.isdir(d):
        return found
    for n in os.listdir(d):
        if n.startswith("part."):
            for line in open(os.path.join(d, n), errors="replace"):
                if line.startswith("LIST "):
                    w = line.split()
                    found.add((w[1], w[2]))
    return found


def main():
    fuzz, work, name, flags, positions = (
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4].split(),
        sys.argv[5].split(","),
    )
    os.makedirs(os.path.join(work, name), exist_ok=True)
    tools = {"base": dump_tool("base", work), "hold": dump_tool("hold", work)}
    seeds = set()
    for side in ("base", "hold", "holdpin", "merged", "m1"):
        seeds |= listed(os.path.join(fuzz, "%s_%s" % (side, name)))
    seeds = sorted(seeds)
    listing = os.path.join(work, name + ".list")
    with open(listing, "w") as f:
        for profile, seed in seeds:
            for pos in positions:
                exe = tools["base"] if pos == "base" else tools["hold"]
                extra = (
                    ["--set", "implied_band_rounding"] if pos == "pin" else []
                )
                trace = os.path.join(
                    work, name, "%s.%s.%s.jsonl" % (profile, seed, pos)
                )
                with open(trace, "w") as t:
                    subprocess.run(
                        [exe, "--seed", seed, "--profile", profile]
                        + flags
                        + extra,
                        stdout=t,
                    )
                f.write("%s %s %s | %s\n" % (profile, seed, pos, trace))
    judge = "%s/export_hold/gpu_presolve/%s/exact_judge.py" % (V, TOOLS)
    out = os.path.join(work, name + ".judged.txt")
    with open(out, "w") as f:
        subprocess.run(
            [sys.executable, "-I", judge, "--batch", listing], stdout=f
        )
    rows = {}
    for line in open(out):
        head, _, rest = line.partition(" | ")
        profile, seed, pos = head.split()
        fields = dict(w.split("=", 1) for w in rest.split() if "=" in w)
        rows.setdefault((profile, seed), {})[pos] = (
            fields.get("oracle") != "ok",
            fields.get("class"),
            fields.get("kind"),
        )
    print(
        "== %s: %d seeds with an oracle failure in a run, %d judged lines"
        % (name, len(seeds), sum(len(v) for v in rows.values()))
    )
    for pos in positions:
        counts = Counter(
            (v[pos][1], v[pos][2]) for v in rows.values() if pos in v
        )
        fails = sum(1 for v in rows.values() if pos in v and v[pos][0])
        wrong = sum(n for (cls, _), n in counts.items() if cls == "engine")
        print(
            "  %-5s oracle fails %d; wrong by the exact judgement %d; %s"
            % (
                pos,
                fails,
                wrong,
                ", ".join(
                    "%s %s %d" % (c, k, n)
                    for (c, k), n in sorted(counts.items())
                ),
            )
        )
    for a, b in (("base", "hold"), ("base", "pin"), ("hold", "pin")):
        if a not in positions or b not in positions:
            continue
        for title, test in (
            (
                "wrong (class=engine)",
                lambda v, s: s in v and v[s][1] == "engine",
            ),
            (
                "infeasible as doubles only",
                lambda v, s: s in v
                and v[s][2] == "infeasible_as_doubles_only",
            ),
            (
                "unclassified",
                lambda v, s: s in v and v[s][1] == "unclassified",
            ),
        ):
            new = sorted(
                k for k, v in rows.items() if test(v, b) and not test(v, a)
            )
            gone = sorted(
                k for k, v in rows.items() if test(v, a) and not test(v, b)
            )
            print(
                "  %s: in %s and not in %s %d; in %s and not in %s %d"
                % (title, a, b, len(gone), b, a, len(new))
            )
            for k in new[:30]:
                v = rows[k]
                print(
                    "    %s %s: %s"
                    % (
                        k[0],
                        k[1],
                        "; ".join(
                            "%s %s %s%s"
                            % (
                                s,
                                v[s][1],
                                v[s][2],
                                "" if v[s][0] else " (oracle ok)",
                            )
                            for s in positions
                            if s in v
                        ),
                    )
                )
    # the traces are large: keep those of the seeds that are wrong somewhere
    for (profile, seed), v in rows.items():
        if not any(x[1] == "engine" for x in v.values()):
            for pos in positions:
                p = os.path.join(
                    work, name, "%s.%s.%s.jsonl" % (profile, seed, pos)
                )
                if os.path.exists(p):
                    os.remove(p)


main()
