#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own driver of gprs_fuzz for the check of the default hold (not run_campaign.sh).

vfuzz.py run <gprs_fuzz> <out dir> <first seed> <seeds per profile> <procs> [flags...]
    Splits the seed range over <procs> processes (GPRS_FUZZ_LIST=1), writes
    <out dir>/part.<k>.txt, prints one summary line.
vfuzz.py sum <out dir>
    The sums of the part files, as JSON.
vfuzz.py new <out dir a> <out dir b>
    Seeds (profile, seed) with a LIST line in b and none in a, and the other way.
"""

import json
import os
import subprocess
import sys


def run(args):
    binary, out, first, count, procs = (
        args[0],
        args[1],
        int(args[2]),
        int(args[3]),
        int(args[4]),
    )
    flags = args[5:]
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(out):
        if name.startswith("part."):
            os.remove(os.path.join(out, name))
    part = count // procs
    env = dict(os.environ, GPRS_FUZZ_LIST="1")
    env.pop("GPRS_FUZZ_SHOW", None)
    env.pop("GPRS_FUZZ_OFF", None)
    running = []
    for k in range(procs):
        f = open(os.path.join(out, "part.%d.txt" % k), "w")
        cmd = [binary, str(first + k * part), str(part)] + flags
        running.append(
            (
                subprocess.Popen(
                    cmd, stdout=f, stderr=subprocess.STDOUT, env=env
                ),
                f,
            )
        )
    codes = []
    for p, f in running:
        codes.append(p.wait())
        f.close()
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(
            {
                "binary": binary,
                "first": first,
                "count": count,
                "procs": procs,
                "flags": flags,
                "exit": codes,
            },
            f,
        )
    s = sums(out)
    print(
        "%s: exit %s models %d oracle failures %d structure failed %d second %d changed %d "
        "band_refused %d"
        % (
            os.path.basename(out),
            codes,
            s["models"],
            s["failures"],
            s["structure_failed"],
            s["second"],
            s["second_changed"],
            s["band_refused"],
        )
    )


def parts(out):
    names = sorted(
        n
        for n in os.listdir(out)
        if n.startswith("part.") and n.endswith(".txt")
    )
    return [os.path.join(out, n) for n in names]


def sums(out):
    s = {
        "models": 0,
        "reduced": 0,
        "failures": 0,
        "outside": 0,
        "base_outside": 0,
        "structure_carried": 0,
        "structure_failed": 0,
        "structure_alone": 0,
        "second": 0,
        "second_changed": 0,
        "band_refused": 0,
        "band_results": 0,
        "findings": {},
        "numeric": {},
        "finished": 0,
        "list": 0,
        "assert": 0,
        "sides_failed": 0,
        "accepted_infeasible": 0,
        "accepted_rejected": 0,
    }
    for path in parts(out):
        for line in open(path, errors="replace"):
            w = line.split()
            if not w:
                continue
            if w[0] == "models" and len(w) > 12 and w[2] == "mutated":
                s["models"] += int(w[1])
                s["reduced"] += int(w[5])
                s["failures"] += int(w[7])
                s["outside"] += int(w[9])
                s["base_outside"] += int(w[11])
                at = w.index("findings") + 1
                for k in range(at, len(w) - 1, 2):
                    s["findings"][w[k]] = s["findings"].get(w[k], 0) + int(
                        w[k + 1]
                    )
            elif w[0] == "structure" and w[1] == "carried":
                s["finished"] += 1
                s["structure_carried"] += int(w[2])
                s["structure_failed"] += int(w[4])
                s["structure_alone"] += int(w[6])
            elif w[0] == "crush" and w[1] == "results":
                s["second"] += int(w[w.index("second") + 1])
                s["second_changed"] += int(w[w.index("changed") + 1])
            elif w[0] == "guards":
                s["band_refused"] += int(w[2])
                s["band_results"] += int(w[4])
            elif w[0] == "numeric":
                for k in range(1, len(w) - 2, 3):
                    r = s["numeric"].setdefault(w[k], [0, 0])
                    r[0] += int(w[k + 1])
                    r[1] += int(w[k + 2])
            elif w[0] == "sides" and w[1] == "results":
                s["sides_failed"] += int(w[6])
            elif w[0] == "accepted" and w[1] == "models":
                s["accepted_infeasible"] += int(w[4])
                s["accepted_rejected"] += int(w[8])
            elif w[0] == "LIST":
                s["list"] += 1
            if "ssert" in line and ("failed" in line or "Assertion" in line):
                s["assert"] += 1
    return s


def listed(out):
    """(profile, seed) -> message of the LIST lines."""
    found = {}
    for path in parts(out):
        for line in open(path, errors="replace"):
            if line.startswith("LIST "):
                head, _, message = line.partition(": ")
                w = head.split()
                found[(w[1], w[2])] = message.strip()
    return found


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2:])
    elif cmd == "sum":
        print(json.dumps(sums(sys.argv[2]), indent=1, sort_keys=True))
    elif cmd == "new":
        a, b = listed(sys.argv[2]), listed(sys.argv[3])
        only_b = sorted(set(b) - set(a))
        only_a = sorted(set(a) - set(b))
        print(
            "failing in a %d, in b %d, in b and not in a %d, in a and not in b %d"
            % (len(a), len(b), len(only_b), len(only_a))
        )
        for k in only_b:
            print("  new %s %s: %s" % (k[0], k[1], b[k]))


main()
